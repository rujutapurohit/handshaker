"""ICE_THICK column for SNANA MAGCOR/WAVECOR files -- the ice analog of WAVECOR.

WAVECOR tells the light-curve fitter to *shift* the filter by Delta-lambda. Ice
is not a shift (it's a passband-shape change), so its analog is a thickness: the
fitter reads ``ICE_THICK`` [nm] for each (CID, MJD, BAND) row, looks up the ice
map T(t)/T(0) at that thickness, and *multiplies* the band's transmission by it:

    T_ice(lambda; band, t) = T_nom(lambda; band) * R(lambda; t)
    R(lambda; t) = T(t)/T(0)   (released response, interpolated in t)

Two pieces:

* :func:`add_ice_column` -- read a MAGCOR_FILE (``VARNAMES: ROW CID MJD BAND SCA
  WAVECOR MAGCOR``), add ``ICE_THICK`` from an MJD -> thickness map, write it back
  with every other token untouched.
* :func:`write_ice_map` / :func:`ice_perturbed_bandpass` -- the map itself
  (wavelength x thickness grid, SNANA text table) and the multiplicative
  perturbation applied to a nominal band.

For the simulation side (``snlc_sim.exe`` key
``DETCOR_MJD: ICE_THICKNESS RATIO <MJD_FILE> <DETCOR_FILE>``):

* :func:`write_thickness_vs_mjd` -- the MJD_FILE: the decon sawtooth of
  :func:`handshaker.modelspec.mjd_ice_thickness` at its breakpoints.
* :func:`write_detcor_map` -- the DETCOR_FILE: R(lambda; t) in SNANA's long
  layout (one row per wavelength x thickness), from any ice model
  (default v5; also released / soc / comm), one RATIO column per model.

Both default to the v5 model, per SCA, with a DETNUM column (= SCA).
"""

from __future__ import annotations

import csv
import os

import numpy as np

from .filters import Transmission, compose
from .ice import ReleasedIceModel, _load_response, get_ice_model
from .modelspec import (DECON_EPOCH0_MJD, DECON_LENGTH_DAYS, DECON_PERIOD_DAYS,
                        DEFAULT_ICE_RATE_NM_PER_DAY, mjd_ice_thickness)

ICE_COLUMN = "ICE_THICK"


# --------------------------------------------------------------------------
# MJD -> thickness
# --------------------------------------------------------------------------
def thickness_from_table(path, tol_days=0.01):
    """Return ``f(mjd) -> thickness_nm`` from a CSV with ``MJD,THICKNESS_NM``
    (e.g. ``snana/simlib_decon.py``'s ``<out>_ice.csv``). Nearest-MJD match;
    raises if the nearest entry is farther than ``tol_days``."""
    mjds, thk = [], []
    for r in csv.DictReader(open(path)):
        mjds.append(float(r["MJD"]))
        thk.append(float(r["THICKNESS_NM"]))
    order = np.argsort(mjds)
    mjds, thk = np.asarray(mjds)[order], np.asarray(thk)[order]

    def f(mjd):
        i = int(np.argmin(np.abs(mjds - mjd)))
        if abs(mjds[i] - mjd) > tol_days:
            raise KeyError(f"MJD {mjd} not in ice table {path} (nearest {mjds[i]})")
        return float(thk[i])
    return f


def decon_thickness(**kw):
    """Return ``f(mjd) -> thickness_nm`` from the toy decon model
    (:func:`handshaker.modelspec.mjd_ice_thickness`; kwargs pass through)."""
    return lambda mjd: float(mjd_ice_thickness(mjd, **kw))


# --------------------------------------------------------------------------
# MAGCOR_FILE read / write (token-preserving)
# --------------------------------------------------------------------------
def read_rowfile(path):
    """Parse a SNANA ``VARNAMES:``/``ROW:`` file keeping raw tokens.

    Returns ``(doc_lines, varnames, rows)``: doc_lines = everything before
    VARNAMES (DOCUMENTATION block etc.), rows = list of token lists (no ``ROW:``).
    """
    doc, names, rows = [], None, []
    for line in open(path):
        s = line.split()
        if names is None:
            if s and s[0] == "VARNAMES:":
                names = s[1:]
            else:
                doc.append(line.rstrip("\n"))
        elif s and s[0] == "ROW:":
            if len(s) - 1 != len(names):
                raise ValueError(f"{path}: row has {len(s)-1} tokens, VARNAMES has {len(names)}: {line!r}")
            rows.append(s[1:])
    if names is None:
        raise ValueError(f"{path}: no VARNAMES line")
    return doc, names, rows


def add_ice_column(names, rows, thickness_fn, after="WAVECOR", fmt="{:.3f}"):
    """Insert ``ICE_THICK`` after column ``after`` (or replace it if present).

    ``thickness_fn(mjd) -> nm``. Returns new ``(names, rows)``.
    """
    mjd_i = names.index("MJD")
    vals = [fmt.format(thickness_fn(float(r[mjd_i]))) for r in rows]
    if ICE_COLUMN in names:
        k = names.index(ICE_COLUMN)
        return names, [r[:k] + [v] + r[k + 1:] for r, v in zip(rows, vals)]
    k = names.index(after) + 1 if after in names else len(names)
    new_names = names[:k] + [ICE_COLUMN] + names[k:]
    return new_names, [r[:k] + [v] + r[k:] for r, v in zip(rows, vals)]


def write_rowfile(path, doc, names, rows):
    with open(path, "w") as f:
        for l in doc:
            f.write(l + "\n")
        f.write("VARNAMES: " + " ".join(names) + "\n")
        for r in rows:
            f.write("ROW: " + " ".join(r) + "\n")


def _update_doc(doc, note):
    """Insert a note line just before DOCUMENTATION_END (or append one)."""
    out = list(doc)
    for i, l in enumerate(out):
        if l.strip() == "DOCUMENTATION_END:":
            out.insert(i, f"  {note}")
            return out
    return out + [f"# {note}"]


# --------------------------------------------------------------------------
# The ice map and the multiplicative perturbation
# --------------------------------------------------------------------------
def ice_perturbed_bandpass(nominal: Transmission, thickness_nm, ice_model=None, band=None, sca=None):
    """Nominal FULL bandpass x ice factor R(lambda; t) -> FULL Transmission.

    The ice analog of a WAVECOR shift: instead of ``T(lambda - dlam)`` it is
    ``T(lambda) * R(lambda; t)``. ``thickness_nm <= 0`` returns ``nominal``.
    ``ice_model=None`` -> the default v5 model; ``sca`` picks its SCA.
    """
    if thickness_nm is None or thickness_nm <= 0:
        return nominal
    ice_model = ice_model or get_ice_model()
    return compose(nominal, ice_model.relative_transmission(thickness_nm, band=band, sca=sca))


def thickness_grid(tmin=0.0, tmax=300.0, step=10.0):
    """Thickness loop ``tmin, tmin+step, ..., tmax`` [nm] (``tmax`` included)."""
    n = int(round((tmax - tmin) / step)) + 1
    return tmin + step * np.arange(n)


def ice_ratio_grid(thicknesses=None, response_path=None):
    """R(lambda; t) on the response's wavelengths for each requested thickness.

    ``thicknesses=None`` -> the response's own tabulated columns (no interpolation).
    Otherwise each thickness goes through
    :meth:`ReleasedIceModel.relative_transmission` (the same interpolation every
    handshaker magcor uses). Returns ``(wave_A, thick_nm, ratio[n_wave, n_thick])``.
    """
    model = ReleasedIceModel(response_path)
    wave_a, thick, ratio = _load_response(model.response_path)
    if thicknesses is None:
        return wave_a, thick, ratio
    thick = np.atleast_1d(np.asarray(thicknesses, dtype=float))
    ratio = np.column_stack([model.relative_transmission(t).thru for t in thick])
    return wave_a, thick, ratio


def write_ice_map(path, response_path=None, wave_unit="A", thicknesses=None):
    """Write the ice map R(lambda; t) as a SNANA text table.

    ``VARNAMES: ROW WAVE R_0nm R_30nm ... R_300nm`` -- one row per wavelength
    (Angstrom by default), one column per thickness. ``thicknesses=None`` writes
    the response's native columns; pass e.g. ``thickness_grid(0, 300, 10)`` for a
    finer loop. A fitter linearly interpolates between the two columns bracketing
    ICE_THICK, then multiplies the band transmission by that R(lambda).
    """
    model = ReleasedIceModel(response_path)
    wave_a, thick, ratio = ice_ratio_grid(thicknesses, model.response_path)
    wave = wave_a if wave_unit == "A" else wave_a / 10.0
    names = ["ROW", "WAVE"] + [f"R_{t:g}nm" for t in thick]
    with open(path, "w") as f:
        f.write("DOCUMENTATION:\n")
        f.write("  PURPOSE:  Roman ice transmission map R(lambda;t) = T(t)/T(0)\n")
        f.write(f"  SOURCE:   {model.response_path}\n")
        f.write(f"  WAVE_UNIT: {'Angstrom' if wave_unit == 'A' else 'nm'}\n")
        f.write(f"  NWAVE: {len(wave)}\n")
        f.write(f"  NTHICK: {len(thick)}   # {thick.min():g} - {thick.max():g} nm\n")
        f.write("  USAGE:    T_ice(lam) = T_band(lam) * interp_t(R(lam; ICE_THICK)); "
                "R=1 outside WAVE range\n")
        f.write("DOCUMENTATION_END:\n\n")
        f.write("VARNAMES: " + " ".join(names) + "\n")
        for i in range(len(wave)):
            f.write(f"ROW: {i+1} {wave[i]:.2f} " + " ".join(f"{v:.6f}" for v in ratio[i]) + "\n")
    return path


# --------------------------------------------------------------------------
# SNANA simulation inputs: DETCOR_MJD's MJD_FILE and DETCOR_FILE
# --------------------------------------------------------------------------
MJD_EPS_DAY = 1.0e-4     # width of the drop to 0 at each decon end [days]


def thickness_vs_mjd(mjd_min, mjd_max, rate_nm_per_day=DEFAULT_ICE_RATE_NM_PER_DAY,
                     decon_period_days=DECON_PERIOD_DAYS, epoch0_mjd=DECON_EPOCH0_MJD,
                     eps=MJD_EPS_DAY, extra_mjds=None):
    """Breakpoints ``(mjd[], thickness_nm[])`` of :func:`mjd_ice_thickness`.

    The model is linear between resets (epoch0 + k*period), so its two ends plus
    ``(reset - eps, reset)`` at every reset reproduce it exactly under SNANA's
    linear interpolation in MJD. ``extra_mjds`` (e.g. every SIMLIB observation)
    adds rows at those MJDs too, so the file lists the thickness of each one."""
    pts = {float(mjd_min), float(mjd_max)}
    if extra_mjds is not None:
        pts.update(float(m) for m in np.atleast_1d(extra_mjds))
    k = np.ceil((mjd_min - epoch0_mjd) / decon_period_days)
    while (e := epoch0_mjd + k * decon_period_days) <= mjd_max:
        pts.update((e - eps, e))
        k += 1
    mjd = np.array(sorted({round(p, 5) for p in pts if mjd_min <= p <= mjd_max}))
    return mjd, mjd_ice_thickness(mjd, rate_nm_per_day, decon_period_days, epoch0_mjd)


def write_thickness_vs_mjd(path, mjd_min, mjd_max, rate_nm_per_day=DEFAULT_ICE_RATE_NM_PER_DAY,
                           decon_period_days=DECON_PERIOD_DAYS, epoch0_mjd=DECON_EPOCH0_MJD,
                           decon_length_days=DECON_LENGTH_DAYS, prop_name="ICE_THICKNESS",
                           rates_by_det=None, rate_source=None, mjds_by_det=None):
    """Write DETCOR_MJD's MJD_FILE: ``VARNAMES: ROW MJD ICE_THICKNESS``.

    ``rates_by_det``: ``{DETNUM (SCA): rate nm/day}`` -> one sawtooth per SCA in one
    file with a ``DETNUM`` column (SNANA's per-detector DETCOR, Dec 2026); the decon
    schedule is the same for every SCA. ``mjds_by_det``: ``{DETNUM: MJDs}`` (key None
    for the no-DETNUM file) -> a row at each of those MJDs as well as the sawtooth
    breakpoints. Returns ``(mjd, thickness)`` of the first."""
    extra = mjds_by_det or {}
    if rates_by_det:
        dets = sorted(int(d) for d in rates_by_det)
        tabs = {d: thickness_vs_mjd(mjd_min, mjd_max, float(rates_by_det[d]), decon_period_days, epoch0_mjd,
                                    extra_mjds=extra.get(d)) for d in dets}
    else:
        dets = [None]
        tabs = {None: thickness_vs_mjd(mjd_min, mjd_max, rate_nm_per_day, decon_period_days, epoch0_mjd,
                                       extra_mjds=extra.get(None))}
    with open(path, "w") as f:
        f.write("DOCUMENTATION:\n")
        f.write(f"  PURPOSE: {prop_name} vs. MJD for SNANA DETCOR_MJD key\n")
        if rates_by_det:
            f.write(f"  DETNUM: Roman SCA; one sawtooth per SCA ({len(dets)}); sim needs SIMLIB IDEXPT(DETNUM)\n")
            f.write("  RATES [nm/day]: " + " ".join(f"{d}:{rates_by_det[d]:.4g}" for d in dets) + "\n")
            if rate_source:
                f.write(f"  RATE_SOURCE: {rate_source}\n")
        f.write(f"  DECON: rate={'per DETNUM' if rates_by_det else f'{rate_nm_per_day:g}'} nm/day "
                f"period={decon_period_days:g} d "
                f"length={decon_length_days:g} d epoch0={epoch0_mjd:.5f} "
                "(thickness = rate*((MJD-epoch0) mod period); decon = the length days before each reset)\n")
        f.write("  NOTES: sawtooth breakpoints" + (" + every SIMLIB observation MJD" if extra else "")
                + "; SNANA interpolates linearly in MJD\n")
        f.write(f"  USAGE_KEY:  DETCOR_MJD: {prop_name} <RATIO_NAME> <MJD_FILE> <DETCOR_FILE>\n")
        f.write("  USAGE_CODE: snlc_sim.exe\n")
        f.write("DOCUMENTATION_END:\n\n")
        f.write("VARNAMES: ROW " + ("DETNUM " if rates_by_det else "") + f"MJD {prop_name}\n")
        i = 0
        for d in dets:
            mjd, thk = tabs[d]
            for m, t in zip(mjd, thk):
                i += 1
                f.write(f"ROW: {i} " + (f"{d} " if d is not None else "") + f"{m:.5f} {t:.4f}\n")
    return tabs[dets[0]]


def build_ice_model(spec="v5"):
    """Ice model from a short spec: ``v5`` (default; $HANDSHAKER_V5_MODEL) |
    ``v5:<h5 path|version>`` | ``thushara`` | ``released`` | ``<file>.ecsv`` |
    ``soc:<file>`` | ``comm`` | ``comm:<path|s3 URI|version>``."""
    flag, _, src = str(spec).partition(":")
    if flag.endswith(".ecsv"):
        flag, src = "released", spec
    model = get_ice_model(flag, response_path=src or None)
    if getattr(model, "name", "") == "comm":
        model.response_path = f"IceResponseModel({src or 'default release'})"
    return model


def _ratio_grid(models, thick, sca, wave_step=None):
    """``(wave_A, ratio[n_model, n_thick, n_wave], covered)`` for one SCA; the wavelength
    grid is the first model's (or a uniform ``wave_step`` [A] grid over its range)."""
    wave = np.asarray(models[0][1].relative_transmission(thick[0], sca=sca).wave, dtype=float)
    if np.any(np.diff(wave) <= 0):
        raise ValueError("model wavelength grid is not ascending")
    if wave_step:
        if getattr(models[0][1], "name", "") == "v5":     # drop the held-edge padding points
            wave = wave[1:-1]
        wave = np.arange(np.ceil(wave[0] / wave_step) * wave_step, wave[-1] + 1e-9, float(wave_step))
    ratio = np.empty((len(models), thick.size, wave.size))
    covered = {}
    for im, (n, model) in enumerate(models):
        for it, t in enumerate(thick):
            pert = model.relative_transmission(t, sca=sca)
            ratio[im, it] = np.interp(wave, pert.wave, pert.thru, left=1.0, right=1.0)
        if sca in getattr(model, "swept_range", {}):
            covered[n] = model.swept_range[sca]
    return wave, ratio, covered


def write_detcor_map(path, models, thicknesses, sca=10, prop_name="ICE_THICKNESS",
                     scas=None, wave_step=None):
    """Write DETCOR_MJD's DETCOR_FILE: R(lambda; t) = T(t)/T(0) in SNANA's long layout.

    ``models``: ``[(column_name, IceModel), ...]``; names start with ``RATIO`` and the
    first is the one ``DETCOR_MJD`` uses. Per-SCA models (comm, v5) are evaluated at
    ``sca``; the others ignore it. Wavelength grid = the first model's, Angstrom, or a
    uniform ``wave_step`` [A] grid.

    ``scas``: a list of SCAs -> one map per SCA in ONE file, with a ``DETNUM`` column
    (= SCA) that SNANA's per-detector DETCOR reads (``genmag_detcor.c``, Dec 2026);
    the sim then needs each SIMLIB obs's detector, ``IDEXPT(DETNUM)``. ``scas=None``
    writes the detector-independent layout (no DETNUM column) for ``sca``.

    Returns ``{(sca, name): (min, max) thickness the model really covers}`` for swept
    per-SCA models (comm; above ``max`` its ratio is held flat)."""
    thick = np.atleast_1d(np.asarray(thicknesses, dtype=float))
    names = [n for n, _ in models]
    if len(set(names)) != len(names) or not all(n.startswith("RATIO") for n in names):
        raise ValueError(f"model column names must be unique and start with RATIO: {names}")
    per_det = scas is not None
    sca_list = [int(x) for x in scas] if per_det else [int(sca)]
    grids = {s: _ratio_grid(models, thick, s, wave_step) for s in sca_list}
    covered = {(s, n): c for s, (_, _, cov) in grids.items() for n, c in cov.items()}
    with open(path, "w") as f:
        f.write("DOCUMENTATION:\n")
        f.write(f"PURPOSE: detector-efficiency correction R(WAVE; {prop_name}) = T(p)/T(p0)\n")
        f.write("FORMAT: long; one row per (" + ("DETNUM, " if per_det else "")
                + "WAVE, property); WAVE in Angstrom\n")
        if per_det:
            f.write(f"DETNUM: Roman SCA; one map per SCA ({len(sca_list)}: "
                    f"{sca_list[0]}..{sca_list[-1]}); sim needs SIMLIB IDEXPT(DETNUM)\n")
        for n, m in models:
            f.write(f"MODEL: {n} <- {getattr(m, 'response_path', type(m).__name__)}\n")
            for s in sca_list:
                if getattr(m, "name", "") == "comm":
                    f.write(f"  SCA: {s} (centre pixel), chromatic only (gray off)\n")
                elif getattr(m, "name", "") == "v5":
                    o = m.optics(s)
                    f.write(f"  SCA: {s}, median r over {o['n_superpixels']} superpixels, "
                            f"cos_theta {o['cos_theta']:.5f}, chromatic only (gray off)\n")
        w0 = grids[sca_list[0]][0]
        f.write(f"GRID: NWAVE={w0.size}  N{prop_name}={thick.size} "
                f"({thick.min():g}..{thick.max():g})" + (f"  NDETNUM={len(sca_list)}" if per_det else "") + "\n")
        f.write(f"USAGE_KEY: DETCOR_MJD: {prop_name} {names[0]} <MJD_FILE> <DETCOR_FILE>\n")
        f.write("USAGE_CODE: snlc_sim.exe\n")
        f.write("DOCUMENTATION_END:\n\n")
        f.write("VARNAMES: ROW " + ("DETNUM " if per_det else "") + f"WAVE {prop_name} "
                + " ".join(names) + "\n")
        row = 0
        for s in sca_list:
            wave, ratio, _ = grids[s]
            det = f"{s} " if per_det else ""
            for iw, w in enumerate(wave):
                for it, t in enumerate(thick):
                    row += 1
                    vals = " ".join(f"{ratio[im, it, iw]:.6f}" for im in range(len(models)))
                    f.write(f"ROW: {row} {det}{w:.2f} {t:.1f} {vals}\n")
    return covered


def main(argv=None):
    """``handshaker-icemap``: dump the ice multiplier grid R(lambda; t).

    Default: SNANA sim DETCOR_FILE from the v5 model ($HANDSHAKER_V5_MODEL), every
    SCA in one file with a DETNUM column, 0-300 nm in 10 nm steps, 50 A wavelengths:

        handshaker-icemap -o roman_ice_map_v5.dat
        handshaker-icemap --model RATIO_V5=v5:/path/ice_response_model_v5.h5 -o map.dat
        handshaker-icemap --sca 10 -o map_sca10.dat           # one SCA, no DETNUM column
        handshaker-icemap --thickness 137.4 -o one.dat        # single thickness

    Other models are still selectable (one RATIO column per --model):

        handshaker-icemap --model RATIO_COMM=comm --model RATIO_THUSHARA=thushara --sca 10 -o both.dat

    The released (thushara) wide map for the MAGCOR fitter:

        handshaker-icemap --format wide -o roman_ice_map_10nm.dat
        handshaker-icemap --format wide --native -o map_native.dat    # ecsv columns as-is
    """
    import argparse
    p = argparse.ArgumentParser(prog="handshaker-icemap", description=main.__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-o", "--output", default="roman_ice_map_v5.dat")
    p.add_argument("--tmin", type=float, default=0.0, help="loop start [nm] (default 0)")
    p.add_argument("--tmax", type=float, default=300.0, help="loop end [nm], inclusive (default 300)")
    p.add_argument("--step", type=float, default=10.0, help="loop step [nm] (default 10)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--thickness", type=float, nargs="+", help="explicit thickness(es) [nm] instead of the loop")
    g.add_argument("--native", action="store_true", help="wide only: write the response's own columns")
    p.add_argument("--response", help="wide only: response ecsv (default: bundled SCA10 thushara)")
    p.add_argument("--wave-unit", choices=["A", "nm"], default="A")
    p.add_argument("--format", choices=["detcor", "wide"], default="detcor",
                   help="detcor (default): SNANA DETCOR_MJD long layout for snlc_sim.exe; "
                        "wide: one column per thickness from the released (thushara) ecsv")
    p.add_argument("--model", action="append", metavar="RATIO_NAME=SPEC",
                   help="detcor only, repeatable: SPEC = thushara | <file>.ecsv | soc:<file> | "
                        "comm | comm:<path|s3|version> | v5 | v5:<h5|version> "
                        "(default RATIO_V5=v5)")
    p.add_argument("--sca", nargs="+", default=["all"],
                   help="detcor: SCA(s) for per-SCA models (v5, comm): numbers or 'all' (default); with "
                        "more than one (or --detnum), one file with a DETNUM column, one map per SCA")
    p.add_argument("--detnum", action="store_true",
                   help="detcor: write the DETNUM column even for a single SCA")
    p.add_argument("--wave-step", type=float, default=None,
                   help="detcor: resample R onto a uniform grid of this step [A] "
                        "(default 50 for v5, the model's own grid otherwise; 0 = own grid)")
    p.add_argument("--prop-name", default="ICE_THICKNESS", help="detcor: property column name")
    a = p.parse_args(argv)
    thick = (None if a.native else a.thickness if a.thickness is not None
             else thickness_grid(a.tmin, a.tmax, a.step))
    if a.format == "wide":
        print(f"Wrote ice map {write_ice_map(a.output, a.response, a.wave_unit, thick)}")
        return 0
    if thick is None:
        p.error("--native is for --format wide")
    specs = a.model or ["RATIO_V5=v5"]
    if any("=" not in s for s in specs):
        p.error("--model must be RATIO_NAME=SPEC")
    models = [(n, build_ice_model(v)) for n, v in (s.split("=", 1) for s in specs)]
    if a.wave_step is None:
        a.wave_step = 50.0 if getattr(models[0][1], "name", "") == "v5" else None
    a.wave_step = a.wave_step or None
    scas = parse_scas(a.sca)
    per_det = len(scas) > 1 or a.detnum
    covered = write_detcor_map(a.output, models, thick, sca=scas[0], prop_name=a.prop_name,
                               scas=scas if per_det else None, wave_step=a.wave_step)
    for (sca, n), (lo, hi) in covered.items():
        if thick.max() > hi + 1e-6:
            print(f"WARNING: {n}: model only reaches {hi:.1f} nm on SCA {sca}; "
                  f"rows above that hold the {hi:.1f} nm ratio")
    print(f"Wrote DETCOR map {a.output}: {len(thick)} {a.prop_name} x columns "
          f"{[n for n, _ in models]}, " + (f"DETNUM = SCA {scas}" if per_det else f"SCA {scas[0]}"))
    return 0


def parse_scas(tokens):
    """``["all"]`` -> 1..18; otherwise the listed SCA numbers."""
    tokens = [str(t) for t in np.atleast_1d(tokens)]
    if [t.lower() for t in tokens] == ["all"]:
        return list(range(1, 19))
    scas = [int(t) for t in tokens]
    if any(not 1 <= s <= 18 for s in scas):
        raise ValueError(f"SCA must be 1..18 or 'all': {tokens}")
    return scas


# --------------------------------------------------------------------------
# Ice-multiplied SNANA filter files (kcor FILTPATH)
# --------------------------------------------------------------------------
def write_ice_filter_dir(src_dir, dst_dir, ice, pattern="*.dat", note=""):
    """Multiply every 2-column filter file ``src_dir/<pattern>`` by the PERTURBATION
    ``ice`` (a :class:`Transmission`, wave in A) and write it under the same name in
    ``dst_dir``, on the file's own wavelength grid. Point kcor's FILTPATH at
    ``dst_dir``. Returns the written paths."""
    import glob

    from .filters import _load_two_column
    if not ice.is_perturbation:
        raise TypeError("ice must be a PERTURBATION Transmission")
    paths = sorted(glob.glob(os.path.join(str(src_dir), pattern)))
    if not paths:
        raise FileNotFoundError(f"no {pattern} in {src_dir}")
    os.makedirs(dst_dir, exist_ok=True)
    out = []
    for p in paths:
        w, t = _load_two_column(p)
        ti = t * np.interp(w, ice.wave, ice.thru, left=1.0, right=1.0)
        q = os.path.join(str(dst_dir), os.path.basename(p))
        with open(q, "w") as f:
            f.write(f"# {os.path.basename(p)} x {ice.name}{(' ; ' + note) if note else ''}\n")
            for wi, v in zip(w, ti):
                f.write(f"{wi:10.3f}  {v:.6e}\n")
        out.append(q)
    return out


def main_filters(argv=None):
    """``handshaker-icefilt``: SNANA filter files multiplied by the ice ratio, one
    directory per SCA (``<out>/SCA<nn>/``), for kcor's FILTPATH.

        # v5, per SCA, at a fixed thickness
        handshaker-icefilt --filters $SNDATA_ROOT/filters/ROMAN/20210614 \\
            --model v5 --sca all --thickness 150 -o FILT_v5_150nm

        # v5 at the thickness the model gives each SCA at an MJD (SCA median)
        handshaker-icefilt --filters ... --model v5:/path/ice_response_model_v5.h5 \\
            --sca 1 10 --mjd 61340.0 -o FILT_v5_mjd61340
    """
    import argparse
    p = argparse.ArgumentParser(prog="handshaker-icefilt", description=main_filters.__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--filters", required=True, help="directory of nominal 2-column filter files")
    p.add_argument("--pattern", default="*.dat", help="filter file glob (default *.dat)")
    p.add_argument("--model", default="v5", help="ice model spec (as --model of handshaker-icemap; default v5)")
    p.add_argument("--sca", nargs="+", default=["all"], help="SCA numbers or 'all' (default all)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--thickness", type=float, help="ice thickness [nm], the same for every SCA")
    g.add_argument("--mjd", type=float, help="thickness from the model at this MJD, per SCA (v5 only)")
    p.add_argument("-o", "--output", required=True, help="output root; one SCA<nn>/ directory per SCA")
    a = p.parse_args(argv)
    model = build_ice_model(a.model)
    if a.mjd is not None and not hasattr(model, "thickness_at"):
        p.error("--mjd needs a model with a thickness history (v5)")
    for sca in parse_scas(a.sca):
        thk = a.thickness if a.mjd is None else model.thickness_at(sca, a.mjd)
        ice = model.relative_transmission(thk, sca=sca)
        note = f"SCA {sca}, {thk:.2f} nm" + (f" at MJD {a.mjd:.5f}" if a.mjd is not None else "") \
            + f", {getattr(model, 'response_path', type(model).__name__)}"
        d = os.path.join(a.output, f"SCA{sca:02d}")
        n = len(write_ice_filter_dir(a.filters, d, ice, a.pattern, note))
        print(f"SCA {sca:2d}: {thk:7.2f} nm -> {n} filters in {d}")
    return 0


def simlib_obs_mjds(path):
    """``{DETNUM: sorted unique MJDs}`` over a SIMLIB's ``S:`` rows
    (``S: MJD IDEXPT[*NEXP](DETNUM[,X,Y]) BAND ...``); rows without a DETNUM go
    under key None."""
    import re
    by_det = {}
    for line in open(path):
        w = line.split()
        if len(w) < 3 or w[0] != "S:":
            continue
        m = re.search(r"\((\d+)", w[2])
        by_det.setdefault(int(m.group(1)) if m else None, set()).add(round(float(w[1]), 5))
    if not by_det:
        raise ValueError(f"no S: rows in {path}")
    return {d: np.array(sorted(v)) for d, v in by_det.items()}


def simlib_detnums(path):
    """``(sorted DETNUMs, min MJD, max MJD, n unique MJDs without DETNUM)`` of a SIMLIB."""
    by_det = simlib_obs_mjds(path)
    allm = np.concatenate(list(by_det.values()))
    dets = sorted(d for d in by_det if d is not None)
    return dets, float(allm.min()), float(allm.max()), len(by_det.get(None, []))


def main_mjd(argv=None):
    """``handshaker-icemjd``: DETCOR_MJD's MJD_FILE, ice thickness vs MJD from the
    decon model of :func:`handshaker.modelspec.mjd_ice_thickness`
    (thickness = rate * ((MJD - epoch0) mod period); epoch0 = a decon end).

    Default: one sawtooth per SCA at that SCA's v5 deposition rate, DETNUM column:

        handshaker-icemjd --simlib HLTDS.SIMLIB --epoch0 61521.4 --period 20 --length 2 \\
            -o roman_ice_vs_mjd_v5.dat          # detectors + MJD range from the SIMLIB
        handshaker-icemjd --mjd-min 61521.4 --mjd-max 63082 --epoch0 61521.4 --period 20 \\
            -o roman_ice_vs_mjd_v5.dat          # all 18 SCAs
        handshaker-icemjd --rate-model none --rate 12 --mjd-min 61521.4 --mjd-max 63082 \\
            -o roman_ice_vs_mjd.dat             # one rate, no DETNUM column

    Use the same --epoch0/--period/--length as snana/simlib_mjd_mask.py and the
    same --epoch0/--period/--rate as the MAGCOR file.
    """
    import argparse
    p = argparse.ArgumentParser(prog="handshaker-icemjd", description=main_mjd.__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--simlib", default=None,
                   help="take the detectors (S: rows' IDEXPT(DETNUM)) and the MJD range from this SIMLIB: "
                        "one sawtooth per DETNUM it uses, in a DETNUM column (replaces --sca/--mjd-min/--mjd-max)")
    p.add_argument("--simlib-mjds", action=argparse.BooleanOptionalAction, default=True,
                   help="with --simlib: also write a row at every observation MJD of each DETNUM "
                        "(default on; --no-simlib-mjds -> sawtooth breakpoints only)")
    p.add_argument("--mjd-min", type=float, help="first MJD (<= earliest observation)")
    p.add_argument("--mjd-max", type=float, help="last MJD (>= latest observation)")
    p.add_argument("--epoch0", type=float, default=DECON_EPOCH0_MJD, help="MJD a decon ends (thickness 0)")
    p.add_argument("--period", type=float, default=DECON_PERIOD_DAYS, help="decon period [days]")
    p.add_argument("--length", type=float, default=DECON_LENGTH_DAYS,
                   help="decon duration [days] (documentation only here; the SIMLIB mask uses it)")
    p.add_argument("--rate", type=float, default=DEFAULT_ICE_RATE_NM_PER_DAY, help="ice growth [nm/day]")
    p.add_argument("--prop-name", default="ICE_THICKNESS")
    p.add_argument("--rate-model", default="v5", metavar="SPEC",
                   help="per-SCA rates from an ice model with deposition rates: v5 (default, "
                        "$HANDSHAKER_V5_MODEL) | v5:<h5|version>; its time-averaged rate per SCA, written "
                        "with a DETNUM column. 'none' -> one --rate for every detector")
    p.add_argument("--sca", nargs="+", default=["all"], help="with --rate-model: SCAs or 'all' (default all)")
    p.add_argument("-o", "--output", default="roman_ice_vs_mjd.dat")
    a = p.parse_args(argv)
    scas = parse_scas(a.sca)
    if a.simlib:
        dets, lo, hi, n_none = simlib_detnums(a.simlib)
        if n_none:
            p.error(f"{n_none} S: rows of {a.simlib} have no IDEXPT(DETNUM)")
        scas = dets
        a.mjd_min = lo - 1.0 if a.mjd_min is None else a.mjd_min
        a.mjd_max = hi + 1.0 if a.mjd_max is None else a.mjd_max
        print(f"SIMLIB {a.simlib}: DETNUM {dets}, MJD {lo:.4f}-{hi:.4f}")
    if a.mjd_min is None or a.mjd_max is None:
        p.error("give --mjd-min and --mjd-max, or --simlib")
    if a.mjd_max <= a.mjd_min:
        p.error("--mjd-max must be > --mjd-min")
    mjds_by_det = None
    if a.simlib and a.simlib_mjds:
        mjds_by_det = simlib_obs_mjds(a.simlib)
    rates = model = None
    if a.rate_model and a.rate_model.lower() == "none":
        a.rate_model = None
    if a.rate_model:
        model = build_ice_model(a.rate_model)
        if not hasattr(model, "mean_rate_nm_per_day"):
            p.error("--rate-model needs a model with deposition rates (v5)")
        rates = {s: model.mean_rate_nm_per_day(s) for s in scas}
    elif a.simlib:                       # same rate on every SIMLIB detector, still per DETNUM
        rates = {s: a.rate for s in scas}
    for s, r in (rates or {}).items():
        print(f"SCA {s:2d}: {r:.3f} nm/day")
    mjd, thk = write_thickness_vs_mjd(a.output, a.mjd_min, a.mjd_max, a.rate, a.period,
                                      a.epoch0, a.length, a.prop_name, rates_by_det=rates,
                                      rate_source=getattr(model, "response_path", None) if rates else None,
                                      mjds_by_det=mjds_by_det)
    n_rows = sum(1 for line in open(a.output) if line.startswith("ROW:"))
    print(f"Wrote {n_rows} rows to {a.output} (MJD {a.mjd_min:.3f}-{a.mjd_max:.3f}"
          + (f", DETNUM {sorted(rates)}" if rates else f", rate {a.rate:g} nm/day")
          + (", a row at every SIMLIB observation MJD" if mjds_by_det else ", breakpoints only") + ")")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
