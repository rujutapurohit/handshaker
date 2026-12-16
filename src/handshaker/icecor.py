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
  (released / soc / commissioning), one RATIO column per model.
"""

from __future__ import annotations

import csv

import numpy as np

from .filters import Transmission, compose
from .ice import ReleasedIceModel, _load_response, get_ice_model
from .modelspec import (DECON_EPOCH0_MJD, DECON_LENGTH_DAYS, DECON_PERIOD_DAYS,
                        DEFAULT_ICE_RATE_NM_PER_DAY, mjd_ice_thickness)

ICE_COLUMN = "ICE_THICK"


def simlib_detnums(path):
    """(sorted DETNUMs, min MJD, max MJD, n rows without DETNUM) over a SIMLIB's
    S: rows (S: MJD IDEXPT[*NEXP](DETNUM[,X,Y]) BAND ...)."""
    import re
    dets, mjds, n_none = set(), [], 0
    for line in open(path):
        w = line.split()
        if len(w) < 3 or w[0] != "S:":
            continue
        mjds.append(float(w[1]))
        m = re.search(r"\((\d+)", w[2])          # 252(11) -> 11
        if m:
            dets.add(int(m.group(1)))
        else:
            n_none += 1
    if not mjds:
        raise ValueError(f"no S: rows in {path}")
    return sorted(dets), min(mjds), max(mjds), n_none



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
def ice_perturbed_bandpass(nominal: Transmission, thickness_nm, ice_model=None, band=None):
    """Nominal FULL bandpass x ice factor R(lambda; t) -> FULL Transmission.

    The ice analog of a WAVECOR shift: instead of ``T(lambda - dlam)`` it is
    ``T(lambda) * R(lambda; t)``. ``thickness_nm <= 0`` returns ``nominal``.
    """
    if thickness_nm is None or thickness_nm <= 0:
        return nominal
    ice_model = ice_model or ReleasedIceModel()
    return compose(nominal, ice_model.relative_transmission(thickness_nm, band=band))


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


def write_thickness_vs_mjd(path, mjd_min, mjd_max, rate_nm_per_day=DEFAULT_ICE_RATE_NM_PER_DAY,
                           decon_period_days=DECON_PERIOD_DAYS, epoch0_mjd=DECON_EPOCH0_MJD,
                           decon_length_days=DECON_LENGTH_DAYS, prop_name="ICE_THICKNESS",
                           rates_by_det=None, rate_source=None):
    if rates_by_det:
        dets = sorted(int(d) for d in rates_by_det)
        tabs = {d: thickness_vs_mjd(mjd_min, mjd_max, float(rates_by_det[d]), decon_period_days, epoch0_mjd)
                for d in dets}
    else:
        dets = [None]
        tabs = {None: thickness_vs_mjd(mjd_min, mjd_max, rate_nm_per_day, decon_period_days, epoch0_mjd)}
    with open(path, "w") as f:
        # ... DOCUMENTATION block (unchanged, plus DETNUM / RATES lines) ...
        f.write("VARNAMES: ROW " + ("DETNUM " if rates_by_det else "") + f"MJD {prop_name}\n")
        i = 0
        for d in dets:                       # all rows of detector 1, then detector 2, ...
            mjd, thk = tabs[d]
            for m, t in zip(mjd, thk):
                i += 1
                f.write(f"ROW: {i} " + (f"{d} " if d is not None else "") + f"{m:.5f} {t:.4f}\n")
    return tabs[dets[0]]


def write_thickness_vs_mjd(path, mjd_min, mjd_max, rate_nm_per_day=DEFAULT_ICE_RATE_NM_PER_DAY,
                           decon_period_days=DECON_PERIOD_DAYS, epoch0_mjd=DECON_EPOCH0_MJD,
                           decon_length_days=DECON_LENGTH_DAYS, prop_name="ICE_THICKNESS"):
    """Write DETCOR_MJD's MJD_FILE: ``VARNAMES: ROW MJD ICE_THICKNESS``."""
    mjd, thk = thickness_vs_mjd(mjd_min, mjd_max, rate_nm_per_day, decon_period_days, epoch0_mjd)
    with open(path, "w") as f:
        f.write("DOCUMENTATION:\n")
        f.write(f"  PURPOSE: {prop_name} vs. MJD for SNANA DETCOR_MJD key\n")
        f.write(f"  DECON: rate={rate_nm_per_day:g} nm/day period={decon_period_days:g} d "
                f"length={decon_length_days:g} d epoch0={epoch0_mjd:.5f} "
                "(thickness = rate*((MJD-epoch0) mod period); decon = the length days before each reset)\n")
        f.write("  NOTES: sawtooth breakpoints; SNANA interpolates linearly in MJD\n")
        f.write(f"  USAGE_KEY:  DETCOR_MJD: {prop_name} <RATIO_NAME> <MJD_FILE> <DETCOR_FILE>\n")
        f.write("  USAGE_CODE: snlc_sim.exe\n")
        f.write("DOCUMENTATION_END:\n\n")
        f.write(f"VARNAMES: ROW MJD {prop_name}\n")
        for i, (m, t) in enumerate(zip(mjd, thk), start=1):
            f.write(f"ROW: {i} {m:.5f} {t:.4f}\n")
    return mjd, thk


def build_ice_model(spec):
    """Ice model from a short spec: ``thushara`` | ``released`` | ``<file>.ecsv`` |
    ``soc:<file>`` | ``comm`` | ``comm:<path|s3 URI|version>``."""
    flag, _, src = str(spec).partition(":")
    if flag.endswith(".ecsv"):
        flag, src = "released", spec
    model = get_ice_model(flag, response_path=src or None)
    if getattr(model, "name", "") == "comm":
        model.response_path = f"IceResponseModel({src or 'default release'})"
    return model


def write_detcor_map(path, models, thicknesses, sca=10, prop_name="ICE_THICKNESS"):
    """Write DETCOR_MJD's DETCOR_FILE: R(lambda; t) = T(t)/T(0) in SNANA's long layout.

    ``models``: ``[(column_name, IceModel), ...]``; names start with ``RATIO`` and the
    first is the one ``DETCOR_MJD`` uses. Per-SCA models (comm) are evaluated at
    ``sca``; the others ignore it. Wavelength grid = the first model's, Angstrom.
    Returns ``{name: (min, max) thickness the model really covers}`` for per-SCA
    models (above ``max`` the commissioning ratio is held flat)."""
    thick = np.atleast_1d(np.asarray(thicknesses, dtype=float))
    names = [n for n, _ in models]
    if len(set(names)) != len(names) or not all(n.startswith("RATIO") for n in names):
        raise ValueError(f"model column names must be unique and start with RATIO: {names}")
    wave = np.asarray(models[0][1].relative_transmission(thick[0], sca=sca).wave, dtype=float)
    if np.any(np.diff(wave) <= 0):
        raise ValueError("model wavelength grid is not ascending")
    ratio = np.empty((len(models), thick.size, wave.size))
    covered = {}
    for im, (n, model) in enumerate(models):
        for it, t in enumerate(thick):
            pert = model.relative_transmission(t, sca=sca)
            ratio[im, it] = np.interp(wave, pert.wave, pert.thru, left=1.0, right=1.0)
        if sca in getattr(model, "swept_range", {}):
            covered[n] = model.swept_range[sca]
    with open(path, "w") as f:
        f.write("DOCUMENTATION:\n")
        f.write(f"PURPOSE: detector-efficiency correction R(WAVE; {prop_name}) = T(p)/T(p0)\n")
        f.write("FORMAT: long; one row per (WAVE, property); WAVE in Angstrom\n")
        for n, m in models:
            f.write(f"MODEL: {n} <- {getattr(m, 'response_path', type(m).__name__)}\n")
            if getattr(m, "name", "") == "comm":
                f.write(f"  SCA: {sca} (centre pixel), chromatic only (gray off)\n")
        f.write(f"GRID: NWAVE={wave.size}  N{prop_name}={thick.size} "
                f"({thick.min():g}..{thick.max():g})\n")
        f.write(f"USAGE_KEY: DETCOR_MJD: {prop_name} {names[0]} <MJD_FILE> <DETCOR_FILE>\n")
        f.write("USAGE_CODE: snlc_sim.exe\n")
        f.write("DOCUMENTATION_END:\n\n")
        f.write(f"VARNAMES: ROW WAVE {prop_name} " + " ".join(names) + "\n")
        row = 0
        for iw, w in enumerate(wave):
            for it, t in enumerate(thick):
                row += 1
                vals = " ".join(f"{ratio[im, it, iw]:.6f}" for im in range(len(models)))
                f.write(f"ROW: {row} {w:.2f} {t:.1f} {vals}\n")
    return covered


def main(argv=None):
    """``handshaker-icemap``: dump the ice multiplier grid R(lambda; t).

        handshaker-icemap -o roman_ice_map_10nm.dat                 # 0-300 nm, 10 nm bins
        handshaker-icemap --tmin 0 --tmax 300 --step 5 -o map.dat
        handshaker-icemap --thickness 137.4 -o one.dat              # single thickness
        handshaker-icemap --native -o map_native.dat                # ecsv columns as-is

    SNANA sim DETCOR_FILE (long layout, any ice model, one RATIO column per --model):

        handshaker-icemap --format detcor --model RATIO_COMM=comm -o roman_ice_map_comm.dat
        handshaker-icemap --format detcor --model RATIO_COMM=comm:/path/model.h5 \\
            --model RATIO_THUSHARA=thushara --sca 10 -o both.dat
    """
    import argparse
    p = argparse.ArgumentParser(prog="handshaker-icemap", description=main.__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-o", "--output", default="roman_ice_map.dat")
    p.add_argument("--tmin", type=float, default=0.0, help="loop start [nm] (default 0)")
    p.add_argument("--tmax", type=float, default=300.0, help="loop end [nm], inclusive (default 300)")
    p.add_argument("--step", type=float, default=10.0, help="loop step [nm] (default 10)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--thickness", type=float, nargs="+", help="explicit thickness(es) [nm] instead of the loop")
    g.add_argument("--native", action="store_true", help="write the response's own columns")
    p.add_argument("--response", help="response ecsv (default: bundled SCA10)")
    p.add_argument("--wave-unit", choices=["A", "nm"], default="A")
    p.add_argument("--format", choices=["wide", "detcor"], default="wide",
                   help="wide: one column per thickness (MAGCOR fitter map); "
                        "detcor: SNANA DETCOR_MJD long layout for snlc_sim.exe")
    p.add_argument("--model", action="append", metavar="RATIO_NAME=SPEC",
                   help="detcor only, repeatable: SPEC = thushara | <file>.ecsv | soc:<file> | "
                        "comm | comm:<path|s3|version> (default RATIO_THUSHARA=thushara)")
    p.add_argument("--sca", type=int, default=10, help="detcor: SCA for per-SCA models (comm)")
    p.add_argument("--prop-name", default="ICE_THICKNESS", help="detcor: property column name")
    a = p.parse_args(argv)
    thick = (None if a.native else a.thickness if a.thickness is not None
             else thickness_grid(a.tmin, a.tmax, a.step))
    if a.format == "wide":
        print(f"Wrote ice map {write_ice_map(a.output, a.response, a.wave_unit, thick)}")
        return 0
    if thick is None:
        p.error("--native is for --format wide")
    specs = a.model or [f"RATIO_THUSHARA={a.response or 'thushara'}"]
    if any("=" not in s for s in specs):
        p.error("--model must be RATIO_NAME=SPEC")
    models = [(n, build_ice_model(v)) for n, v in (s.split("=", 1) for s in specs)]
    covered = write_detcor_map(a.output, models, thick, sca=a.sca, prop_name=a.prop_name)
    for n, (lo, hi) in covered.items():
        if thick.max() > hi + 1e-6:
            print(f"WARNING: {n}: model only reaches {hi:.1f} nm on SCA {a.sca}; "
                  f"rows above that hold the {hi:.1f} nm ratio")
    print(f"Wrote DETCOR map {a.output}: {len(thick)} {a.prop_name} x columns "
          f"{[n for n, _ in models]}")
    return 0


def main_mjd(argv=None):
    """``handshaker-icemjd``: DETCOR_MJD's MJD_FILE, ice thickness vs MJD from the
    decon model of :func:`handshaker.modelspec.mjd_ice_thickness`
    (thickness = rate * ((MJD - epoch0) mod period); epoch0 = a decon end).

        handshaker-icemjd --mjd-min 61521.4 --mjd-max 63082 \\
            --epoch0 61521.4 --period 20 --length 2 --rate 12 -o roman_ice_vs_mjd.dat

    Use the same --epoch0/--period/--length as snana/simlib_mjd_mask.py and the
    same --epoch0/--period/--rate as the MAGCOR file.
    """
    import argparse
    p = argparse.ArgumentParser(prog="handshaker-icemjd", description=main_mjd.__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mjd-min", type=float, required=True, help="first MJD (<= earliest observation)")
    p.add_argument("--mjd-max", type=float, required=True, help="last MJD (>= latest observation)")
    p.add_argument("--epoch0", type=float, default=DECON_EPOCH0_MJD, help="MJD a decon ends (thickness 0)")
    p.add_argument("--period", type=float, default=DECON_PERIOD_DAYS, help="decon period [days]")
    p.add_argument("--length", type=float, default=DECON_LENGTH_DAYS,
                   help="decon duration [days] (documentation only here; the SIMLIB mask uses it)")
    p.add_argument("--rate", type=float, default=DEFAULT_ICE_RATE_NM_PER_DAY, help="ice growth [nm/day]")
    p.add_argument("--prop-name", default="ICE_THICKNESS")
    p.add_argument("--simlib", default=None, help="take the detectors and MJD range from this SIMLIB")
    p.add_argument("-o", "--output", default="roman_ice_vs_mjd.dat")
    a = p.parse_args(argv)
    if a.mjd_max <= a.mjd_min:
        p.error("--mjd-max must be > --mjd-min")
    mjd, thk = write_thickness_vs_mjd(a.output, a.mjd_min, a.mjd_max, a.rate, a.period,
                                      a.epoch0, a.length, a.prop_name)
    print(f"Wrote {len(mjd)} rows (MJD {mjd[0]:.3f}-{mjd[-1]:.3f}, {a.prop_name} "
          f"{thk.min():.1f}-{thk.max():.1f} nm) to {a.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
