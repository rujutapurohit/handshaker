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
"""

from __future__ import annotations

import csv

import numpy as np

from .filters import Transmission, compose
from .ice import ReleasedIceModel, _load_response
from .modelspec import mjd_ice_thickness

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


def main(argv=None):
    """``handshaker-icemap``: dump the ice multiplier grid R(lambda; t).

        handshaker-icemap -o roman_ice_map_10nm.dat                 # 0-300 nm, 10 nm bins
        handshaker-icemap --tmin 0 --tmax 300 --step 5 -o map.dat
        handshaker-icemap --thickness 137.4 -o one.dat              # single thickness
        handshaker-icemap --native -o map_native.dat                # ecsv columns as-is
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
    a = p.parse_args(argv)
    thick = (None if a.native else a.thickness if a.thickness is not None
             else thickness_grid(a.tmin, a.tmax, a.step))
    print(f"Wrote ice map {write_ice_map(a.output, a.response, a.wave_unit, thick)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
