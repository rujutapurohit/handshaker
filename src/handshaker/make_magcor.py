#!/usr/bin/env python
"""Build the MAGCOR_FILE for a Roman SNANA sim: WAVECOR, optional ICE_THICK,
and MAGCOR (0 placeholder or handshaker's ice magcor). One script for all of it.

    VARNAMES: ROW CID MJD BAND SCA WAVECOR [ICE_THICK] MAGCOR

Columns
-------
WAVECOR    filter shift [A] per band-key (char after '/' in BAND, e.g. "Z087-Z/p").
ICE_THICK  (--ice-col) ice thickness [nm] at the obs MJD -- the ice analog of
           WAVECOR: the fitter multiplies the band transmission by the ice map
           R(lambda; t) = T(t)/T(0) instead of shifting it.
MAGCOR     --magcor zero (default): 0 placeholder.
           --magcor ice: K-giant-referenced ice magcor, SALT3 at sim truth,
             MAGCOR = dmag_SN - dmag_Kgiant,  dmag = -2.5 log10[C(nom*ice)/C(nom)].
           Needs --filters-dir and --kgiant.

MJD -> thickness (used by --ice-col and --magcor ice)
-----------------------------------------------------
default       toy decon model: rate 50nm/4.60d, reset every 20 d from MJD 61295.0
              (--rate / --period / --epoch0 to change)
--ice-table   CSV with MJD,THICKNESS_NM (e.g. simlib_decon.py's <out>_ice.csv);
              nearest MJD within --mjd-tol days.

Examples
--------
  # WAVECOR only, MAGCOR=0 (the old make_magcor_roman.py)
  python make_magcor.py --genversion $SNDATA_ROOT/SIM/MYSIM -o MYSIM.MAGCOR

  # + ICE_THICK column
  python make_magcor.py --genversion ... -o MYSIM.MAGCOR --ice-col --write-map roman_ice_map.dat

  # + ICE_THICK and MAGCOR filled with the ice magcor
  python make_magcor.py --genversion ... -o MYSIM.MAGCOR --ice-col --magcor ice \\
      --filters-dir $SNDATA_ROOT/filters/ROMAN/20210614 --kgiant data/kf06t2_stiswfcnic_006.SED

--genversion is the SNANA sim output dir (.LIST + *HEAD/PHOT.FITS[.gz]); CIDs come
from the sim, so run the sim on the SIMLIB first.
"""

import argparse
import glob
import os
import sys

import numpy as np
from astropy.io import fits

# ---- WAVECOR / SCA machinery ------------------------------------------------
# Wavecor [A] per band-key = char after '/' in BAND (e.g. "Z087-Z/p" -> 'p').
WAVECOR = {
    'a': 3.034743, 'b': 0.0, 'c': -15.645429, 'd': -9.047145, 'e': -9.624221,
    'f': -23.687393, 'g': -35.608254, 'h': -30.761735, 'i': -38.974908,
    'j': 2.792135, 'k': 0.0, 'l': -14.373832, 'm': -8.315911, 'n': -8.845913,
    'o': -21.747907, 'p': -32.661116, 'q': -28.226710, 'r': -35.739461,
    's': 3.496308, 't': 0.0, 'u': -18.000851, 'v': -10.413929, 'w': -11.077687,
    'x': -27.237029, 'y': -40.907726, 'z': -35.352628, 'A': -44.764242,
    'B': 5.299038, 'C': 0.0, 'D': -27.302776, 'E': -15.791303, 'F': -16.798229,
    'G': -41.325814, 'H': -62.099046, 'I': -53.655418, 'J': -67.962877,
    'K': 4.819989, 'L': 0.0, 'M': -24.810511, 'N': -14.354519, 'O': -15.269327,
    'P': -37.537002, 'Q': -56.369242, 'R': -48.717374, 'S': -61.680876,
    'T': 6.273980, 'U': 0.0, 'V': -32.305786, 'W': -18.688902, 'X': -19.880171,
    'Y': -48.884550, 'Z': -73.426607, '0': -63.453454, '1': -80.350666,
}
# Band-key -> the SCA pair sharing that throughput (kcor FILTER list). Without a
# DETNUM column the SCA is ambiguous within the pair; we take the first.
_SCA_GROUPS = ["abcdefghi", "jklmnopqr", "stuvwxyzA", "BCDEFGHIJ", "KLMNOPQRS", "TUVWXYZ01"]
_SCA_FIRST = [1, 2, 3, 4, 5, 6, 7, 8, 9]
_SCA_SECOND = [10, 11, 12, 14, 13, 15, 18, 17, 16]
SCA_PAIR = {ch: (_SCA_FIRST[i], _SCA_SECOND[i]) for grp in _SCA_GROUPS for i, ch in enumerate(grp)}
# single-char SNANA band -> Roman filter stem (for nominal filter files)
CHAR_TO_STEM = {"R": "R062", "Z": "Z087", "Y": "Y106", "J": "J129",
                "H": "H158", "F": "F184", "K": "K213", "W": "W146"}


_GROUP_BAND = "RZYJHF"          # band letter of each _SCA_GROUPS entry
# (band letter, SCA) -> band-key, the inverse of SCA_PAIR
KEY_FOR_BAND_SCA = {(_GROUP_BAND[g], sca): ch
                    for g, grp in enumerate(_SCA_GROUPS) for i, ch in enumerate(grp)
                    for sca in (_SCA_FIRST[i], _SCA_SECOND[i])}


def band_letter(band):
    """'Z087-Z/p' -> 'Z'; 'Z/p' -> 'Z'; 'Z' -> 'Z'."""
    return band.split("/")[0].split("-")[-1]


def key_of(band, sca=None):
    """Band-key for WAVECOR/SCA lookup.

    'Z087-Z/p' -> 'p' (key in the BAND string). A bare band ('Z', as in the K25
    SIMLIB) carries no key: it's derived from (letter, SCA) when the SCA is known,
    else None. A bare letter must NOT be used as a key itself -- 'R','Z','Y','J',
    'H','F' are all real keys of *other* band/SCA combos.
    """
    if "/" in band:
        return band.split("/")[-1]
    if sca is not None:
        return KEY_FOR_BAND_SCA.get((band_letter(band), int(sca)))
    return None


def _no_key(band, sca, what, strict):
    if strict:
        why = (f"no SCA mapping for SCA {sca}" if sca is not None else
               "no '/key' in BAND and no SCA/DETNUM column in PHOT")
        sys.exit(f"ERROR: cannot get {what} for band '{band}': {why}. "
                 "Use --lenient for WAVECOR=0 / SCA=0.")


def wavecor_for_band(band, sca=None, strict=True):
    k = key_of(band, sca)
    if k not in WAVECOR:
        _no_key(band, sca, "WAVECOR", strict)
        return 0.0
    return WAVECOR[k]


def sca_for_band(band, strict=True):
    k = key_of(band)
    if k not in SCA_PAIR:
        _no_key(band, None, "SCA", strict)
        return 0
    return SCA_PAIR[k][0]


def filter_stem(filt):
    """'Z087-Z' -> 'Z087'; single char 'Z' -> 'Z087' (nominal filter name)."""
    s = filt.split("-")[0]
    return CHAR_TO_STEM.get(s, s)


def find_fits_pairs(genversion):
    lists = glob.glob(os.path.join(genversion, "*.LIST"))
    if not lists:
        sys.exit(f"ERROR: no .LIST file found in {genversion}")
    if len(lists) > 1:
        sys.exit(f"ERROR: multiple .LIST files in {genversion}: {lists}")

    def resolve(path):
        stem = path[:-3] if path.endswith(".gz") else path
        hits = glob.glob(stem) + glob.glob(stem + ".gz")
        return hits[0] if hits else None

    pairs = []
    for line in open(lists[0]):
        e = line.strip()
        if not e or e.startswith("#"):
            continue
        base = os.path.join(genversion, os.path.basename(e))
        if "HEAD.FITS" in base:
            head_n, phot_n = base, base.replace("HEAD.FITS", "PHOT.FITS")
        elif "PHOT.FITS" in base:
            head_n, phot_n = base.replace("PHOT.FITS", "HEAD.FITS"), base
        else:
            sys.exit(f"ERROR: unrecognized .LIST entry (no HEAD/PHOT): {e}")
        head, phot = resolve(head_n), resolve(phot_n)
        if head is None or phot is None:
            sys.exit(f"ERROR: HEAD/PHOT not found for .LIST entry {e}")
        pairs.append((head, phot))
    if not pairs:
        sys.exit(f"ERROR: no usable entries in {lists[0]}")
    print(f"Read {len(pairs)} file(s) from {os.path.basename(lists[0])}")
    return pairs


def pick_col(cols, cands, required_in=None):
    u = {c.upper(): c for c in cols}
    for c in cands:
        if c.upper() in u:
            return u[c.upper()]
    if required_in:
        sys.exit(f"ERROR: none of {cands} in {required_in}; columns: {list(cols)}")
    return None


# ---- ice magcor engine (validated: K-vs-K = 0, vs SNANA < 0.1 mmag) ---------
class IceMagcor:
    def __init__(self, filters_dir, kgiant_path, ice_flag="thushara"):
        from handshaker.grid import WaveGrid
        from handshaker.filters import RomanDirFilterSource
        from handshaker.ice import get_ice_model
        from handshaker.sed import kgiant_sed, SALT3SEDModel
        self.grid = WaveGrid()
        self.nom = RomanDirFilterSource(filters_dir)
        self.ice = get_ice_model(ice_flag)
        wk, fk = kgiant_sed(path=kgiant_path).rest_frame()
        self.kflux = self.grid.regrid(wk, fk, fill=0.0)
        self.salt = SALT3SEDModel()
        self._band, self._sed = {}, {}

    def _dmag(self, flux, nom_thru, ice_factor):
        wl, integ = self.grid.wave, self.grid.integrate
        cn = integ(flux * nom_thru * wl)
        ci = integ(flux * nom_thru * ice_factor * wl)
        return np.nan if (cn <= 0 or ci <= 0) else -2.5 * np.log10(ci / cn)

    def sn_flux(self, x1, c, z, trest):
        key = (round(x1, 4), round(c, 4), round(z, 5), round(trest, 2))
        if key not in self._sed:
            wr, fr = self.salt.rest_frame(epoch=trest, x1=x1, c=c)
            self._sed[key] = self.grid.regrid(wr * (1 + z), fr, fill=0.0)
        return self._sed[key]

    def __call__(self, sn_flux, stem, thickness):
        if thickness <= 0:
            return 0.0
        k = (stem, round(thickness, 3))
        if k not in self._band:
            nom_thru = self.nom.nominal(stem).on_grid(self.grid).thru
            pert = self.ice.relative_transmission(thickness, band=stem)
            ice_factor = self.grid.regrid(pert.wave, pert.thru, fill=1.0)
            self._band[k] = (nom_thru, ice_factor, self._dmag(self.kflux, nom_thru, ice_factor))
        nom_thru, ice_factor, dk = self._band[k]
        d = self._dmag(sn_flux, nom_thru, ice_factor)
        return (d - dk) if np.isfinite(d) and np.isfinite(dk) else 0.0


# ---- main ------------------------------------------------------------------
def main(argv=None):
    from handshaker.icecor import decon_thickness, thickness_from_table, write_ice_map
    from handshaker.modelspec import (DECON_EPOCH0_MJD, DECON_PERIOD_DAYS,
                                      DEFAULT_ICE_RATE_NM_PER_DAY)

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--genversion", required=True, help="SNANA sim output dir (.LIST + HEAD/PHOT)")
    ap.add_argument("-o", "--outfile", default="out_magcor_roman.dat")
    ap.add_argument("--ice-col", action="store_true", help="add the ICE_THICK column")
    ap.add_argument("--magcor", choices=["zero", "ice"], default="zero",
                    help="MAGCOR content: zero placeholder (default) or ice magcor")
    g = ap.add_argument_group("MJD -> ice thickness")
    g.add_argument("--ice-table", help="CSV MJD,THICKNESS_NM (overrides the decon model)")
    g.add_argument("--mjd-tol", type=float, default=0.01, help="--ice-table MJD match tolerance [d]")
    g.add_argument("--rate", type=float, default=DEFAULT_ICE_RATE_NM_PER_DAY, help="growth [nm/day]")
    g.add_argument("--period", type=float, default=DECON_PERIOD_DAYS, help="decon period [days]")
    g.add_argument("--epoch0", type=float, default=DECON_EPOCH0_MJD, help="decon epoch-0 MJD")
    m = ap.add_argument_group("ice magcor (--magcor ice)")
    m.add_argument("--filters-dir", help="nominal Roman filter dir")
    m.add_argument("--kgiant", help="K-giant SED path")
    m.add_argument("--ice", default="thushara", help="ice model flag (thushara|soc|polyfit)")
    ap.add_argument("--write-map", metavar="PATH", help="also write the ice map R(lambda;t) table")
    ap.add_argument("--lenient", action="store_true",
                    help="unknown band-keys -> WAVECOR 0 / SCA 0 instead of exiting")
    args = ap.parse_args(argv)

    use_ice = args.ice_col or args.magcor == "ice"
    if args.magcor == "ice" and not (args.filters_dir and args.kgiant):
        ap.error("--magcor ice needs --filters-dir and --kgiant")
    if use_ice:
        if args.ice_table:
            thick = thickness_from_table(args.ice_table, tol_days=args.mjd_tol)
            ice_src = f"ice table {os.path.basename(args.ice_table)}"
        else:
            thick = decon_thickness(rate_nm_per_day=args.rate, decon_period_days=args.period,
                                    epoch0_mjd=args.epoch0)
            ice_src = (f"decon model rate={args.rate:.4f} nm/d period={args.period:g} d "
                       f"epoch0={args.epoch0:g}")
    engine = IceMagcor(args.filters_dir, args.kgiant, args.ice) if args.magcor == "ice" else None
    strict = not args.lenient

    rows, sca_found = [], False
    for head_f, phot_f in find_fits_pairs(args.genversion):
        with fits.open(head_f) as hdu:
            h = hdu[1].data
            hc = h.columns.names
            cid = h[pick_col(hc, ["SNID", "CID"], head_f)]
            i0, i1 = h["PTROBS_MIN"], h["PTROBS_MAX"]
            if engine:
                x1 = h[pick_col(hc, ["SIM_SALT2x1", "SIM_x1"], head_f)]
                cc = h[pick_col(hc, ["SIM_SALT2c", "SIM_c"], head_f)]
                z = h[pick_col(hc, ["SIM_REDSHIFT_CMB", "SIM_ZCMB", "SIM_REDSHIFT_HELIO"], head_f)]
                pk = h[pick_col(hc, ["SIM_PEAKMJD", "PEAKMJD"], head_f)]
        with fits.open(phot_f) as hdu:
            p = hdu[1].data
            pc = p.columns.names
            mjd = p[pick_col(pc, ["MJD"], phot_f)]
            band = p[pick_col(pc, ["BAND", "FLT"], phot_f)]
            sca_col = pick_col(pc, ["SCA", "DETNUM", "CCDNUM", "IMGNUM", "CCDID"])
            sca = p[sca_col] if sca_col else None
        sca_found |= sca is not None

        for k in range(len(cid)):
            c = str(cid[k]).strip()
            for j in range(i0[k] - 1, i1[k]):          # 1-based inclusive pointers
                b = str(band[j]).strip()
                if b in ("", "-"):
                    continue
                mj = float(mjd[j])
                filt = b.split("/")[0]                   # e.g. "Z087-Z" or "Z"
                s = int(sca[j]) if sca is not None else sca_for_band(b, strict)
                row = {"ROW": f"{c}-{mj:.3f}-{filt}", "CID": c, "MJD": mj, "BAND": filt,
                       "SCA": s,
                       "WAVECOR": wavecor_for_band(b, s if sca is not None else None, strict),
                       "MAGCOR": 0.0}
                if use_ice:
                    row["ICE_THICK"] = thick(mj)
                if engine:
                    trest = (mj - float(pk[k])) / (1.0 + float(z[k]))
                    flux = engine.sn_flux(float(x1[k]), float(cc[k]), float(z[k]), trest)
                    row["MAGCOR"] = engine(flux, filter_stem(filt), row["ICE_THICK"])
                rows.append(row)

    if not sca_found:
        print("WARNING: no DETNUM/SCA column in PHOT; SCA from band-key "
              "(first of each SCA pair -- ambiguous).", file=sys.stderr)

    cols = ["ROW", "CID", "MJD", "BAND", "SCA", "WAVECOR"] + (["ICE_THICK"] if args.ice_col else []) + ["MAGCOR"]
    with open(args.outfile, "w") as f:
        f.write("DOCUMENTATION:\n")
        f.write("  PURPOSE:  MAGCOR table for Roman SNANA sim (handshaker make_magcor.py)\n")
        f.write("  WAVECOR:  filter shift [A] per band-key\n")
        if args.ice_col:
            f.write(f"  ICE_THICK: ice thickness [nm] from {ice_src}; "
                    "multiply band transmission by R(lambda;ICE_THICK)\n")
        if engine:
            f.write(f"  MAGCOR:   ice magcor (K-giant referenced, SALT3 truth, ice={args.ice}) "
                    f"from {ice_src}\n")
        else:
            f.write("  MAGCOR:   0 placeholder\n")
        f.write("  USAGE_KEY:   MAGCOR_FILE\n  USAGE_CODE:  snlc_fit.exe\nDOCUMENTATION_END:\n\n")
        f.write("VARNAMES: " + " ".join(cols) + "\n")
        for r in rows:
            vals = [r["ROW"], r["CID"], f"{r['MJD']:.4f}", r["BAND"], str(r["SCA"]), f"{r['WAVECOR']:.6f}"]
            if args.ice_col:
                vals.append(f"{r['ICE_THICK']:.3f}")
            vals.append(f"{r['MAGCOR']:.5f}" if engine else f"{r['MAGCOR']:.4f}")
            f.write("ROW: " + " ".join(vals) + "\n")

    msg = f"Wrote {len(rows)} rows to {args.outfile}"
    if use_ice and rows:
        th = np.array([r["ICE_THICK"] for r in rows])
        msg += f"; ICE_THICK {th.min():.1f}-{th.max():.1f} nm"
    if engine and rows:
        mc = np.array([r["MAGCOR"] for r in rows])
        msg += f"; MAGCOR [mmag] median {1e3*np.median(mc):.2f}, range {1e3*mc.min():.1f}..{1e3*mc.max():.1f}"
    print(msg)
    if args.write_map:
        print(f"Wrote ice map {write_ice_map(args.write_map)}")


if __name__ == "__main__":
    main()
