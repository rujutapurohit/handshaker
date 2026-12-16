"""Plot handshaker magcor output.

``plot_magcor`` makes a 4-panel diagnostic from a magcor table (magcor vs wavecor,
filter shift vs SCA, ice magcor vs thickness, component distributions).

Run:  handshaker-plot out/magcor/magcor.csv [-o magcor_diagnostics.png]
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt  # backend left as-is so notebooks keep inline display

from .logging_utils import get_logger

log = get_logger("plots")


def plot_magcor(tbl, path="magcor_diagnostics.png"):
    """4-panel diagnostic from a magcor table (handshaker.magcor_table output).

    (1) magcor_total vs wavecor -- the magcor<->wavecor equivalence test;
    (2) magcor_shift vs SCA -- the field-dependent (per-SCA) filter effect;
    (3) magcor_ice vs ice thickness -- the ice effect;
    (4) distributions of the three magcor components [mmag].
    Saves to ``path`` and returns the figure.
    """
    mmag = 1e3
    bands = sorted(tbl["band"].dropna().unique())
    colors = {b: plt.cm.tab10(i % 10) for i, b in enumerate(bands)}
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))

    has_wave = "magcorwave_total" in tbl.columns
    for b in bands:
        s = tbl[tbl.band == b]
        if has_wave:
            ax[0, 0].scatter(mmag * s.magcorwave_total, mmag * s.magcor_total,
                             s=25, color=colors[b], alpha=0.7, label=b)
        ax[0, 1].scatter(s.sca, mmag * s.magcor_shift, s=25, color=colors[b], alpha=0.7, label=b)
        ax[1, 0].scatter(s.ice_thickness_nm, mmag * s.magcor_ice, s=25, color=colors[b], alpha=0.7, label=b)

    if has_wave:  # magcor (exact) vs wavecor-corrected mag; equivalence => the 1:1 line
        lo = mmag * min(tbl.magcorwave_total.min(), tbl.magcor_total.min())
        hi = mmag * max(tbl.magcorwave_total.max(), tbl.magcor_total.max())
        ax[0, 0].plot([lo, hi], [lo, hi], "--", color="grey", lw=1, label="1:1")
    ax[0, 0].set(xlabel="wavecor-corrected mag [mmag]", ylabel="magcor_total (exact) [mmag]",
                 title="magcor vs wavecor-corrected mag")
    ax[0, 1].set(xlabel="SCA", ylabel="magcor_shift [mmag]", title="filter shift vs SCA (field dependence)")
    ax[1, 0].set(xlabel="ice thickness [nm]", ylabel="magcor_ice [mmag]", title="ice magcor vs thickness")
    for a in (ax[0, 0], ax[0, 1], ax[1, 0]):
        a.axhline(0, lw=0.5, color="k"); a.grid(alpha=0.3); a.legend(fontsize=8, ncol=2)

    # residuals: magcor - wavecor-corrected mag (the non-wavelength-shift part)
    if "resid_total" in tbl.columns:
        for col, c in [("resid_shift", "C0"), ("resid_ice", "C1"), ("resid_total", "C2")]:
            if col in tbl.columns:
                ax[1, 1].hist(mmag * tbl[col].dropna(), bins=20, alpha=0.5, color=c, label=col)
        ax[1, 1].set(xlabel="magcor − wavecor-corrected mag [mmag]", ylabel="count",
                     title="residual: non-wavelength-shift part")
    else:
        for col, c in [("magcor_shift", "C0"), ("magcor_ice", "C1"), ("magcor_total", "C2")]:
            ax[1, 1].hist(mmag * tbl[col].dropna(), bins=20, alpha=0.5, color=c, label=col)
        ax[1, 1].set(xlabel="magcor [mmag]", ylabel="count", title="magcor distributions")
    ax[1, 1].legend(fontsize=8); ax[1, 1].grid(alpha=0.3)

    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
        log.info("wrote magcor diagnostics to %s", path)
    return fig


def main(argv=None) -> int:
    import matplotlib
    matplotlib.use("Agg")  # headless for the CLI (login node / no display)
    p = argparse.ArgumentParser(prog="handshaker-plot", description="Plot a handshaker magcor table.")
    p.add_argument("magcor_csv", help="magcor.csv written by handshaker / handshaker-magcor")
    p.add_argument("-o", "--output", default=None, help="PNG path (default <csv dir>/magcor_diagnostics.png)")
    args = p.parse_args(argv)
    out = args.output or os.path.join(os.path.dirname(os.path.abspath(args.magcor_csv)), "magcor_diagnostics.png")
    plot_magcor(pd.read_csv(args.magcor_csv), path=out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
