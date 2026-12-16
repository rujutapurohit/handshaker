"""Water-ice throughput model for Roman WFI.

Ice accreting on the cold optics multiplies the nominal throughput by a
wavelength-dependent, thickness-dependent factor T(t)/T(t=0). handshaker treats
that factor as a :class:`~handshaker.filters.Transmission` PERTURBATION composed
onto the nominal bandpass.

The default model is **v5** (:class:`V5IceModel`): the commissioning ice response
(``ice_response``, roman-wfi-throughput), one thin-film reflectance per SCA. Its
h5 file is found from ``$HANDSHAKER_V5_MODEL`` (see :func:`default_v5_model`).
The older models stay selectable by flag: ``thushara``/``released`` and ``comm``.

The "released" model reads the interim transmission-vs-thickness response
delivered by the calibration group (``spectral_responses_SCA<n>.ecsv``): columns
``T_ratio_d<thickness>nm`` giving T(t)/T(t=0) at a grid of ice thicknesses. For a
requested thickness we linearly interpolate between the two bracketing columns,
per wavelength. Wavelengths in the ecsv are in nm and are converted to Angstrom
to match the filter bandpasses.

Ice *thickness* per observation is taken from ``obs.ice_thickness_nm`` when
supplied. The toy deposition-vs-position/MJD model in :mod:`ice_rep_sim` (needs
the growth-rate mosaic ``.npz``) can compute a thickness from (SCA, pixel, MJD)
instead; that path is exposed via :meth:`ReleasedIceModel.thickness_from_position`
but is not required for the default per-observation-thickness workflow, so the
model runs without the mosaic file.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache

import numpy as np
from astropy.table import Table

from .filters import Transmission, TransmissionKind
from .logging_utils import get_logger

log = get_logger("ice")

NM_TO_ANGSTROM = 10.0
_BUNDLED_RESPONSE = "data/spectral_responses_SCA10.ecsv"


def _bundled_response_path() -> str:
    """Absolute path to the ice response ecsv shipped inside the package."""
    from importlib.resources import files
    return str(files("handshaker").joinpath(_BUNDLED_RESPONSE))


@lru_cache(maxsize=None)
def _load_response(path: str):
    """Load a released response ecsv -> (wave_A, thicknesses_nm, ratio[nwave, nthick])."""
    tab = Table.read(path)
    wave_a = np.asarray(tab["wavelength"], dtype=float) * NM_TO_ANGSTROM
    cols = []
    for name in tab.colnames:
        if "_d" in name and name.endswith("nm"):
            thick = float(name[name.find("_d") + 2:name.find("nm")])
            cols.append((thick, name))
    cols.sort()
    thicknesses = np.array([t for t, _ in cols])
    ratio = np.column_stack([np.asarray(tab[name], dtype=float) for _, name in cols])
    log.debug("loaded ice response %s: %d wavelengths, thicknesses %s nm",
              path, len(wave_a), thicknesses.tolist())
    return wave_a, thicknesses, ratio


class IceModel:
    """Common interface: a thickness per observation and a throughput factor."""

    def thickness_nm(self, obs) -> float:
        raise NotImplementedError

    def relative_transmission(self, thickness_nm: float, band=None, sca=None) -> Transmission:
        """T(t)/T(0) as a PERTURBATION :class:`Transmission` (wave in Angstrom).

        ``sca`` is used by models whose ice ratio varies per SCA (v5, comm); the
        released/none models ignore it. ``band`` is accepted for API compatibility
        and ignored by every model.
        """
        raise NotImplementedError

    def apply(self, wave, thru, obs):
        """Return ``thru`` multiplied by the ice factor at this observation's thickness."""
        raise NotImplementedError


class NoIceModel(IceModel):
    """Ice disabled: zero thickness, throughput unchanged."""

    name = "none"

    def thickness_nm(self, obs) -> float:
        return 0.0

    def relative_transmission(self, thickness_nm: float, band=None, sca=None) -> Transmission:
        wave = np.array([1000.0, 30000.0])
        return Transmission(wave, np.ones_like(wave), TransmissionKind.PERTURBATION, name="ice_none")

    def apply(self, wave, thru, obs):
        return np.asarray(thru, dtype=float)


class ReleasedIceModel(IceModel):
    """Ice throughput from a released transmission-vs-thickness response ecsv."""

    name = "released"

    def __init__(self, response_path: str | None = None):
        self.response_path = response_path or _bundled_response_path()
        # Fail fast with a clear message if the response file is missing/unreadable.
        _load_response(self.response_path)
        m = re.search(r"SCA(\d+)", os.path.basename(self.response_path))
        self.sca = int(m.group(1)) if m else None

    def thickness_nm(self, obs) -> float:
        if getattr(obs, "ice_thickness_nm", None) is not None:
            return float(obs.ice_thickness_nm)
        return 0.0

    def thickness_from_position(self, sca, pix_row_col, mjd, rate_mosaic_path=None) -> float:
        """Toy deposition thickness from (SCA, pixel, MJD) via :mod:`ice_rep_sim`.

        Requires the growth-rate mosaic ``.npz``. Not used by the default workflow
        (which takes thickness straight from the observation); provided so the
        rep-sim path is available once the mosaic is on disk.
        """
        from . import ice_rep_sim
        if rate_mosaic_path is not None:
            ice_rep_sim.rate_mosaic_filename = rate_mosaic_path
        return float(ice_rep_sim.ice_thickness(sca, pix_row_col, mjd))

    def relative_transmission(self, thickness_nm: float, band=None, sca=None) -> Transmission:
        wave_a, thicknesses, ratio = _load_response(self.response_path)
        t = float(thickness_nm)
        lo, hi = thicknesses.min(), thicknesses.max()
        if t < lo or t > hi:
            log.warning("ice thickness %.1f nm outside response grid [%.0f, %.0f]; clamping", t, lo, hi)
            t = min(max(t, lo), hi)
        idx = int(np.clip(np.searchsorted(thicknesses, t, side="right") - 1, 0, len(thicknesses) - 2))
        t0, t1 = thicknesses[idx], thicknesses[idx + 1]
        w = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
        r = (1.0 - w) * ratio[:, idx] + w * ratio[:, idx + 1]
        return Transmission(wave_a, r, TransmissionKind.PERTURBATION, name=f"ice_{t:.0f}nm")

    def apply(self, wave, thru, obs):
        thk = self.thickness_nm(obs)
        thru = np.asarray(thru, dtype=float)
        if thk <= 0:
            return thru
        pert = self.relative_transmission(thk)
        factor = np.interp(wave, pert.wave, pert.thru, left=1.0, right=1.0)
        return thru * factor


class SocIceModel(ReleasedIceModel):
    """Official SOC ice response (not available yet).

    Same mechanism as the released model but reads a SOC-delivered response ecsv;
    set ``ice.response_path`` once it exists. Errors clearly until then.
    """

    name = "soc"

    def __init__(self, response_path=None):
        if not response_path:
            raise NotImplementedError(
                "SOC ice model not available yet; set ice.response_path when it is.")
        super().__init__(response_path=response_path)


class CommIceModel(IceModel):
    """Ice throughput from the commissioning ice response model (``ice_response_model``).

    Unlike the released/SOC models (a fixed response-vs-thickness ecsv), this is
    driven by the flight ``IceResponseModel`` (v3): a function of SCA, pixel and
    time. Per observation,

      * :meth:`thickness_nm` reads the physical ice thickness the model predicts at
        that observation's real (SCA, pixel, MJD);
      * :meth:`relative_transmission` returns the chromatic ratio R(lambda)=T(t)/T(0)
        the model gives for that SCA, interpolated to the requested thickness.

    The ratio is built per SCA from a one-time sweep of the model over its epochs
    (``gray=False``: the achromatic per-decon gray level belongs in the flux
    zeropoint, not the chromatic magcor), cached by SCA. Needs ``ice_response_model``
    importable and its model file reachable (S3 or the Roman platform mount); the
    import is lazy, so handshaker still imports without it.
    """

    name = "comm"

    def __init__(self, model=None, ref_sca=10, ref_xy=(2000, 2000), gray=False,
                 dmax_nm=310.0, step_nm=10.0):
        """``model``: an ``IceResponseModel``, or a path/s3 URI/version string it
        accepts (None -> the default release). ``ref_sca``/``ref_xy``: the SCA and
        pixel used when an observation has no SCA (or for the thickness->R table's
        pixel). ``gray``: include the achromatic per-decon level (default off)."""
        if hasattr(model, "response"):     # already an IceResponseModel (or a duck-typed stand-in)
            self.model = model
        else:                              # a path / s3 URI / version string -> load it
            from ice_response_model import IceResponseModel
            self.model = IceResponseModel(model)
        self.ref_sca = int(ref_sca)
        self.ref_xy = (int(ref_xy[0]), int(ref_xy[1]))
        self.gray = bool(gray)
        self.sca = self.ref_sca
        self._thick = np.arange(0.0, float(dmax_nm) + 1e-6, float(step_nm))
        self._wave_a = np.asarray(self.model.wavelength_nm, float) * NM_TO_ANGSTROM
        self._tables: dict = {}       # sca -> ratio[n_wave, n_thick]

    def _table(self, sca):
        """R(lambda; thickness) for one SCA centre as ratio[n_wave, n_thick]; cached.

        Swept from the model's own thickness(t) and response(t): at a fixed position
        and gray off, R is a function of thickness, so we sort the epochs by the
        model's thickness and resample onto ``self._thick``."""
        sca = self.ref_sca if sca is None else int(sca)
        if sca not in self._tables:
            m = self.model
            x, y = self.ref_xy
            tg = np.arange(np.datetime64(str(m.t0_utc)[:19]),
                           np.datetime64(str(m.t_last_utc)[:19]), np.timedelta64(2, "h"))
            th = np.asarray(m.thickness(sca, x, y, tg))[0]
            ok = np.isfinite(th)
            th = th[ok]
            lam = np.asarray(m.wavelength_nm, float)
            R = np.asarray(m.response(sca, x, y, tg[ok], lam, gray=self.gray))[0]  # (n_time, n_wave)
            o = np.argsort(th)
            # thickness span the model actually reaches: beyond it the table is clamped flat
            self.swept_range = getattr(self, "swept_range", {})
            self.swept_range[sca] = (float(th.min()), float(th.max()))
            self._tables[sca] = np.array(
                [np.interp(self._thick, th[o], R[o, j]) for j in range(lam.size)])  # (n_wave, n_thick)
        return self._tables[sca]

    def thickness_nm(self, obs) -> float:
        if getattr(obs, "ice_thickness_nm", None) is not None:
            return float(obs.ice_thickness_nm)
        if getattr(obs, "sca", None) is None or getattr(obs, "mjd", None) is None:
            return 0.0
        from astropy.time import Time
        px = (obs.extras or {}).get("pixel") if getattr(obs, "extras", None) else None
        x, y = px if px else self.ref_xy
        t = Time(float(obs.mjd), format="mjd").utc.isot
        d = float(np.asarray(self.model.thickness(int(obs.sca), x, y, t))[0, 0])
        return d if np.isfinite(d) else 0.0

    def relative_transmission(self, thickness_nm: float, band=None, sca=None) -> Transmission:
        ratio = self._table(sca)
        t = float(np.clip(thickness_nm, self._thick.min(), self._thick.max()))
        i = int(np.clip(np.searchsorted(self._thick, t, side="right") - 1, 0, len(self._thick) - 2))
        t0, t1 = self._thick[i], self._thick[i + 1]
        w = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
        r = (1.0 - w) * ratio[:, i] + w * ratio[:, i + 1]
        return Transmission(self._wave_a, r, TransmissionKind.PERTURBATION,
                            name=f"ice_flight_sca{self.ref_sca if sca is None else int(sca)}_{t:.0f}nm")

    def apply(self, wave, thru, obs):
        thk = self.thickness_nm(obs)
        thru = np.asarray(thru, dtype=float)
        if thk <= 0:
            return thru
        pert = self.relative_transmission(thk, band=getattr(obs, "band", None),
                                          sca=getattr(obs, "sca", None))
        return thru * np.interp(wave, pert.wave, pert.thru, left=1.0, right=1.0)


FlightIceModel = CommIceModel     # back-compat alias; the flag is 'comm'


V5_MODEL_ENV = "HANDSHAKER_V5_MODEL"


def default_v5_model():
    """The v5 model handshaker uses when none is given: ``$HANDSHAKER_V5_MODEL`` (an
    h5 path or a release version), else None -> ``ice_response``'s own release lookup
    (``$ICE_RESPONSE_ROOT`` or the SMDC mount)."""
    return os.environ.get(V5_MODEL_ENV) or None


def _open_v5(model, nuisance):
    """An ``ice_response`` ``IceResponse`` from an object, an h5 path, a release
    version (``"v5"``) or None (the default release). Times after the model's last RCS
    epoch are refused (``extrapolate="deny"``)."""
    if hasattr(model, "native") and hasattr(model, "response"):
        return model
    try:
        from ice_response import release
        from ice_response import wfi_ice_response as w
    except ImportError as e:            # pragma: no cover - depends on the environment
        raise ImportError(
            "the v5 ice model needs the ice_response package: put the directory that holds "
            "ice_response/ (the roman-wfi-throughput checkout) on PYTHONPATH") from e
    if model is None:
        model = default_v5_model()
    if model is None and not os.environ.get("ICE_RESPONSE_ROOT") and not os.path.isdir("/mnt/smdc-rom-com-ops"):
        raise FileNotFoundError(
            f"no v5 ice model given: set ${V5_MODEL_ENV}=/path/ice_response_model_v5.h5 "
            "(or pass v5:<h5 path>)")
    src = None if model is None else str(model)
    if src and (src.endswith((".h5", ".hdf5")) or os.path.exists(src)):
        import h5py
        with h5py.File(src, "r") as f:
            has_nu = "nuisance" in f
        return w.open_model(src, nuisance=nuisance if has_nu else None, extrapolate="deny")
    return release.open_release(src, nuisance=nuisance, extrapolate="deny")


class V5IceModel(IceModel):
    """Ice throughput from the v5 commissioning ice response model, per SCA.

    v5 (``ice_response``, the roman-wfi-throughput repository) gives the response of
    each 16x16-pixel superpixel as a thin film,

        P(lambda; d) = S(d) / S(0),
        S(d) = (1 - |r|^2) / (1 + b^2 |r|^2 + 2 b |r| cos(arg r + 2 k s d cos_theta)),

    with its own complex reflectance ``r(lambda)`` and thickness history ``d(t)``.
    Here each SCA gets ONE ``r(lambda)``: the median (real and imaginary parts
    separately) over up to ``n_sample`` reportable superpixels of the SCA, with
    the SCA's median ``cos_theta``. The response at any thickness then comes from the
    film formula directly, so it is exact at that r for every thickness (no sweep of
    the model's epochs, and no table to interpolate).

    * :meth:`relative_transmission` -- R(lambda) for a thickness and SCA (chromatic
      only). Outside the model's 475-2350 nm it holds the edge values out to
      1000 and 30000 A, so a filter's tail sees no step.
    * :meth:`thickness_nm` -- ``obs.ice_thickness_nm`` if set; else the model's
      thickness at the observation's SCA and MJD: at ``obs.meta["x"], ["y"]``
      (full-SCA pixels) if given, else the SCA's median. Times the model does not
      cover (before its first epoch, in a decon gap, after its last RCS epoch)
      raise ``ValueError``: no silent zero.
    * :meth:`gray_factor` -- the achromatic term (a zeropoint, kept out of the
      transmission); ``gray=True`` multiplies it in :meth:`apply`.
    * :meth:`deposition_rate_nm_per_day` -- the SCA's median rate per rate block,
      for the sawtooth thickness of survey sims (v5 covers 2026-09-12..11-18 only).
    """

    name = "v5"

    def __init__(self, model=None, nuisance="constrained", n_sample=2048, seed=0,
                 step_nm=1.0, ref_sca=10, gray=False):
        """``model``: an ``IceResponse``, an h5 path, a release version, or None (the
        default release). ``nuisance``: ``constrained`` (recommended for photometry),
        ``free``, or None. ``step_nm``: the wavelength step of the returned ratio."""
        self.model = _open_v5(model, nuisance)
        self.response_path = str(self.model.source)
        self.n_sample = int(n_sample)
        self.seed = int(seed)
        self.step_nm = float(step_nm)
        self.ref_sca = int(ref_sca)
        self.sca = self.ref_sca
        self.gray = bool(gray)
        self._optics: dict = {}

    # ------------------------------------------------------------ per-SCA optics
    def _sca(self, sca):
        s = self.ref_sca if sca is None else int(sca)
        if not 1 <= s <= 18:
            raise ValueError(f"SCA {s} outside 1..18")
        return s

    def superpixels(self, sca):
        """The reportable superpixel indices of ``sca`` used for its median (a seeded
        sample of at most ``n_sample``)."""
        nat = self.model.native
        nb = nat.n_bin
        s = self._sca(sca)
        g0 = (s - 1) * nb * nb
        g = g0 + np.flatnonzero(nat.reportable[g0:g0 + nb * nb])
        if g.size == 0:
            raise ValueError(f"SCA {s}: no reportable superpixels in {self.response_path}")
        if g.size > self.n_sample:
            g = np.sort(np.random.default_rng(self.seed + s).choice(g, self.n_sample, replace=False))
        return g

    def optics(self, sca):
        """``{lam_nm, r, b, ks, cos_theta, n_superpixels}`` of ``sca``; cached."""
        s = self._sca(sca)
        if s not in self._optics:
            from ice_response import wfi_ice_response_core as core
            nat = self.model.native
            lo, hi = self.model.wavelength_range
            st = self.step_nm
            lam = np.arange(np.ceil(lo / st - 1e-9) * st, hi + 1e-9, st)
            g = self.superpixels(s)
            R = np.concatenate([nat.reflectance(k, lam) for k in np.array_split(g, max(1, g.size // 256))])
            r = np.median(R.real, axis=0) + 1j * np.median(R.imag, axis=0)
            n, b = nat.optics(lam)
            ct = float(np.median(nat.cos_theta[g]))
            ks, _ = core.snell_k(lam, n, [ct], nat.n_snell_ref, nat.chromatic)
            self._optics[s] = dict(lam_nm=lam, r=r, b=b, ks=ks[0], cos_theta=ct, n_superpixels=int(g.size))
        return self._optics[s]

    def ratio(self, thickness_nm, sca=None):
        """``(lam_nm, P)``: P(lambda; d) of ``sca`` at physical thickness(es) ``d`` [nm];
        P has shape ``(n_lam,)`` for a scalar d, else ``(n_d, n_lam)``."""
        from ice_response import wfi_ice_response_core as core
        o = self.optics(sca)
        d = np.asarray(thickness_nm, float)
        S0 = core.film_power(o["r"], o["b"], o["ks"], 0.0)
        Sd = core.film_power(o["r"], o["b"], o["ks"], d[..., None] * o["cos_theta"])
        return o["lam_nm"], Sd / S0

    def relative_transmission(self, thickness_nm: float, band=None, sca=None) -> Transmission:
        s = self._sca(sca)
        lam, P = self.ratio(float(thickness_nm), s)
        wave = np.r_[1000.0, lam * NM_TO_ANGSTROM, 30000.0]
        thru = np.r_[P[0], P, P[-1]]
        return Transmission(wave, thru, TransmissionKind.PERTURBATION,
                            name=f"ice_v5_sca{s}_{float(thickness_nm):.0f}nm")

    # ------------------------------------------------------------ time
    def _hours(self, mjd):
        from astropy.time import Time
        t = Time(np.atleast_1d(np.asarray(mjd, float)), format="mjd", scale="utc").isot
        h = self.model.hours(list(t))
        ok = np.asarray(self.model.valid(h), bool)
        if not ok.all():
            raise ValueError(
                f"MJD {np.atleast_1d(mjd)[~ok].tolist()} not covered by {self.response_path} "
                f"(before its first epoch or in a decon gap; last RCS epoch {self.model.last_epoch_utc})")
        return h

    def thickness_at(self, sca, mjd, x=None, y=None):
        """Physical thickness [nm] at ``mjd`` (scalar or array): at full-SCA pixel
        ``(x, y)`` if given, else the median over the SCA's superpixels."""
        nat = self.model.native
        h = self._hours(mjd)                      # raises outside the model's coverage
        s = self._sca(sca)
        if x is not None and y is not None:
            g = nat.superpixel([s], [x], [y])
            d = nat.thickness(g, h)[0]
        else:
            d = np.median(nat.thickness(self.superpixels(s), h), axis=0)
        return float(d[0]) if np.ndim(mjd) == 0 else d

    def thickness_nm(self, obs) -> float:
        if getattr(obs, "ice_thickness_nm", None) is not None:
            return float(obs.ice_thickness_nm)
        if getattr(obs, "sca", None) is None or getattr(obs, "mjd", None) is None:
            return 0.0
        meta = getattr(obs, "meta", None) or {}
        return self.thickness_at(obs.sca, float(obs.mjd), meta.get("x"), meta.get("y"))

    def gray_factor(self, sca, mjd):
        """The SCA's median achromatic factor at ``mjd`` (1 = none)."""
        nat = self.model.native
        h = self._hours(mjd)
        gfac = np.median(nat.gray(self.superpixels(sca), h), axis=0)
        return float(gfac[0]) if np.ndim(mjd) == 0 else gfac

    def deposition_rate_nm_per_day(self, sca):
        """``[(episode, start_utc, rate)]``: the SCA's median deposition rate [nm/day]
        in each of the model's rate blocks."""
        nat = self.model.native
        a = float(np.median(np.exp(nat.log_a[self.superpixels(sca)])))
        return [(int(e), nat.utc(t0), 24.0 * a * float(m)) for (e, t0, _), m in zip(nat.blocks, nat.mult)]

    def mean_rate_nm_per_day(self, sca):
        """The SCA's median time-averaged deposition rate [nm/day] over the model's rate
        blocks (the deposited thickness over the time the blocks span): one number per
        SCA for the decon sawtooth of survey sims."""
        nat = self.model.native
        dur = np.array([b - a for (_, a, b) in nat.blocks], float)
        mean_mult = float(np.sum(np.asarray(nat.mult, float) * dur) / np.sum(dur))
        return 24.0 * mean_mult * float(np.median(np.exp(nat.log_a[self.superpixels(sca)])))

    def apply(self, wave, thru, obs):
        thk = self.thickness_nm(obs)
        thru = np.asarray(thru, dtype=float)
        sca = getattr(obs, "sca", None)
        if thk > 0:
            pert = self.relative_transmission(thk, band=getattr(obs, "band", None), sca=sca)
            thru = thru * np.interp(wave, pert.wave, pert.thru, left=1.0, right=1.0)
        if self.gray and sca is not None and getattr(obs, "mjd", None) is not None:
            thru = thru * self.gray_factor(sca, float(obs.mjd))
        return thru


_MODELS = {
    "thushara": "released",  # the released ice model (Thushara's)
    "released": "released",
    "true": "released",
    "soc": "soc",            # official SOC ice response (not available yet)
    "comm": "comm",          # commissioning IceResponseModel: per SCA/pixel/time
    "flight": "comm",        # back-compat aliases
    "v3": "comm",
    "v5": "v5",              # commissioning ice response v5 (ice_response), per-SCA median r
    "none": "none",
    "off": "none",
}


DEFAULT_ICE_MODEL = "v5"


def get_ice_model(flag=DEFAULT_ICE_MODEL, response_path=None, **_ignored) -> IceModel:
    """Build an :class:`IceModel` from a config source/flag.

    'thushara'/'released' -> the released model; 'soc' -> the SOC response (needs
    ``response_path``); 'comm' (aliases 'flight'/'v3') -> the commissioning IceResponseModel
    (``response_path`` optionally a model path/version); 'v5' -> the v5 ``ice_response`` model,
    per-SCA median reflectance (``response_path`` optionally an h5 path or release version,
    default ``$HANDSHAKER_V5_MODEL``); 'none' -> disabled. Default: 'v5'.
    """
    key = _MODELS.get(str(flag).lower())
    if key is None:
        raise ValueError(f"unknown ice source {flag!r}; choose 'v5' (default), 'thushara', "
                         "'comm', 'soc', or 'none'")
    if key == "none":
        log.info("ice model disabled (flag=%s)", flag)
        return NoIceModel()
    if key == "soc":
        log.info("using SOC ice model from %s", response_path)
        return SocIceModel(response_path=response_path)
    if key == "comm":
        log.info("using commissioning ice model (IceResponseModel %s)", response_path or "default release")
        return CommIceModel(model=response_path)
    if key == "v5":
        log.info("using v5 ice response model (%s), per-SCA median r", response_path or "default release")
        return V5IceModel(model=response_path)
    true = ReleasedIceModel(response_path=response_path)
    log.info("using released (thushara) ice model from %s", true.response_path)
    return true
