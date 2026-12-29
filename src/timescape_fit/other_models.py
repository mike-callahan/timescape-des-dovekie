"""The other cosmological models of Camilleri et al. 2024, fitted like flat LCDM and timescape.

Camilleri et al. 2024 (DES, arXiv:2406.05048, Section 7) fit 18 models besides timescape to
DES-SN5YR alone. Each is implemented here from the expansion rate E(z) = H(z)/H0 the paper
gives. The transverse comoving distance follows the paper's Eq. (comov):
D_M = (c/H0) S_k(integral of dz/E), with S_k = sinh, identity or sin for Omega_k > 0, = 0, < 0.
Radiation is neglected, as in the paper.

Two departures from the paper as printed:

- Cosmography. The paper writes a Taylor series for E(z), but its DES-SN5YR results are
  reproduced by the Taylor series of the luminosity distance instead (third order:
  q0 = -0.358, j0 = 0.14, Delta chi^2 = -3.92, against the paper's -0.362, 0.16 and about
  -3.8; the E(z) series reaches only -1.58). Both cosmography models here use that series.
- Priors. The paper does not state its prior ranges, and its code repository
  (github.com/RyanCamo/DESSN_extensions) is no longer public. The bounds below are wide
  choices of this repository; fits that end on a bound are reported as such.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import integrate, optimize, stats

from .cosmology import C_KM_S, H0_FIDUCIAL, distance_modulus
from .data import HubbleDiagram
from .fit import Likelihood, fit_model

Params = tuple[float, ...]


@dataclass(frozen=True)
class Model:
    """A model's parameters, bounds and expansion history."""

    name: str
    params: tuple[str, ...]
    bounds: tuple[tuple[float, float], ...]
    e2: Callable[[NDArray, Params], NDArray] | None = None
    """E(z)^2 on a redshift grid; NaN or values <= 0 mark parameters outside the model's domain."""
    dl: Callable[[NDArray, Params], NDArray] | None = None
    """Luminosity distance in units of c/H0, for models defined by d_L directly (cosmography)."""
    omega_k: Callable[[Params], float] = lambda p: 0.0
    lcdm_point: Callable[[float], Params] | None = None
    """Parameters that reproduce flat LCDM with the given Omega_m; None if the model cannot."""

    @property
    def k(self) -> int:
        return len(self.params)


def _cosmography_dl(z: NDArray, p: Params) -> NDArray:
    """Flat luminosity-distance series, to third (q0, j0) or fourth (q0, j0, s0) order."""
    q0, j0 = p[0], p[1]
    dl = z + 0.5 * (1 - q0) * z**2 - (1 - q0 - 3 * q0**2 + j0) * z**3 / 6
    if len(p) == 3:
        dl = dl + (2 - 2 * q0 - 15 * q0**2 - 15 * q0**3 + 5 * j0 + 10 * q0 * j0 + p[2]) * z**4 / 24
    return dl


def _ratio(num: float, den: float) -> float:
    return num / den if abs(den) > 1e-9 else np.nan


def _thaw_e2(z: NDArray, p: Params) -> NDArray:
    # w(z) = -1 + (1 + w0) exp(-alpha z); rho_de(z) / rho_de(0) = exp(3 * integral of (1 + w) / (1 + z))
    om, w0, alpha = p
    integrand = (1.0 + w0) * np.exp(-alpha * z) / (1.0 + z)
    return om * (1 + z) ** 3 + (1 - om) * np.exp(3.0 * integrate.cumulative_trapezoid(integrand, z, initial=0.0))


def _gcg_e2(z: NDArray, ok: float, a: float, zeta: float) -> NDArray:
    return ok * (1 + z) ** 2 + (1 - ok) * (a + (1 - a) * (1 + z) ** (3 * (1 + zeta))) ** (1 / (1 + zeta))


def _ide1_e2(z: NDArray, p: Params) -> NDArray:
    om, w, eps = p
    a3 = (1 + z) ** 3
    return om * a3 + (1 - om) * (_ratio(eps, w + eps) * a3 + _ratio(w, w + eps) * (1 + z) ** (3 * (1 + w + eps)))


def _ide2_e2(z: NDArray, p: Params) -> NDArray:
    om, w, eps = p
    de = (1 + z) ** (3 * (1 + w))
    return (1 - om) * de + om * (_ratio(eps, w + eps) * de + _ratio(w, w + eps) * (1 + z) ** (3 * (1 - eps)))


def _ide3_e2(z: NDArray, p: Params) -> NDArray:
    om, w, eps = p
    ox = 1 - om
    c = (om + ox * (1 + z) ** (3 * (w + eps))) ** _ratio(-eps, eps + w)
    return om * c * (1 + z) ** 3 + ox * c * (1 + z) ** (3 * (1 + w + eps))


def _dgp_e2(z: NDArray, p: Params) -> NDArray:
    ok, orc = p
    om = 1 - ok - 2 * np.sqrt(orc) * np.sqrt(1 - ok)
    if om < 0:
        return np.full_like(z, np.nan)
    return ok * (1 + z) ** 2 + (np.sqrt(om * (1 + z) ** 3 + orc) + np.sqrt(orc)) ** 2


def _gal_e2(z: NDArray, p: Params) -> NDArray:
    om, ok = p
    root = np.sqrt(1 - om - ok + 0.25 * (1 + z) ** 4 * (om * (1 + z) + ok) ** 2)
    return 0.5 * ok * (1 + z) ** 2 + 0.5 * om * (1 + z) ** 3 + root


_OM = (0.0, 1.0)
_OM_CURVED = (0.0, 1.5)
_OK = (-1.0, 1.0)
_W = (-3.0, 1.0)
_WA = (-20.0, 10.0)
_ZETA = (-0.99, 5.0)

MODELS: tuple[Model, ...] = (
    Model("Flat-LCDM", ("Om",), ((0.001, 0.999),),
          e2=lambda z, p: p[0] * (1 + z) ** 3 + 1 - p[0], lcdm_point=lambda om: (om,)),
    Model("LCDM", ("Om", "OL"), (_OM_CURVED, (-1.0, 2.0)),
          e2=lambda z, p: p[0] * (1 + z) ** 3 + (1 - p[0] - p[1]) * (1 + z) ** 2 + p[1],
          omega_k=lambda p: 1 - p[0] - p[1], lcdm_point=lambda om: (om, 1 - om)),
    Model("Flat-wCDM", ("Om", "w"), (_OM, _W),
          e2=lambda z, p: p[0] * (1 + z) ** 3 + (1 - p[0]) * (1 + z) ** (3 * (1 + p[1])),
          lcdm_point=lambda om: (om, -1.0)),
    Model("Flat-w0waCDM", ("Om", "w0", "wa"), (_OM, _W, _WA),
          e2=lambda z, p: p[0] * (1 + z) ** 3
          + (1 - p[0]) * (1 + z) ** (3 * (1 + p[1] + p[2])) * np.exp(-3 * p[2] * z / (1 + z)),
          lcdm_point=lambda om: (om, -1.0, 0.0)),
    Model("wCDM", ("Om", "Ode", "w"), (_OM_CURVED, (-1.0, 2.0), _W),
          e2=lambda z, p: p[0] * (1 + z) ** 3 + (1 - p[0] - p[1]) * (1 + z) ** 2 + p[1] * (1 + z) ** (3 * (1 + p[2])),
          omega_k=lambda p: 1 - p[0] - p[1], lcdm_point=lambda om: (om, 1 - om, -1.0)),
    Model("Flat-w0wzCDM", ("Om", "w0", "wz"), (_OM, _W, _WA),
          e2=lambda z, p: p[0] * (1 + z) ** 3 + (1 - p[0]) * (1 + z) ** (3 * (1 + p[1] - p[2])) * np.exp(3 * p[2] * z),
          lcdm_point=lambda om: (om, -1.0, 0.0)),
    Model("Cosmography-3rd", ("q0", "j0"), ((-3.0, 3.0), (-20.0, 20.0)), dl=_cosmography_dl),
    Model("Cosmography-4th", ("q0", "j0", "s0"), ((-3.0, 3.0), (-20.0, 20.0), (-100.0, 100.0)), dl=_cosmography_dl),
    Model("Thaw", ("Om", "w0", "alpha"), (_OM, _W, (1.35, 1.55)), e2=_thaw_e2,
          lcdm_point=lambda om: (om, -1.0, 1.45)),
    Model("SCG", ("Ok", "A"), (_OK, (0.0, 1.0)),
          e2=lambda z, p: p[0] * (1 + z) ** 2 + (1 - p[0]) * np.sqrt(p[1] + (1 - p[1]) * (1 + z) ** 6),
          omega_k=lambda p: p[0]),
    Model("FGCG", ("A", "zeta"), ((0.0, 1.0), _ZETA),
          e2=lambda z, p: _gcg_e2(z, 0.0, p[0], p[1]), lcdm_point=lambda om: (1 - om, 0.0)),
    Model("GCG", ("Ok", "A", "zeta"), (_OK, (0.0, 1.0), _ZETA),
          e2=lambda z, p: _gcg_e2(z, p[0], p[1], p[2]), omega_k=lambda p: p[0],
          lcdm_point=lambda om: (0.0, 1 - om, 0.0)),
    Model("NGCG", ("A", "zeta", "w"), ((0.0, 1.0), _ZETA, _W),
          e2=lambda z, p: (1 + z) ** 3 * (1 - p[0] * (1 - (1 + z) ** (3 * p[2] * (1 + p[1])))) ** (1 / (1 + p[1])),
          lcdm_point=lambda om: (1 - om, 0.0, -1.0)),
    Model("MPC", ("Om", "q", "n"), ((0.01, 1.0), (0.01, 50.0), (-2.0, 2.0)),
          e2=lambda z, p: p[0] * (1 + z) ** 3
          * (1 + (p[0] ** -p[1] - 1) * (1 + z) ** (3 * p[1] * (p[2] - 1))) ** (1 / p[1]),
          lcdm_point=lambda om: (om, 1.0, 0.0)),
    Model("IDE1", ("Om", "w", "eps"), (_OM, _W, (-3.0, 3.0)), e2=_ide1_e2, lcdm_point=lambda om: (om, -1.0, 0.0)),
    Model("IDE2", ("Om", "w", "eps"), (_OM, _W, (-3.0, 3.0)), e2=_ide2_e2, lcdm_point=lambda om: (om, -1.0, 0.0)),
    Model("IDE3", ("Om", "w", "eps"), (_OM, _W, (-3.0, 3.0)), e2=_ide3_e2, lcdm_point=lambda om: (om, -1.0, 0.0)),
    Model("DGP", ("Ok", "Orc"), (_OK, (0.0, 1.0)), e2=_dgp_e2, omega_k=lambda p: p[0]),
    Model("GAL", ("Om", "Ok"), (_OM_CURVED, _OK), e2=_gal_e2, omega_k=lambda p: p[1]),
)
"""Flat LCDM first, then the paper's models in the order of its Table 6."""

PAPER_HALF_DELTA_AIC = {
    "Cosmography-3rd": -0.9, "Cosmography-4th": -3.6, "LCDM": 0.6, "wCDM": 1.1, "Flat-w0wzCDM": -1.8,
    "Flat-w0waCDM": -1.8, "Thaw": 1.0, "SCG": 0.9, "FGCG": 0.4, "GCG": 0.4, "NGCG": 0.6, "MPC": -1.8,
    "IDE1": 1.3, "IDE2": 0.7, "IDE3": 0.1, "DGP": 0.6, "GAL": 0.9,
}
"""Camilleri et al. 2024, Table 6, DES-SN5YR alone: 1/2 Delta AIC relative to flat LCDM, for its 17
models other than flat LCDM. The paper lists Flat-w^p_0 w_a CDM, a reparameterization of
Flat-w0waCDM with the same chi^2. Flat-wCDM is quoted from the DES key paper and is not in Table 6."""


def distance_moduli(model: Model, p: Params, z: NDArray, z_hel: NDArray, n_grid: int = 4001) -> NDArray | None:
    """Distance moduli at z for parameters p, or None if p is outside the model's domain."""
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        if model.dl is not None:
            d_l = (C_KM_S / H0_FIDUCIAL) * model.dl(z, p)
            return None if np.any(d_l <= 0) else distance_modulus(d_l / (1.0 + z) ** 2, z, z_hel)
        grid = np.linspace(0.0, z.max(), n_grid)
        e2 = model.e2(grid, p)
    if not np.all(np.isfinite(e2)) or np.any(e2 <= 0):
        return None
    chi = integrate.cumulative_trapezoid(1.0 / np.sqrt(e2), grid, initial=0.0)
    ok = model.omega_k(p)
    if ok > 1e-12:
        chi = np.sinh(np.sqrt(ok) * chi) / np.sqrt(ok)
    elif ok < -1e-12:
        x = np.sqrt(-ok) * chi
        if x[-1] >= np.pi:  # beyond the antipode of a closed universe
            return None
        chi = np.sin(x) / np.sqrt(-ok)
    d_m = (C_KM_S / H0_FIDUCIAL) * np.interp(z, grid, chi)
    return distance_modulus(d_m / (1.0 + z), z, z_hel)


@dataclass(frozen=True)
class ModelFit:
    """Best fit of one model to one set of supernovae."""

    model: str
    k: int
    n_used: int
    """Number of supernovae fitted."""
    chi2: float
    params: dict[str, float]
    at_bound: tuple[str, ...]
    """Parameters whose best fit lies on (within 0.1% of the range of) one of the bounds."""


def fit_other_model(like: Likelihood, model: Model, omega_m_lcdm: float, n_scan: int = 64,
                    n_starts: int = 6) -> ModelFit:
    """Bounded Nelder-Mead from the flat LCDM point (if the model contains it) and the best quasi-random points.

    omega_m_lcdm is flat LCDM's best fit to the same supernovae, so a model that contains flat
    LCDM can never end with a worse chi^2 than flat LCDM.
    """

    def chi2(p: NDArray) -> float:
        mu = distance_moduli(model, tuple(p), like.z, like.z_hel)
        return np.inf if mu is None else like.chi2(mu)

    lo = np.array([b[0] for b in model.bounds])
    hi = np.array([b[1] for b in model.bounds])
    scan = lo + (hi - lo) * stats.qmc.Sobol(model.k, seed=20261229).random(n_scan)
    values = np.array([chi2(p) for p in scan])
    starts = [scan[i] for i in np.argsort(values)[:n_starts] if np.isfinite(values[i])]
    if model.lcdm_point is not None:
        starts.insert(0, np.array(model.lcdm_point(omega_m_lcdm)))
    options = {"xatol": 1e-6, "fatol": 1e-7, "maxfev": 4000, "adaptive": True}
    best = min((optimize.minimize(chi2, s, method="Nelder-Mead", bounds=model.bounds, options=options)
                for s in starts), key=lambda r: r.fun)
    polished = optimize.minimize(chi2, best.x, method="Nelder-Mead", bounds=model.bounds,
                                 options={**options, "xatol": 1e-7, "fatol": 1e-8})
    if polished.fun < best.fun:
        best = polished
    at_bound = tuple(n for n, v, (a, b) in zip(model.params, best.x, model.bounds)
                     if min(v - a, b - v) < 1e-3 * (b - a))
    return ModelFit(model.name, model.k, len(like), float(best.fun), dict(zip(model.params, map(float, best.x))),
                    at_bound)


def fit_all_models(hd: HubbleDiagram, frame: str, zmin: float) -> list[ModelFit]:
    """Timescape, flat LCDM and every other model, fitted to the supernovae above zmin."""
    like = Likelihood(hd.select(hd.redshift(frame) > zmin), frame)
    lcdm = fit_model(like, "LCDM")
    ts = fit_model(like, "timescape")
    fits = [ModelFit("Timescape", 1, len(like), ts.chi2_min, {"Om_dressed": ts.omega_m}, ())]
    for model in MODELS:
        fit = fit_other_model(like, model, lcdm.omega_m)
        if model.lcdm_point is not None and fit.chi2 > lcdm.chi2_min + 1e-3:
            raise RuntimeError(f"{model.name}: chi2 {fit.chi2:.3f} above flat LCDM's {lcdm.chi2_min:.3f}")
        fits.append(fit)
    return fits
