"""Fit flat LCDM and timescape to a supernova Hubble diagram and compare them.

Both models have one free parameter, the (dressed) matter density Omega_M, with
the same uniform prior over the same range; the Bayes factor depends on that
choice. The magnitude offset, which absorbs H0 and the supernova absolute
magnitude, is marginalized analytically.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import optimize

from .cosmology import (
    Timescape,
    distance_modulus,
    lcdm_angular_diameter_distance,
    timescape_f_v0,
)
from .data import HubbleDiagram

OMEGA_M_GRID = np.linspace(0.001, 0.999, 999)
"""Evaluation grid, which is also the uniform prior range for Omega_M."""


def _lcdm(z: NDArray, omega_m: float) -> NDArray:
    return lcdm_angular_diameter_distance(z, omega_m)


def _timescape(z: NDArray, omega_m: float) -> NDArray:
    return Timescape(timescape_f_v0(omega_m)).angular_diameter_distance(z)


MODELS: dict[str, Callable[[NDArray, float], NDArray]] = {
    "LCDM": _lcdm,
    "timescape": _timescape,
}


class Likelihood:
    """chi^2 marginalized analytically over a constant magnitude offset.

    Same form as the DES likelihood (Goliath et al. 2001, Eqs. A9-A12):
    chi^2 = r'Wr - (1'Wr)^2 / (1'W1) + ln(1'W1 / 2pi), with W the inverse
    covariance and r the residual. The last term is the same for every model
    fitted to the same supernovae, so it cancels in comparisons.
    """

    def __init__(self, hd: HubbleDiagram, frame: str) -> None:
        self.z = hd.redshift(frame)
        self.z_hel = hd.z_hel
        self.mu = hd.mu
        self.inv_cov = np.linalg.inv(hd.cov)
        self._w_ones = self.inv_cov.sum(axis=0)
        self._ones_w_ones = float(self._w_ones.sum())

    def __len__(self) -> int:
        return len(self.mu)

    def chi2(self, mu_model: NDArray) -> float:
        residual = self.mu - mu_model
        quad = residual @ self.inv_cov @ residual
        cross = self._w_ones @ residual
        norm = np.log(self._ones_w_ones / (2.0 * np.pi))
        return float(quad - cross**2 / self._ones_w_ones + norm)

    def model_mu(self, model: str, omega_m: float) -> NDArray:
        """Distance moduli a model predicts for these supernovae."""
        return distance_modulus(MODELS[model](self.z, omega_m), self.z, self.z_hel)

    def model_chi2(self, model: str, omega_m: float) -> float:
        return self.chi2(self.model_mu(model, omega_m))


@dataclass(frozen=True)
class FitResult:
    """Best fit, Delta chi^2 = 1 interval, posterior moments and evidence."""

    model: str
    omega_m: float
    omega_m_lo: float
    omega_m_hi: float
    omega_m_mean: float
    omega_m_std: float
    chi2_min: float
    ln_evidence: float  # up to a constant shared by all models on the same data


def _crossing(func: Callable[[float], float], level: float, a: float, b: float) -> float:
    """Where func crosses level between a and b; NaN if it never does in that range.

    NaN (printed as "nan") marks an interval that runs into the prior edge, so it
    cannot be mistaken for a measured bound.
    """
    if (func(a) - level) * (func(b) - level) > 0:
        return float("nan")
    return float(optimize.brentq(lambda x: func(x) - level, a, b, xtol=1e-7))


def minimize_on_grid(func: Callable[[float], float]) -> tuple[float, float, NDArray]:
    """Evaluate func on OMEGA_M_GRID and refine its minimum.

    Returns the minimizing Omega_M, the minimum, and func's values on the grid.
    """
    grid = OMEGA_M_GRID
    values = np.array([func(om) for om in grid])
    i = int(np.argmin(values))
    bracket = (grid[max(i - 1, 0)], grid[min(i + 1, grid.size - 1)])
    refined = optimize.minimize_scalar(func, bounds=bracket, method="bounded", options={"xatol": 1e-7})
    if refined.fun < values[i]:
        return float(refined.x), float(refined.fun), values
    return float(grid[i]), float(values[i]), values


def fit_model(like: Likelihood, model: str) -> FitResult:
    """Grid-evaluate chi^2(Omega_M), refine the minimum and integrate the evidence."""

    def chi2_at(omega_m: float) -> float:
        return like.model_chi2(model, omega_m)

    best, chi2_min, chi2 = minimize_on_grid(chi2_at)
    grid = OMEGA_M_GRID

    weight = np.exp(-0.5 * (chi2 - chi2_min))
    norm = np.trapezoid(weight, grid)
    mean = np.trapezoid(grid * weight, grid) / norm
    std = np.sqrt(np.trapezoid((grid - mean) ** 2 * weight, grid) / norm)
    prior_width = grid[-1] - grid[0]

    return FitResult(
        model=model,
        omega_m=float(best),
        omega_m_lo=_crossing(chi2_at, chi2_min + 1.0, grid[0], best),
        omega_m_hi=_crossing(chi2_at, chi2_min + 1.0, best, grid[-1]),
        omega_m_mean=float(mean),
        omega_m_std=float(std),
        chi2_min=float(chi2_min),
        ln_evidence=float(-0.5 * chi2_min + np.log(norm / prior_width)),
    )
