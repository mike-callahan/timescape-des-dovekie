"""Calibrate Delta chi^2 with simulated datasets (a parametric bootstrap).

Delta chi^2 (timescape minus flat LCDM) is not a significance: the models are
not nested, and its expected size depends on how well the data can tell them
apart. Here the expectation comes from simulation. Datasets are drawn from the
published covariance around an assumed true model, both models are refitted on
every (redshift frame, z_min) row, and the observed Delta chi^2 is compared with
the simulated ones. Each assumed true model sits at its best fit to all
supernovae, and the same noise draws are reused for every assumed true model.

The calibration takes the published covariance as complete and Gaussian.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from .cosmology import distance_modulus
from .data import HubbleDiagram
from .fit import MODELS, OMEGA_M_GRID, Likelihood, fit_model

FRAMES = ("hd", "cmb")

TRUTHS = (("LCDM", "hd"), ("timescape", "hd"), ("timescape", "cmb"))
"""Assumed true models, as (model, redshift frame of its predictions). Timescape
predicted at zCMB stands for timescape with the peculiar-velocity corrections
dropped, as in DES's 2024 test."""


def _refined_minimum(values: NDArray) -> NDArray:
    """Minimum of each column of a grid of values, refined by a parabola through
    the lowest point and its two neighbours (the lowest point itself at an edge)."""
    k = np.argmin(values, axis=0)
    cols = np.arange(values.shape[1])
    kk = np.clip(k, 1, values.shape[0] - 2)
    left, mid, right = values[kk - 1, cols], values[kk, cols], values[kk + 1, cols]
    curvature = left - 2.0 * mid + right
    interior = (k > 0) & (k < values.shape[0] - 1) & (curvature > 0)
    vertex = mid - (right - left) ** 2 / (8.0 * np.where(interior, curvature, 1.0))
    return np.where(interior, vertex, values[k, cols])


class _RowFitter:
    """Best-fit chi^2 of both models, for many datasets at once, on one row.

    chi^2 is evaluated on OMEGA_M_GRID. The data term d'Wd and the normalization
    are the same for both models and are left out, so only the difference
    between models is meaningful.
    """

    def __init__(self, hd: HubbleDiagram, frame: str, zmin: float, grid_mu: dict[str, NDArray]) -> None:
        self.index = np.flatnonzero(hd.redshift(frame) > zmin)
        inv_cov = np.linalg.inv(hd.cov[np.ix_(self.index, self.index)])
        self._w_ones = inv_cov.sum(axis=0)
        self._ones_w_ones = float(self._w_ones.sum())
        self._models = {}
        for model, mu in grid_mu.items():
            mu = mu[self.index]
            w_mu = inv_cov @ mu
            self._models[model] = (w_mu, np.einsum("ig,ig->g", mu, w_mu), self._w_ones @ mu)

    def delta_chi2(self, data: NDArray) -> NDArray:
        """Delta chi^2 for each column of data (full-sample distance moduli)."""
        d = data[self.index]
        w_d = self._w_ones @ d
        best = {}
        for model, (w_mu, mu_w_mu, ones_w_mu) in self._models.items():
            chi2 = (
                -2.0 * (w_mu.T @ d)
                + mu_w_mu[:, None]
                - (w_d[None, :] - ones_w_mu[:, None]) ** 2 / self._ones_w_ones
            )
            best[model] = _refined_minimum(chi2)
        return best["timescape"] - best["LCDM"]


@dataclass(frozen=True)
class Calibration:
    """Observed and simulated Delta chi^2 for every (frame, z_min) row of one sample."""

    rows: list[tuple[str, float]]
    sizes: list[int]  # supernovae in each row
    observed: NDArray  # one Delta chi^2 per row
    simulated: dict[tuple[str, str], NDArray]  # per assumed true model: rows x datasets
    truth_omega_m: dict[tuple[str, str], float]

    @staticmethod
    def _toward_other_model(truth: tuple[str, str], values: NDArray) -> NDArray:
        """Values oriented so that lower means further from the assumed true model."""
        return values if truth[0] == "LCDM" else -values

    def p_values(self, truth: tuple[str, str]) -> NDArray:
        """Per row, the fraction of simulations at least as far from the assumed
        true model as the observation: Delta chi^2 at or below it when flat LCDM
        is true, at or above it when timescape is true."""
        sims = self._toward_other_model(truth, self.simulated[truth])
        obs = self._toward_other_model(truth, self.observed)
        return np.mean(sims <= obs[:, None], axis=1)

    def look_elsewhere(self, truth: tuple[str, str]) -> tuple[int, float]:
        """The row with the smallest p-value, and how often a simulated dataset
        has some row with a p-value at least that small (the global p-value)."""
        sims = self._toward_other_model(truth, self.simulated[truth])
        local = self.p_values(truth)
        sims_local = np.vstack([stats.rankdata(row, method="max") / row.size for row in sims])
        return int(np.argmin(local)), float(np.mean(sims_local.min(axis=0) <= local.min()))


def calibrate(hd: HubbleDiagram, zmins: list[float], n_datasets: int, seed: int) -> Calibration:
    """Simulate n_datasets per assumed true model and refit every (frame, z_min) row."""
    grid_mu = {
        (model, frame): np.column_stack(
            [distance_modulus(MODELS[model](hd.redshift(frame), om), hd.redshift(frame), hd.z_hel) for om in OMEGA_M_GRID]
        )
        for model in MODELS
        for frame in FRAMES
    }
    truth_omega_m = {(model, frame): fit_model(Likelihood(hd, frame), model).omega_m for model, frame in TRUTHS}
    noise = np.linalg.cholesky(hd.cov) @ np.random.default_rng(seed).standard_normal((len(hd), n_datasets))
    datasets = {
        (model, frame): (
            distance_modulus(MODELS[model](hd.redshift(frame), om), hd.redshift(frame), hd.z_hel)[:, None] + noise
        )
        for (model, frame), om in truth_omega_m.items()
    }

    rows = [(frame, zmin) for frame in FRAMES for zmin in zmins]
    observed = np.empty(len(rows))
    simulated = {truth: np.empty((len(rows), n_datasets)) for truth in TRUTHS}
    sizes = []
    for i, (frame, zmin) in enumerate(rows):
        fitter = _RowFitter(hd, frame, zmin, {model: grid_mu[(model, frame)] for model in MODELS})
        sizes.append(fitter.index.size)
        observed[i] = fitter.delta_chi2(hd.mu[:, None])[0]
        for truth, data in datasets.items():
            simulated[truth][i] = fitter.delta_chi2(data)
    return Calibration(rows, sizes, observed, simulated, truth_omega_m)
