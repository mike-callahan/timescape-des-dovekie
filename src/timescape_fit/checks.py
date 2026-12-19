"""Sensitivity checks: how much of the comparison rests on the nearby supernovae."""

from __future__ import annotations

import dataclasses

import numpy as np
from numpy.typing import NDArray

from .cosmology import distance_modulus, lcdm_angular_diameter_distance
from .data import HubbleDiagram
from .fit import Likelihood, fit_model, minimize_on_grid

SHIFT_BINS = (0.0, 0.01, 0.033, 0.075, 0.1, np.inf)
"""zHD bins over which the effect of dropping peculiar-velocity corrections is averaged."""

FIDUCIAL_OMEGA_M = 0.3
"""Flat LCDM used to convert redshift changes into distance-modulus changes."""

FREE_OFFSET_MAG = 3.0
"""An offset allowance this wide leaves the nearby supernovae effectively free to move."""

LOW_Z_SPLIT = 0.1
"""Supernovae below this redshift form the nearby group in the offset checks."""


def delta_chi2(hd: HubbleDiagram, frame: str, zmin: float) -> float:
    """Best-fit chi^2 of timescape minus flat LCDM for supernovae above zmin."""
    like = Likelihood(hd.select(hd.redshift(frame) > zmin), frame)
    return fit_model(like, "timescape").chi2_min - fit_model(like, "LCDM").chi2_min


def with_average_frame_shift(hd: HubbleDiagram) -> HubbleDiagram:
    """Apply only the shared part of dropping the peculiar-velocity corrections.

    Switching a supernova from zHD to zCMB changes its model distance modulus by
    mu(zCMB) - mu(zHD). Averaging that change within redshift bins and moving the
    data by the average removes the shift the nearby supernovae share, while each
    one keeps its own correction relative to that average. Fit the result with the
    zHD frame.
    """

    def model_mu(z: NDArray) -> NDArray:
        return distance_modulus(lcdm_angular_diameter_distance(z, FIDUCIAL_OMEGA_M), z, hd.z_hel)

    shift = model_mu(hd.z_cmb) - model_mu(hd.z_hd)
    mean_shift = np.zeros_like(shift)
    for lo, hi in zip(SHIFT_BINS[:-1], SHIFT_BINS[1:]):
        in_bin = (hd.z_hd > lo) & (hd.z_hd <= hi)
        if in_bin.any():
            mean_shift[in_bin] = shift[in_bin].mean()
    return dataclasses.replace(hd, mu=hd.mu - mean_shift)


def with_lowz_offset(
    hd: HubbleDiagram, frame: str, sigma: float, z_split: float = LOW_Z_SPLIT
) -> HubbleDiagram:
    """Allow the supernovae below z_split a common magnitude offset of width sigma.

    Adding sigma^2 to every covariance element between two supernovae below
    z_split is the same as letting that whole group shift together by an amount
    drawn from a Gaussian of width sigma.
    """
    low = (hd.redshift(frame) < z_split).astype(float)
    return dataclasses.replace(hd, cov=hd.cov + sigma**2 * np.outer(low, low))


@dataclasses.dataclass(frozen=True)
class OffsetFit:
    """Result of giving the nearby supernovae their own free magnitude offset."""

    chi2_drop: float  # best chi^2 without the offset minus best chi^2 with it
    offset: float  # best-fit offset of the nearby group, data minus model, in mag


def fit_lowz_offset(hd: HubbleDiagram, frame: str, zmin: float, model: str) -> OffsetFit:
    """Refit one model with a free magnitude offset for the supernovae below LOW_Z_SPLIT.

    Both chi^2 are minimized over Omega_M and over the offsets (the one all
    supernovae share, plus the nearby group's when present) without a
    normalization term, so chi2_drop is the likelihood-ratio statistic for one
    extra parameter. A positive offset means the nearby supernovae sit fainter,
    relative to the distant ones, than the model predicts.
    """
    like = Likelihood(hd.select(hd.redshift(frame) > zmin), frame)
    low = (like.z < LOW_Z_SPLIT).astype(float)
    designs = (np.ones((low.size, 1)), np.column_stack([np.ones_like(low), low]))
    normals = [x.T @ like.inv_cov @ x for x in designs]

    def profile(omega_m: float, k: int) -> tuple[float, float]:
        residual = like.mu - like.model_mu(model, omega_m)
        w_residual = like.inv_cov @ residual
        projected = designs[k].T @ w_residual
        coef = np.linalg.solve(normals[k], projected)
        return float(residual @ w_residual - projected @ coef), float(coef[-1])

    _, without, _ = minimize_on_grid(lambda om: profile(om, 0)[0])
    best, with_offset, _ = minimize_on_grid(lambda om: profile(om, 1)[0])
    return OffsetFit(chi2_drop=without - with_offset, offset=profile(best, 1)[1])


def lowz_offset_sd(hd: HubbleDiagram, frame: str, zmin: float, statistical_only: bool = False) -> float:
    """How tightly the covariance pins a common offset of the supernovae below LOW_Z_SPLIT.

    This is the 1-sigma uncertainty of that offset in a generalized least-squares
    fit of two offsets (one shared by all supernovae, one for the nearby group)
    at fixed cosmology. With statistical_only the covariance is
    diag(mu_err_stat^2). Adding sigma^2 between every pair of nearby supernovae
    (with_lowz_offset) raises this variance by exactly sigma^2, so
    sqrt(total^2 - statistical^2) expresses the covariance's systematic part as
    the width of an equivalent common offset.
    """
    sub = hd.select(hd.redshift(frame) > zmin)
    cov = np.diag(sub.mu_err_stat**2) if statistical_only else sub.cov
    low = (sub.redshift(frame) < LOW_Z_SPLIT).astype(float)
    design = np.column_stack([np.ones_like(low), low])
    return float(np.sqrt(np.linalg.inv(design.T @ np.linalg.solve(cov, design))[1, 1]))
