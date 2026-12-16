"""Sensitivity checks: how much of the comparison rests on the nearby supernovae."""

from __future__ import annotations

import dataclasses

import numpy as np
from numpy.typing import NDArray

from .cosmology import distance_modulus, lcdm_angular_diameter_distance
from .data import HubbleDiagram
from .fit import Likelihood, fit_model

SHIFT_BINS = (0.0, 0.01, 0.033, 0.075, 0.1, np.inf)
"""zHD bins over which the effect of dropping peculiar-velocity corrections is averaged."""

FIDUCIAL_OMEGA_M = 0.3
"""Flat LCDM used to convert redshift changes into distance-modulus changes."""

FREE_OFFSET_MAG = 3.0
"""An offset allowance this wide leaves the nearby supernovae effectively free to move."""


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


def with_lowz_offset(hd: HubbleDiagram, frame: str, sigma: float, z_split: float = 0.1) -> HubbleDiagram:
    """Allow the supernovae below z_split a common magnitude offset of width sigma.

    Adding sigma^2 to every covariance element between two supernovae below
    z_split is the same as letting that whole group shift together by an amount
    drawn from a Gaussian of width sigma.
    """
    low = (hd.redshift(frame) < z_split).astype(float)
    return dataclasses.replace(hd, cov=hd.cov + sigma**2 * np.outer(low, low))
