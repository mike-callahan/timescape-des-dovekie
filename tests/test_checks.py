"""Checks of the sensitivity-test transformations on a small synthetic sample."""

import dataclasses

import numpy as np
import pytest

from timescape_fit.checks import (
    fit_lowz_offset,
    lowz_offset_sd,
    with_average_frame_shift,
    with_lowz_offset,
)
from timescape_fit.cosmology import distance_modulus, lcdm_angular_diameter_distance
from timescape_fit.data import HubbleDiagram


def _sample(z_cmb_offset: float = 0.0) -> HubbleDiagram:
    z = np.array([0.02, 0.03, 0.05, 0.2, 0.5])
    return HubbleDiagram(
        name="synthetic",
        z_hd=z,
        z_cmb=z + np.where(z < 0.1, z_cmb_offset, 0.0),
        z_hel=z,
        mu=np.linspace(35.0, 42.0, z.size),
        cov=np.diag(np.full(z.size, 0.01)),
        mu_err_stat=np.full(z.size, 0.1),
    )


def test_lowz_offset_adds_a_common_term_to_the_nearby_block_only():
    hd = _sample()
    out = with_lowz_offset(hd, "hd", 0.02)
    added = out.cov - hd.cov
    assert np.allclose(added[:3, :3], 0.02**2)
    assert np.allclose(added[3:, :], 0.0) and np.allclose(added[:, 3:], 0.0)


def test_average_shift_is_zero_when_both_redshift_frames_agree():
    hd = _sample()
    np.testing.assert_array_equal(with_average_frame_shift(hd).mu, hd.mu)


def test_average_shift_is_shared_within_a_bin():
    hd = _sample(z_cmb_offset=-3e-4)
    moved = with_average_frame_shift(hd).mu - hd.mu
    # z = 0.02 and 0.03 share the (0.01, 0.033] bin; z = 0.05 is in (0.033, 0.075].
    assert moved[0] == pytest.approx(moved[1])
    assert moved[0] > 0 and moved[2] > 0
    assert np.allclose(moved[3:], 0.0)


def _on_lcdm(nearby_shift: float) -> HubbleDiagram:
    """Supernovae on flat LCDM (Omega_m = 0.3) up to a shared offset, those below z = 0.1 moved by nearby_shift."""
    z = np.array([0.015, 0.02, 0.03, 0.05, 0.08, 0.2, 0.4, 0.6, 0.8, 1.0])
    mu = distance_modulus(lcdm_angular_diameter_distance(z, 0.3), z, z) - 0.2
    return HubbleDiagram(
        name="on LCDM",
        z_hd=z,
        z_cmb=z,
        z_hel=z,
        mu=mu + np.where(z < 0.1, nearby_shift, 0.0),
        cov=np.diag(np.full(z.size, 0.01)),
        mu_err_stat=np.full(z.size, 0.1),
    )


def test_free_nearby_offset_recovers_an_injected_shift():
    fit = fit_lowz_offset(_on_lcdm(0.05), "hd", 0.0, "LCDM")
    assert fit.offset == pytest.approx(0.05, abs=1e-3)
    assert fit.chi2_drop > 0.01


def test_free_nearby_offset_finds_nothing_without_a_shift():
    fit = fit_lowz_offset(_on_lcdm(0.0), "hd", 0.0, "LCDM")
    assert fit.offset == pytest.approx(0.0, abs=1e-3)
    assert fit.chi2_drop == pytest.approx(0.0, abs=1e-6)


def test_widening_the_nearby_offset_adds_its_variance_exactly():
    hd = _sample()
    correlated = dataclasses.replace(hd, cov=hd.cov + 0.002)
    base = lowz_offset_sd(correlated, "hd", 0.0)
    widened = lowz_offset_sd(with_lowz_offset(correlated, "hd", 0.02), "hd", 0.0)
    assert widened**2 - base**2 == pytest.approx(0.02**2, rel=1e-9)


def test_statistical_allowance_uses_the_statistical_errors():
    hd = _sample()  # its covariance is exactly diag(mu_err_stat^2)
    assert lowz_offset_sd(hd, "hd", 0.0, statistical_only=True) == pytest.approx(lowz_offset_sd(hd, "hd", 0.0))
    noisier = dataclasses.replace(hd, mu_err_stat=2.0 * hd.mu_err_stat)
    assert lowz_offset_sd(noisier, "hd", 0.0, statistical_only=True) == pytest.approx(
        2.0 * lowz_offset_sd(hd, "hd", 0.0)
    )


def test_allowance_with_diagonal_errors_is_the_two_group_mean_difference():
    # Three nearby and two distant supernovae, each with variance 0.01: the offset is
    # the difference of the two groups' weighted means.
    expected = np.sqrt(1 / 300 + 1 / 200)
    assert lowz_offset_sd(_sample(), "hd", 0.0) == pytest.approx(expected, rel=1e-12)
