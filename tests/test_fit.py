"""Checks of the offset-marginalized likelihood on synthetic data."""

import numpy as np
import pytest

from timescape_fit.cosmology import distance_modulus, lcdm_angular_diameter_distance
from timescape_fit.data import HubbleDiagram
from timescape_fit.fit import Likelihood, fit_model


def _synthetic(omega_m: float, offset: float, n: int = 300, seed: int = 1) -> HubbleDiagram:
    rng = np.random.default_rng(seed)
    z = np.sort(rng.uniform(0.02, 1.1, n))
    sigma = 0.02
    mu = distance_modulus(lcdm_angular_diameter_distance(z, omega_m), z, z) + offset
    return HubbleDiagram(
        name="synthetic",
        z_hd=z,
        z_cmb=z,
        z_hel=z,
        mu=mu + rng.normal(0.0, sigma, n),
        cov=np.diag(np.full(n, sigma**2)),
        mu_err_stat=np.full(n, sigma),
    )


def test_chi2_ignores_a_constant_magnitude_offset():
    like = Likelihood(_synthetic(0.3, 0.0), "hd")
    model = distance_modulus(lcdm_angular_diameter_distance(like.z, 0.3), like.z, like.z_hel)
    assert like.chi2(model + 0.37) == pytest.approx(like.chi2(model), abs=1e-8)


def test_lcdm_fit_recovers_the_input_matter_density():
    result = fit_model(Likelihood(_synthetic(0.3, -0.2), "hd"), "LCDM")
    assert result.omega_m_lo < 0.3 < result.omega_m_hi
    assert result.omega_m_hi - result.omega_m_lo < 0.1
