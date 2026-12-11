"""Checks of the distance-redshift relations against independent calculations."""

import numpy as np
import pytest
from scipy import integrate, optimize

from timescape_fit.cosmology import (
    C_KM_S,
    Timescape,
    lcdm_angular_diameter_distance,
    timescape_f_v0,
    timescape_omega_m,
)

VOID_FRACTIONS = [0.3, 0.665, 0.737, 0.791, 0.95]


@pytest.mark.parametrize("f_v0", VOID_FRACTIONS)
def test_redshift_is_zero_at_present_bare_time(f_v0):
    ts = Timescape(f_v0)
    assert ts.one_plus_z(ts.t0) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("f_v0", VOID_FRACTIONS)
def test_low_redshift_hubble_law_uses_dressed_h0(f_v0):
    ts = Timescape(f_v0, h0=70.0)
    z = 1e-3
    assert ts.angular_diameter_distance(z) * 70.0 / (C_KM_S * z) == pytest.approx(1.0, rel=4e-3)


@pytest.mark.parametrize("f_v0", VOID_FRACTIONS)
def test_closed_form_integral_matches_quadrature(f_v0):
    ts = Timescape(f_v0)
    t = 0.4 * ts.t0

    def integrand(x: float) -> float:
        f_v = 2.0 * x / (2.0 * x + 3.0 * ts.b)  # tracker void fraction
        return 2.0 / ((2.0 + f_v) * x ** (2.0 / 3.0))

    numeric, _ = integrate.quad(integrand, t, ts.t0, epsabs=0.0, epsrel=1e-12)
    closed = ts._f_integral(ts.t0) - ts._f_integral(t)
    assert closed == pytest.approx(numeric, rel=1e-9)


@pytest.mark.parametrize("z", [0.01, 0.3, 1.2])
def test_interpolated_inversion_matches_root_finding(z):
    ts = Timescape(0.737)
    t_root = optimize.brentq(
        lambda t: ts.one_plus_z(t) - 1.0 - z, 1e-3 * ts.t0, ts.t0, xtol=1e-15 * ts.t0
    )
    assert ts.bare_time(z) == pytest.approx(t_root, rel=1e-6)


def test_lcdm_matches_einstein_de_sitter_when_matter_only():
    z = np.array([0.1, 0.5, 1.0])
    exact = 2.0 * C_KM_S / 70.0 * (1.0 - 1.0 / np.sqrt(1.0 + z)) / (1.0 + z)
    assert lcdm_angular_diameter_distance(z, 1.0) == pytest.approx(exact, rel=1e-7)


def test_matter_density_mapping_matches_des_table():
    # Camilleri et al. 2024 (arXiv:2406.05048) pair f_v0 = 0.791 with Omega_M = 0.292
    # and f_v0 = 0.665 with Omega_M = 0.446.
    assert timescape_omega_m(0.791) == pytest.approx(0.292, abs=5e-4)
    assert timescape_omega_m(0.665) == pytest.approx(0.446, abs=5e-4)
    assert timescape_f_v0(timescape_omega_m(0.737)) == pytest.approx(0.737)
