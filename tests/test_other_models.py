"""Checks of the other models of Camilleri et al. 2024 against independent calculations."""

import numpy as np
import pytest
from scipy import integrate

from timescape_fit.cosmology import C_KM_S, H0_FIDUCIAL, distance_modulus, lcdm_angular_diameter_distance
from timescape_fit.data import HubbleDiagram
from timescape_fit.fit import Likelihood, fit_model
from timescape_fit.other_models import MODELS, PAPER_HALF_DELTA_AIC, distance_moduli, fit_other_model

Z = np.geomspace(0.005, 2.3, 200)
BY_NAME = {m.name: m for m in MODELS}


def _lcdm_mu(omega_m: float, z: np.ndarray = Z) -> np.ndarray:
    return distance_modulus(lcdm_angular_diameter_distance(z, omega_m), z, z)


@pytest.mark.parametrize("model", [m for m in MODELS if m.lcdm_point is not None], ids=lambda m: m.name)
def test_nested_models_reduce_to_flat_lcdm(model):
    mu = distance_moduli(model, model.lcdm_point(0.3), Z, Z)
    assert np.max(np.abs(mu - _lcdm_mu(0.3))) < 1e-6


@pytest.mark.parametrize(
    "name, params",
    [("SCG", (0.4, 0.8)), ("SCG", (-0.2, 0.7)), ("DGP", (0.1, 0.12)), ("DGP", (-0.1, 0.15)),
     ("GAL", (0.3, 0.2)), ("GAL", (0.25, -0.1)), ("GCG", (0.2, 0.7, 0.5)), ("NGCG", (0.7, 0.4, -0.9)),
     ("IDE3", (0.3, -0.9, 0.2)), ("MPC", (0.3, 3.0, 0.4))],
)
def test_expansion_rate_is_one_today(name, params):
    assert BY_NAME[name].e2(np.array([0.0]), params)[0] == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("omega_lambda", [0.6, 0.8])
def test_curved_lcdm_matches_quadrature(omega_lambda):
    om = 0.3
    ok = 1 - om - omega_lambda
    z = np.array([0.1, 0.5, 1.0, 2.0])
    chi = np.array([integrate.quad(lambda x: 1 / np.sqrt(om * (1 + x) ** 3 + ok * (1 + x) ** 2 + omega_lambda), 0, zi)[0]
                    for zi in z])
    s = np.sinh(np.sqrt(ok) * chi) / np.sqrt(ok) if ok > 0 else np.sin(np.sqrt(-ok) * chi) / np.sqrt(-ok)
    expected = distance_modulus((C_KM_S / H0_FIDUCIAL) * s / (1 + z), z, z)
    assert distance_moduli(BY_NAME["LCDM"], (om, omega_lambda), z, z) == pytest.approx(expected, abs=1e-6)


def test_thawing_dark_energy_matches_quadrature():
    om, w0, alpha = 0.3, -0.8, 1.45

    def e(x: float) -> float:
        growth = integrate.quad(lambda y: (1 + w0) * np.exp(-alpha * y) / (1 + y), 0, x)[0]
        return np.sqrt(om * (1 + x) ** 3 + (1 - om) * np.exp(3 * growth))

    z = np.array([0.1, 0.5, 1.0, 2.0])
    chi = np.array([integrate.quad(lambda x: 1 / e(x), 0, zi)[0] for zi in z])
    expected = distance_modulus((C_KM_S / H0_FIDUCIAL) * chi / (1 + z), z, z)
    assert distance_moduli(BY_NAME["Thaw"], (om, w0, alpha), z, z) == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("name", ["Cosmography-3rd", "Cosmography-4th"])
def test_cosmography_follows_flat_lcdm_at_low_redshift(name):
    om = 0.3
    q0, j0, s0 = 1.5 * om - 1, 1.0, 1 - 4.5 * om  # flat LCDM's deceleration, jerk and snap
    params = (q0, j0, s0)[: BY_NAME[name].k]
    z = np.array([0.01, 0.05, 0.1])
    gap = np.abs(distance_moduli(BY_NAME[name], params, z, z) - _lcdm_mu(om, z))
    assert gap[0] < 1e-5 and gap[-1] < 2e-3  # truncation error grows as a power of z


def _synthetic_wcdm(omega_m: float, w: float, n: int = 300, seed: int = 2) -> HubbleDiagram:
    rng = np.random.default_rng(seed)
    z = np.sort(rng.uniform(0.02, 1.2, n))
    sigma = 0.02
    mu = distance_moduli(BY_NAME["Flat-wCDM"], (omega_m, w), z, z) + rng.normal(0.0, sigma, n)
    return HubbleDiagram(name="synthetic", z_hd=z, z_cmb=z, z_hel=z, mu=mu,
                         cov=np.diag(np.full(n, sigma**2)), mu_err_stat=np.full(n, sigma))


def test_wcdm_fit_recovers_w_and_beats_flat_lcdm():
    like = Likelihood(_synthetic_wcdm(0.3, -0.7), "hd")
    lcdm = fit_model(like, "LCDM")
    fit = fit_other_model(like, BY_NAME["Flat-wCDM"], lcdm.omega_m)
    assert fit.params["w"] == pytest.approx(-0.7, abs=0.15)
    assert fit.chi2 < lcdm.chi2_min - 4


def test_paper_values_cover_every_model_in_its_table_6():
    # Flat-wCDM, the DES-SN5YR baseline, is quoted from the key paper and is not in Table 6.
    assert set(PAPER_HALF_DELTA_AIC) == {m.name for m in MODELS} - {"Flat-LCDM", "Flat-wCDM"}
