"""Checks of the simulation calibration on synthetic data."""

import numpy as np
import pytest

from timescape_fit.calibration import Calibration, calibrate
from timescape_fit.checks import delta_chi2
from timescape_fit.cosmology import distance_modulus, lcdm_angular_diameter_distance
from timescape_fit.data import HubbleDiagram

LCDM_TRUE = ("LCDM", "hd")


def _synthetic(n: int = 80, seed: int = 3) -> HubbleDiagram:
    rng = np.random.default_rng(seed)
    z = np.sort(rng.uniform(0.012, 1.0, n))
    sigma = 0.1
    mu = distance_modulus(lcdm_angular_diameter_distance(z, 0.3), z, z) + rng.normal(0.0, sigma, n)
    return HubbleDiagram(
        name="synthetic",
        z_hd=z,
        z_cmb=z + np.where(z < 0.1, rng.normal(0.0, 5e-4, n), 0.0),
        z_hel=z,
        mu=mu,
        cov=np.diag(np.full(n, sigma**2)),
        mu_err_stat=np.full(n, sigma),
    )


def _single_truth(simulated: np.ndarray, observed: np.ndarray, truth=LCDM_TRUE) -> Calibration:
    rows = [("hd", float(i)) for i in range(len(observed))]
    return Calibration(rows, [1] * len(rows), observed, {truth: simulated}, {truth: 0.3})


def test_grid_fits_match_the_exact_fits():
    hd = _synthetic()
    cal = calibrate(hd, [0.0, 0.1], n_datasets=20, seed=1)
    for (frame, zmin), observed in zip(cal.rows, cal.observed):
        assert observed == pytest.approx(delta_chi2(hd, frame, zmin), abs=2e-3)


def test_p_values_count_toward_the_other_model():
    sims = np.arange(100.0)[None, :]
    assert _single_truth(sims, np.array([9.0])).p_values(LCDM_TRUE)[0] == pytest.approx(0.10)
    ts_true = ("timescape", "hd")
    assert _single_truth(sims, np.array([89.0]), ts_true).p_values(ts_true)[0] == pytest.approx(0.11)


def test_look_elsewhere_adds_nothing_for_identical_rows():
    sims = np.random.default_rng(0).normal(size=1000)
    cal = _single_truth(np.vstack([sims, sims, sims]), np.full(3, -2.0))
    _, global_p = cal.look_elsewhere(LCDM_TRUE)
    assert global_p == pytest.approx(cal.p_values(LCDM_TRUE)[0])


def test_look_elsewhere_grows_with_independent_rows():
    sims = np.random.default_rng(0).normal(size=(5, 40000))
    observed = np.quantile(sims, 0.01, axis=1)  # each row on its own: p = 0.01
    _, global_p = _single_truth(sims, observed).look_elsewhere(LCDM_TRUE)
    assert global_p == pytest.approx(1 - 0.99**5, abs=0.003)
