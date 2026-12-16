"""Checks of the covariance and chain readers against each release's file layout."""

import numpy as np
import pytest

from timescape_fit.data import _read_upper_triangle_npz, load_chain_omega_m

MATRIX = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])


def test_upper_triangle_reader_handles_dovekie_layout(tmp_path):
    path = tmp_path / "dovekie.npz"
    upper = MATRIX[np.triu_indices(3)].astype(np.float32)
    np.savez(path, nsn=np.array([3]), cov=upper, allow_pickle=np.array(False))
    np.testing.assert_allclose(_read_upper_triangle_npz(path), MATRIX, rtol=1e-6)


def test_upper_triangle_reader_handles_unite_layout(tmp_path):
    path = tmp_path / "unite.npz"
    np.savez(path, np.array(3), MATRIX[np.triu_indices(3)])
    np.testing.assert_array_equal(_read_upper_triangle_npz(path), MATRIX)


@pytest.mark.parametrize(
    ("extra_columns", "extra_values", "expected_mean"),
    [
        (["weight"], [[1.0], [3.0]], 0.35),  # PolyChord
        (["log_weight"], [[0.0], [np.log(3.0)]], 0.35),  # nautilus
        ([], [[], []], 0.3),  # emcee: equal weights
    ],
    ids=["polychord", "nautilus", "emcee"],
)
def test_chain_reader_handles_each_sampler(tmp_path, extra_columns, extra_values, expected_mean):
    columns = ["cosmological_parameters--omega_m", "prior", *extra_columns]
    rows = [[0.2, 0.0, *extra_values[0]], [0.4, 0.0, *extra_values[1]]]
    path = tmp_path / "chain.txt"
    path.write_text(
        "#" + "\t".join(columns) + "\n" + "".join(" ".join(map(str, r)) + "\n" for r in rows)
    )
    samples, weights = load_chain_omega_m(path)
    assert np.average(samples, weights=weights) == pytest.approx(expected_mean)
