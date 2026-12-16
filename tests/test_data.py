"""Checks of the covariance-file reader against both storage layouts."""

import numpy as np
import pytest

from timescape_fit.data import _read_upper_triangle_npz


@pytest.mark.parametrize("size_field", [np.array([3]), np.array(3)], ids=["dovekie", "unite"])
def test_upper_triangle_reader_accepts_both_size_layouts(tmp_path, size_field):
    matrix = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])
    path = tmp_path / "inv_cov.npz"
    np.savez(path, size_field, matrix[np.triu_indices(3)])
    np.testing.assert_array_equal(_read_upper_triangle_npz(path), matrix)
