"""Checks of the sensitivity-test transformations on a small synthetic sample."""

import numpy as np
import pytest

from timescape_fit.checks import with_average_frame_shift, with_lowz_offset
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
