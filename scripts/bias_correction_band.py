"""Compare timescape fits with the bias-correction band of Camilleri et al. 2024, Fig. 4e.

That paper (arXiv:2406.05048, Section 4.1) is confident in its bias corrections
for a model whose distance modulus, relative to flat LCDM with Omega_m = 0.315
at the same H0, stays between two of its reference cosmologies: flat wCDM with
(Omega_m, w) = (0.315, -1.05) above and (0.35, -0.8) below. This prints both
edges and the timescape curves for the void fractions fitted in this
repository's results (or for the void fractions given as arguments).

Usage: uv run python -I scripts/bias_correction_band.py [f_v0 ...]
"""

import sys

import numpy as np
from numpy.typing import NDArray
from scipy import integrate

from timescape_fit.cosmology import C_KM_S, H0_FIDUCIAL, Timescape

REDSHIFTS = np.array([0.02, 0.05, 0.1, 0.3, 0.5, 0.8, 1.0, 1.2])
"""Fig. 4e spans 0 < z < 1.2."""

TOLERANCE = 1e-4
"""mag; the lowest DES fits run along the band's lower edge at z <= 0.02, within 0.0001 mag of it."""

FITTED_F_V0 = (0.782, 0.811, 0.813, 0.853, 0.872, 0.898, 0.934)
"""Range of the void fractions in results/quick_fit.txt (DES) and results/unite_fit.txt (Unite)."""


def flat_wcdm_angular_diameter_distance(z: NDArray, omega_m: float, w: float) -> NDArray:
    """Angular-diameter distance in Mpc for flat wCDM at H0_FIDUCIAL."""
    grid = np.linspace(0.0, z.max(), 20001)
    inv_e = 1.0 / np.sqrt(omega_m * (1 + grid) ** 3 + (1 - omega_m) * (1 + grid) ** (3 * (1 + w)))
    comoving = (C_KM_S / H0_FIDUCIAL) * integrate.cumulative_trapezoid(inv_e, grid, initial=0.0)
    return np.interp(z, grid, comoving) / (1 + z)


def main(argv: list[str]) -> None:
    f_v0s = [float(a) for a in argv] or list(FITTED_F_V0)
    baseline = flat_wcdm_angular_diameter_distance(REDSHIFTS, 0.315, -1.0)

    def residual(d_a: NDArray) -> NDArray:
        return 5.0 * np.log10(d_a / baseline)

    upper = residual(flat_wcdm_angular_diameter_distance(REDSHIFTS, 0.315, -1.05))
    lower = residual(flat_wcdm_angular_diameter_distance(REDSHIFTS, 0.35, -0.8))
    print("Distance modulus minus flat LCDM (Omega_m = 0.315) at the same H0, in mag.")
    print(f"'*' marks a value outside the band between the two reference curves by more than {TOLERANCE} mag.\n")
    print(f"{'z':24} " + " ".join(f"{z:7.2f}" for z in REDSHIFTS))
    print(f"{'upper: w = -1.05':24} " + " ".join(f"{v:+7.3f}" for v in upper))
    print(f"{'lower: (0.35, -0.8)':24} " + " ".join(f"{v:+7.3f}" for v in lower))
    for f in f_v0s:
        values = residual(Timescape(f).angular_diameter_distance(REDSHIFTS))
        outside = (values < lower - TOLERANCE) | (values > upper + TOLERANCE)
        cells = [f"{v:+6.3f}{'*' if out else ' '}" for v, out in zip(values, outside)]
        print(f"{f'timescape f_v0 = {f:.3f}':24} " + " ".join(cells))


if __name__ == "__main__":
    main(sys.argv[1:])
