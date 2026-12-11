"""Distance-redshift relations for flat LCDM and the timescape tracker solution.

Timescape equations follow Camilleri et al. 2024 (DES, arXiv:2406.05048,
Eqs. 44-49), which restate Wiltshire 2009 (arXiv:0909.0749, Eqs. 37-40):

    1 + z  = 2^(4/3) t^(1/3) (t + b) / (f_v0^(1/3) Hbar0 t (2t + 3b)^(4/3))
    b      = 2 (1 - f_v0)(2 + f_v0) / (9 f_v0 Hbar0)
    H0     = (4 f_v0^2 + f_v0 + 4) Hbar0 / (2 (2 + f_v0))
    D_A    = c t^(2/3) (F(t0) - F(t))
    Omega_M (dressed) = (1 - f_v0)(2 + f_v0) / 2

t is the volume-average ("bare") time and H0 the Hubble constant measured by
wall observers ("dressed"). The present bare time t0 = (2 + f_v0) / (3 Hbar0)
follows from the tracker void fraction f_v(t) = 2t / (2t + 3b) at f_v = f_v0.
Radiation is neglected in both models (negligible at supernova redshifts).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import integrate

C_KM_S = 299_792.458
"""Speed of light in km/s."""

H0_FIDUCIAL = 70.0
"""Dressed Hubble constant in km/s/Mpc. It only sets the zero point of the
distance modulus, which the fit marginalizes over, so its value is irrelevant."""


def distance_modulus(d_a: NDArray, z: NDArray, z_hel: NDArray) -> NDArray:
    """Distance modulus from angular-diameter distance in Mpc.

    Uses d_L = (1 + z)(1 + z_hel) D_A(z), the DES and Pantheon convention in which
    one factor of (1 + z) is the heliocentric redshift.
    """
    return 5.0 * np.log10((1.0 + z) * (1.0 + z_hel) * d_a) + 25.0


def lcdm_angular_diameter_distance(
    z: ArrayLike, omega_m: float, h0: float = H0_FIDUCIAL, n_grid: int = 4001
) -> NDArray:
    """Angular-diameter distance in Mpc for flat LCDM (matter plus Lambda)."""
    z = np.asarray(z, dtype=float)
    z_grid = np.linspace(0.0, z.max(), n_grid)
    inv_e = 1.0 / np.sqrt(omega_m * (1.0 + z_grid) ** 3 + 1.0 - omega_m)
    d_c = (C_KM_S / h0) * integrate.cumulative_trapezoid(inv_e, z_grid, initial=0.0)
    return np.interp(z, z_grid, d_c) / (1.0 + z)


def timescape_omega_m(f_v0: float) -> float:
    """Dressed matter density for a present void fraction (DES Eq. 48)."""
    return 0.5 * (1.0 - f_v0) * (2.0 + f_v0)


def timescape_f_v0(omega_m: float) -> float:
    """Present void fraction for a dressed matter density (inverse of Eq. 48)."""
    return 0.5 * (-1.0 + np.sqrt(9.0 - 8.0 * omega_m))


@dataclass(frozen=True)
class Timescape:
    """Timescape tracker solution with present void fraction ``f_v0``."""

    f_v0: float
    h0: float = H0_FIDUCIAL

    def __post_init__(self) -> None:
        if not 0.0 < self.f_v0 < 1.0:
            raise ValueError(f"f_v0 must lie in (0, 1), got {self.f_v0}")

    @property
    def hbar0(self) -> float:
        """Bare (volume-average) Hubble constant in km/s/Mpc."""
        f = self.f_v0
        return 2.0 * (2.0 + f) * self.h0 / (4.0 * f**2 + f + 4.0)

    @property
    def b(self) -> float:
        """Tracker-solution time constant, in units of 1 / (km/s/Mpc)."""
        f = self.f_v0
        return 2.0 * (1.0 - f) * (2.0 + f) / (9.0 * f * self.hbar0)

    @property
    def t0(self) -> float:
        """Present bare time, in units of 1 / (km/s/Mpc)."""
        return (2.0 + self.f_v0) / (3.0 * self.hbar0)

    def one_plus_z(self, t: ArrayLike) -> NDArray:
        """Dressed redshift seen by a wall observer from bare time t (Eq. 46)."""
        t = np.asarray(t, dtype=float)
        b = self.b
        num = 2.0 ** (4.0 / 3.0) * t ** (1.0 / 3.0) * (t + b)
        den = self.f_v0 ** (1.0 / 3.0) * self.hbar0 * t * (2.0 * t + 3.0 * b) ** (4.0 / 3.0)
        return num / den

    def _f_integral(self, t: ArrayLike) -> NDArray:
        """Antiderivative F(t) of 2 / ((2 + f_v(t)) t^(2/3)) (Eq. 45)."""
        u = np.asarray(t, dtype=float) ** (1.0 / 3.0)
        beta = self.b ** (1.0 / 3.0)
        log_term = np.log((u + beta) ** 2 / (u**2 - beta * u + beta**2))
        atan_term = np.arctan((2.0 * u - beta) / (np.sqrt(3.0) * beta))
        return 2.0 * u + beta / 6.0 * log_term + beta / np.sqrt(3.0) * atan_term

    def bare_time(self, z: ArrayLike, n_grid: int = 20001) -> NDArray:
        """Invert 1 + z(t) for redshifts up to about 100 by interpolation."""
        t_grid = self.t0 * np.logspace(-3.0, 0.0, n_grid)
        z_grid = self.one_plus_z(t_grid) - 1.0
        if not np.all(np.diff(z_grid) < 0):
            raise RuntimeError("z(t) is not monotonic on the inversion grid")
        return np.interp(z, z_grid[::-1], t_grid[::-1])

    def angular_diameter_distance(self, z: ArrayLike) -> NDArray:
        """Dressed angular-diameter distance in Mpc (Eq. 44 divided by (1+z)^2)."""
        t = self.bare_time(z)
        return C_KM_S * t ** (2.0 / 3.0) * (self._f_integral(self.t0) - self._f_integral(t))
