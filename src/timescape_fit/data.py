"""Loaders for public supernova Hubble diagrams and covariance matrices.

The DES releases come from https://github.com/des-science/DES-SN5YR:

* DES-Dovekie (Popovic et al. 2026, arXiv:2511.07517): ``DES-Dovekie_HD.csv`` and
  ``DES-Dovekie_Metadata.csv`` in SNANA format, plus ``STAT+SYS.npz``, which stores
  the *inverse* of the total covariance as its upper triangle.
* DES-SN5YR as released in 2024: ``DES-SN5YR_HD.csv`` plus ``STAT+SYS.txt.gz``,
  which holds systematics only; statistical errors are ``MUERR_FINAL``.

Unite, the combined Pantheon+ and DES-SN5YR sample (Camilleri et al. 2026,
arXiv:2609.05053), comes from https://github.com/RyanCamo/Unite: the SNANA-format
``Unite_COSMO_HD.txt`` (with both zHD and zCMB) and the inverse total covariance
``Unite_COSMO_covtot_inv_000.npz``, stored like DES-Dovekie's.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

DISTANCES_DIR = "4_DISTANCES_COVMAT"
UNITE_DIR = "3_DATA_AND_LIKELIHOOD/unite_data"


@dataclass(frozen=True)
class HubbleDiagram:
    """Supernova distance moduli with their full covariance."""

    name: str
    z_hd: NDArray  # CMB frame, corrected for peculiar velocities
    z_cmb: NDArray  # CMB frame, no peculiar-velocity correction
    z_hel: NDArray  # heliocentric
    mu: NDArray  # bias-corrected distance modulus (H0 = 70 convention)
    cov: NDArray  # total statistical + systematic covariance of mu
    mu_err_stat: NDArray  # statistical-only error of mu (see each loader)

    def __len__(self) -> int:
        return len(self.mu)

    def redshift(self, frame: str) -> NDArray:
        """Redshift used for the cosmological model: ``"hd"`` or ``"cmb"``."""
        return {"hd": self.z_hd, "cmb": self.z_cmb}[frame]

    def select(self, mask: NDArray) -> HubbleDiagram:
        """Subset of supernovae; the covariance is cut before any inversion."""
        idx = np.flatnonzero(mask)
        return HubbleDiagram(
            name=self.name,
            z_hd=self.z_hd[idx],
            z_cmb=self.z_cmb[idx],
            z_hel=self.z_hel[idx],
            mu=self.mu[idx],
            cov=self.cov[np.ix_(idx, idx)],
            mu_err_stat=self.mu_err_stat[idx],
        )


def _read_snana_table(path: Path) -> pd.DataFrame:
    """Read an SNANA ``VARNAMES:``/``SN:`` table (whitespace separated)."""
    table = pd.read_csv(path, sep=r"\s+", comment="#", dtype={"CID": str})
    if table.columns[0] != "VARNAMES:":
        raise ValueError(f"{path} is not an SNANA VARNAMES table")
    return table.drop(columns="VARNAMES:")


def _read_upper_triangle_npz(path: Path) -> NDArray:
    """Rebuild a symmetric matrix stored as (size, upper-triangle values).

    The members are found by content, not name or position: DES-Dovekie names
    them ``nsn`` and ``cov`` (size as a 1-element array, plus an unrelated flag),
    while Unite uses ``arr_0`` (size as a 0-d array) and ``arr_1``.
    """
    with np.load(path) as archive:
        arrays = [archive[name] for name in archive.files]
    size = next(int(np.ravel(a)[0]) for a in arrays if a.dtype.kind in "iu" and a.size == 1)
    values = max((a for a in arrays if a.dtype.kind == "f"), key=lambda a: a.size)
    if values.size != size * (size + 1) // 2:
        raise ValueError(f"{path}: {values.size} values do not fill a {size}x{size} triangle")
    matrix = np.zeros((size, size))
    matrix[np.triu_indices(size)] = values
    return matrix + np.triu(matrix, 1).T


def _read_square_text_matrix(path: Path) -> NDArray:
    """Read a matrix stored as its size N followed by N*N values, one per line."""
    values = pd.read_csv(path, header=None).iloc[:, 0].to_numpy(dtype=float)
    size = int(values[0])
    if values.size != size * size + 1:
        raise ValueError(f"{path}: expected {size * size} values, found {values.size - 1}")
    return values[1:].reshape(size, size)


def load_dovekie(root: Path) -> HubbleDiagram:
    """Load the DES-Dovekie release from a checkout of the DES-SN5YR repository.

    ``MUERR`` is the statistical error: its square equals the diagonal of the
    release's ``STATONLY.npz`` covariance, which has no off-diagonal terms.
    """
    folder = root / DISTANCES_DIR
    hd = _read_snana_table(folder / "DES-Dovekie_HD.csv")
    meta = _read_snana_table(folder / "DES-Dovekie_Metadata.csv")
    # The Hubble-diagram file is in covariance order; the metadata file is not,
    # so zCMB is joined by supernova and survey ID and checked against MU.
    merged = hd.merge(
        meta[["CID", "IDSURVEY", "zCMB", "MU"]],
        on=["CID", "IDSURVEY"],
        how="left",
        suffixes=("", "_meta"),
        validate="one_to_one",
    )
    if merged["zCMB"].isna().any():
        raise ValueError("some Hubble-diagram supernovae are missing from the metadata")
    if not np.allclose(merged["MU"], merged["MU_meta"], atol=1e-3):
        raise ValueError("MU differs between the Hubble-diagram and metadata files")
    cov = np.linalg.inv(_read_upper_triangle_npz(folder / "STAT+SYS.npz"))
    if cov.shape != (len(merged), len(merged)):
        raise ValueError(f"covariance {cov.shape} does not match {len(merged)} supernovae")
    return HubbleDiagram(
        name="DES-Dovekie",
        z_hd=merged["zHD"].to_numpy(dtype=float),
        z_cmb=merged["zCMB"].to_numpy(dtype=float),
        z_hel=merged["zHEL"].to_numpy(dtype=float),
        mu=merged["MU"].to_numpy(dtype=float),
        cov=cov,
        mu_err_stat=merged["MUERR"].to_numpy(dtype=float),
    )


def load_unite(root: Path) -> HubbleDiagram:
    """Load the nominal (unanchored) Unite Hubble diagram from a Unite checkout.

    Unite releases only the total covariance, so ``MUERR`` stands in for the
    statistical error. Below z = 0.1 its square is always smaller than the total
    covariance's diagonal; above z = 0.1 it can exceed it by about 1%, so
    statistical-only results for Unite are approximate.
    """
    folder = root / UNITE_DIR
    hd = _read_snana_table(folder / "Unite_COSMO_HD.txt")
    cov = np.linalg.inv(_read_upper_triangle_npz(folder / "Unite_COSMO_covtot_inv_000.npz"))
    if cov.shape != (len(hd), len(hd)):
        raise ValueError(f"covariance {cov.shape} does not match {len(hd)} supernovae")
    return HubbleDiagram(
        name="Unite (Pantheon+ and DES-SN5YR)",
        z_hd=hd["zHD"].to_numpy(dtype=float),
        z_cmb=hd["zCMB"].to_numpy(dtype=float),
        z_hel=hd["zHEL"].to_numpy(dtype=float),
        mu=hd["MU"].to_numpy(dtype=float),
        cov=cov,
        mu_err_stat=hd["MUERR"].to_numpy(dtype=float),
    )


def load_chain_omega_m(path: Path) -> tuple[NDArray, NDArray]:
    """Omega_m samples and weights from a DES or Unite cosmosis chain file.

    The first line names the tab-separated columns. PolyChord chains carry a
    ``weight`` column and nautilus chains ``log_weight``; emcee chains have
    neither, because every sample counts equally.
    """
    with path.open() as handle:
        columns = handle.readline().lstrip("#").strip().split("\t")
    table = np.loadtxt(path, comments="#", ndmin=2)
    samples = table[:, columns.index("cosmological_parameters--omega_m")]
    if "weight" in columns:
        weights = table[:, columns.index("weight")]
    elif "log_weight" in columns:
        log_w = table[:, columns.index("log_weight")]
        weights = np.exp(log_w - log_w.max())
    else:
        weights = np.ones_like(samples)
    return samples, weights


def load_sn5yr_2024(root: Path) -> HubbleDiagram:
    """Load the original 2024 DES-SN5YR release (commit e3493cb3 or earlier)."""
    folder = root / DISTANCES_DIR
    hd = pd.read_csv(folder / "DES-SN5YR_HD.csv", dtype={"CID": str})
    cov_sys = _read_square_text_matrix(folder / "STAT+SYS.txt.gz")
    if cov_sys.shape != (len(hd), len(hd)):
        raise ValueError(f"covariance {cov_sys.shape} does not match {len(hd)} supernovae")
    mu_err_stat = hd["MUERR_FINAL"].to_numpy(dtype=float)
    return HubbleDiagram(
        name="DES-SN5YR (2024)",
        z_hd=hd["zHD"].to_numpy(dtype=float),
        z_cmb=hd["zCMB"].to_numpy(dtype=float),
        z_hel=hd["zHEL"].to_numpy(dtype=float),
        mu=hd["MU"].to_numpy(dtype=float),
        cov=cov_sys + np.diag(mu_err_stat**2),
        mu_err_stat=mu_err_stat,
    )
