# Timescape versus flat ΛCDM on public DES supernova distances

A quick, indicative comparison of Wiltshire's timescape cosmology with flat ΛCDM. It fits
both models to the distances DES published, for the original 2024 release (DES-SN5YR) and
for the recalibrated DES-Dovekie release (Popovic et al. 2025, arXiv:2511.07517).

## Run it

```sh
scripts/fetch_data.sh              # downloads the DES files into data/ (about 30 MB)
uv sync
uv run pytest                      # checks the cosmology code against independent calculations
uv run python -I -m timescape_fit fit \
    --sn5yr-2024 data/des-sn5yr-e3493cb3 --dovekie data/des-dovekie-c9a4fcaf
uv run python -I -m timescape_fit chain <DES chain files>   # Omega_m from DES's own chains
```

`scripts/fetch_data.sh` downloads the files from https://github.com/des-science/DES-SN5YR,
pinned to commit `e3493cb3` (2024 release) and commit `c9a4fcaf` (DES-Dovekie). The DES
files are not redistributed here. The latest results table is in `results/quick_fit.txt`.

This is an outside check by a non-cosmologist, written with help from Claude (an AI
assistant). Corrections are welcome.

## Method

- Both models have one cosmological parameter: the matter density for ΛCDM, and the
  present void fraction `f_v0` for timescape, reported alongside its "dressed" matter density.
- The magnitude offset (supernova absolute magnitude and H0) is marginalized
  analytically, with the same likelihood DES uses.
- Timescape distances use the tracker solution exactly as written in Camilleri et al. 2024
  (DES, arXiv:2406.05048, Eqs. 44–49).
- `hd` uses DES's redshifts corrected for peculiar velocities. `cmb` uses CMB-frame
  redshifts without those corrections, which is how DES and Dam et al. (2017) tested timescape.

## Validation

- ΛCDM reproduces DES exactly: Ωm = 0.352 ± 0.017 (2024) and 0.330 ± 0.015 (Dovekie),
  matching the published values and DES's own chains.
- With DES's 2024 timescape setup (zCMB, z > 0.033, 1761 supernovae) this code gives
  f_v0 = 0.786 against DES's 0.791 (+0.039/−0.034), and Δχ² = −2.6 against about −3.4.
  DES re-ran its whole bias-correction pipeline with the cut; this code only takes a
  subset of the released distances.

## Caveats (why this is only indicative)

- The released distances already include selection-bias corrections that DES computed
  assuming a ΛCDM reference cosmology. That tilts the comparison toward ΛCDM, most of all
  at high redshift.
- Supernovae only: no BAO or CMB.
- The Bayes factor column assumes a uniform prior on the matter density for both models,
  so it depends on that choice. Δχ² is the prior-free comparison, and it is fair here
  because both models have one free parameter.
