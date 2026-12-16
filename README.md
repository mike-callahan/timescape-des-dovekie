# Timescape versus flat ΛCDM on public supernova distances

A quick, indicative comparison of Wiltshire's timescape cosmology with flat ΛCDM. It fits
both models to published supernova distances:

- DES-SN5YR, the original 2024 Dark Energy Survey release;
- DES-Dovekie, its recalibration (Popovic et al. 2025, arXiv:2511.07517);
- Unite, the combined Pantheon+ and DES-SN5YR sample of 2884 supernovae
  (Camilleri et al. 2026, arXiv:2609.05053).

## Run it

```sh
scripts/fetch_data.sh              # downloads the data into data/ (about 60 MB)
uv sync
uv run pytest                      # checks the cosmology code against independent calculations
uv run python -I -m timescape_fit fit \
    --sn5yr-2024 data/des-sn5yr-e3493cb3 --dovekie data/des-dovekie-c9a4fcaf
uv run python -I -m timescape_fit fit --unite data/unite-432f1dfd \
    --zmin 0 0.01 0.0233 0.033 0.075 0.1
uv run python -I -m timescape_fit chain <chain files>   # Omega_m from the published chains
```

`scripts/fetch_data.sh` downloads the files pinned to exact commits:
https://github.com/des-science/DES-SN5YR at `e3493cb3` (2024 release) and `c9a4fcaf`
(DES-Dovekie), and https://github.com/RyanCamo/Unite at `432f1dfd`. The data are not
redistributed here. Results tables: `results/quick_fit.txt` (DES releases) and
`results/unite_fit.txt` (Unite).

This is an outside check by a non-cosmologist, written with help from Claude (an AI
assistant). Corrections are welcome.

## Method

- Both models have one cosmological parameter: the matter density for ΛCDM, and the
  present void fraction `f_v0` for timescape, reported alongside its "dressed" matter density.
- The magnitude offset (supernova absolute magnitude and H0) is marginalized
  analytically, with the same likelihood DES and Unite use.
- Timescape distances use the tracker solution exactly as written in Camilleri et al. 2024
  (DES, arXiv:2406.05048, Eqs. 44–49).
- `hd` uses redshifts corrected for peculiar velocities. `cmb` uses CMB-frame
  redshifts without those corrections, which is how DES and Dam et al. (2017) tested timescape.

## Validation

- ΛCDM reproduces the published supernova-only values and chains:
  - DES-SN5YR: Ωm = 0.352 ± 0.017.
  - DES-Dovekie: Ωm = 0.330 ± 0.015.
  - Unite: 0.311 ± 0.011 for all supernovae, 0.311 ± 0.011 above z = 0.01, and
    0.291 ± 0.014 above z = 0.1 (2197 supernovae). The paper gives 0.310 (+0.012/−0.011),
    0.311 ± 0.011 and 0.290 ± 0.015 (687 supernovae removed).
- With DES's 2024 timescape setup (zCMB, z > 0.033, 1761 supernovae) this code gives
  f_v0 = 0.786 against DES's 0.791 (+0.039/−0.034), and Δχ² = −2.6 against about −3.4.
  DES re-ran its whole bias-correction pipeline with the cut; this code only takes a
  subset of the released distances.

## Caveats (why this is only indicative)

- The released distances already include selection-bias corrections computed
  assuming a ΛCDM reference cosmology. That tilts the comparison toward ΛCDM, most of all
  at high redshift.
- Redshift cuts are applied by taking a subset of the released distances, not by
  re-running the bias corrections, which both DES and Unite recommend for
  cosmology-grade results.
- The `cmb` rows use distances and covariances that were built for peculiar-velocity
  corrected redshifts, so they are the least self-consistent rows. This matters more for
  Unite, whose low-redshift sample is much larger.
- Supernovae only: no BAO or CMB.
- The Bayes factor column assumes a uniform prior on the matter density for both models,
  so it depends on that choice. Δχ² is the prior-free comparison, and it is fair here
  because both models have one free parameter.
