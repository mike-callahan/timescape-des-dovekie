# Timescape versus flat ΛCDM on public supernova distances

A quick, indicative comparison of Wiltshire's timescape cosmology with flat ΛCDM. It fits
both models to published supernova distances:

- DES-SN5YR, the original 2024 Dark Energy Survey release, since superseded by DES-Dovekie;
- DES-Dovekie, its recalibration (Popovic et al. 2025, arXiv:2511.07517), which among
  other changes retrains the light-curve model and fixes a colour-law approximation;
- Unite, the combined Pantheon+ and DES-SN5YR sample of 2884 supernovae
  (Camilleri et al. 2026, arXiv:2609.05053).

## Run it

```sh
scripts/fetch_data.sh              # downloads the data into data/ (about 60 MB)
uv sync
uv run pytest                      # checks the code against independent calculations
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
assistant), and reviewed by a second, independent Claude session. Corrections are welcome.

## Method

- Both models have one cosmological parameter: the matter density for ΛCDM, and the
  present void fraction `f_v0` for timescape, reported alongside its "dressed" matter density.
- The magnitude offset (supernova absolute magnitude and H0) is marginalized
  analytically, with the same likelihood DES and Unite use.
- Timescape distances use the tracker solution exactly as written in Camilleri et al. 2024
  (DES, arXiv:2406.05048, Eqs. 44–49).
- Two redshift choices are fitted. `hd` uses redshifts corrected for the host galaxies'
  peculiar velocities, the standard choice. Those corrections are computed assuming a
  standard (FLRW) cosmology, so for its 2024 timescape test DES instead used `cmb`,
  CMB-frame redshifts without them, for both models, following Dam et al. (2017).

## How to read the results

- **The `cmb` rows mostly measure one small average shift.** Dropping the
  peculiar-velocity corrections moves the supernovae between z ≈ 0.01 and 0.075 by about
  0.02 mag on average, and leaves z > 0.1 unchanged. Shifting the `hd` data by only that
  bin-averaged offset reproduces the `cmb` preference for timescape (all supernovae,
  Δχ²: DES-SN5YR −4.5 against −3.8, DES-Dovekie −3.4 against −3.0, Unite −14.7 against
  −13.4). So those rows come down to whether one accepts the average part of the
  peculiar-velocity correction below z ≈ 0.1, not to the shape of the expansion history.
- **Cuts below z = 0.033 are outside timescape's stated range.** The DES paper notes that
  timescape's average expansion law "only holds on scales greater than the statistical
  homogeneity scale, which corresponds to a CMB rest frame redshift of order
  z ∼ 0.021–0.040", and adopts z_min = 0.033. The largest Unite preferences for timescape
  are in rows below that.
- **Δχ² moves a lot with the cut.** For Unite with `hd`, it goes from −7.8 to +6.9 across
  the cuts, so differences of a few units are within the cut-to-cut variation. In every
  dataset and frame, flat ΛCDM is preferred once z_min ≥ 0.075.
- **Unite's timescape fits imply a very low matter density.** The best fits,
  f_v0 ≈ 0.87–0.93, correspond to a dressed matter density of 0.10–0.18. DES found
  f_v0 = 0.665 when its supernovae are combined with BAO, with strong tension between the
  two, and Seifert et al. quote 0.695 from the CMB.
- Δχ² compares two one-parameter models fairly (it equals ΔAIC), but because the models
  are not nested it is not a significance.

## Validation

- ΛCDM reproduces the published supernova-only values and chains:
  - DES-SN5YR: Ωm = 0.352 ± 0.017.
  - DES-Dovekie: Ωm = 0.330 ± 0.015.
  - Unite: 0.311 ± 0.011 for all supernovae, 0.311 ± 0.011 above z = 0.01, and
    0.291 ± 0.014 above z = 0.1 (2197 supernovae). The paper gives 0.310 (+0.012/−0.011),
    0.311 ± 0.011 and 0.290 ± 0.015 (687 supernovae removed).
- With DES's 2024 timescape setup (zCMB, z > 0.033, 1761 supernovae) this code gives
  flat ΛCDM Ωm = 0.363 against DES's 0.362 (+0.019/−0.018), timescape f_v0 = 0.786 against
  0.791 (+0.039/−0.034), and Δχ² = −2.6 against about −3.4. DES re-ran its whole pipeline
  with the cut; this code only takes a subset of the released distances.

## Caveats

- The released distances include selection-bias corrections from survey simulations
  that assume a ΛCDM reference cosmology. That may bias a test of timescape; its size and
  direction are not quantified here.
- Redshift cuts take a subset of the released distances instead of re-running those bias
  corrections. Unite's likelihood recommends re-running for cosmology-grade results, and
  DES re-ran its pipeline for its 2024 timescape test.
- Unite's distances also include a per-supernova weak-lensing correction.
- The `cmb` rows use distances and covariances that were built for peculiar-velocity
  corrected redshifts.
- Supernovae only: no BAO or CMB.
- The Bayes factor column assumes a uniform prior on the matter density for both models,
  so it depends on that choice. Δχ² is the prior-free comparison.

## Related work

Lane et al. 2023 (arXiv:2311.01438) and Seifert et al. 2024 (arXiv:2412.15143) compare
timescape and ΛCDM on Pantheon+, one of Unite's two parents. They fit the light-curve
standardization themselves, without the ΛCDM-dependent bias and peculiar-velocity
corrections, so they address some of the caveats above in a different way.
