# Timescape versus flat ΛCDM on public supernova distances

A quick, indicative comparison of Wiltshire's timescape cosmology with flat ΛCDM. It fits
both models to published Type Ia supernova distances:

- **DES-SN5YR**, the 2024 Dark Energy Survey release: 1635 DES supernovae at
  0.10 < z < 1.13 plus 194 low-redshift supernovae (DES Collaboration 2024, arXiv:2401.02929).
- **DES-Dovekie**, its reanalysis (Popovic et al. 2026, MNRAS; arXiv:2511.07517), with an
  improved photometric calibration, a retrained SALT3 light-curve model and a fixed
  numerical approximation in the host-galaxy colour law.
- **Unite**, the combined Pantheon+ and DES-SN5YR sample of 2884 likely Type Ia
  supernovae (Camilleri et al. 2026, arXiv:2609.05053).

## Run it

```sh
scripts/fetch_data.sh              # downloads the data into data/ (about 60 MB)
uv sync
uv run pytest                      # checks the code against independent calculations
uv run python -I -m timescape_fit fit \
    --sn5yr-2024 data/des-sn5yr-e3493cb3 --dovekie data/des-dovekie-c9a4fcaf
uv run python -I -m timescape_fit fit --unite data/unite-432f1dfd \
    --zmin 0 0.01 0.0233 0.033 0.075 0.1
uv run python -I -m timescape_fit checks --sn5yr-2024 data/des-sn5yr-e3493cb3 \
    --dovekie data/des-dovekie-c9a4fcaf --unite data/unite-432f1dfd
uv run python -I -m timescape_fit chain <chain files>   # Omega_m from the published chains
```

`scripts/fetch_data.sh` downloads the files pinned to exact commits:
https://github.com/des-science/DES-SN5YR at `e3493cb3` (2024 release) and `c9a4fcaf`
(DES-Dovekie), and https://github.com/RyanCamo/Unite at `432f1dfd`. The data are not
redistributed here.

Results: `results/quick_fit.txt` (DES releases), `results/unite_fit.txt` (Unite),
`results/checks.txt` (the sensitivity checks below) and `results/zmin_scan.txt` (a fine
scan of the redshift cut).

This is an outside check by a non-cosmologist, written with help from Claude (an AI
assistant) and reviewed twice by independent Claude sessions. Every statement about a
paper or dataset below was checked against the source listed under Sources. Corrections
are welcome.

## Method

- Both models have one cosmological parameter: the matter density for ΛCDM, and the
  present void fraction `f_v0` for timescape, reported alongside its "dressed" matter density.
- The magnitude offset (supernova absolute magnitude and H0) is marginalized
  analytically, with the same likelihood DES and Unite use.
- Timescape distances use the tracker solution as written in Camilleri et al. 2024
  (arXiv:2406.05048, Section 7.8, Eqs. 44–49).
- Two redshift choices are fitted. `hd` uses redshifts corrected for the host galaxies'
  peculiar velocities, the standard choice. For its 2024 timescape test DES instead used
  `cmb`, CMB-frame redshifts "excluding peculiar velocity corrections of the host galaxy,
  which are calculated assuming a standard FLRW model", for both models, following
  Dam et al. (2017).
- Redshift cuts are applied to each frame's own redshift, so the two frames can keep
  slightly different supernovae at the same cut (Unite above z = 0.0233: 2566 with `hd`,
  2557 with `cmb`).

## How to read the results

Δχ² below is timescape minus flat ΛCDM, so negative values favour timescape. Both models
have one free parameter, so Δχ² equals ΔAIC; because the models are not nested, it is not
a significance.

**At DES's own cut (z > 0.033)** timescape is preferred with the uncorrected redshifts in
every dataset (DES-SN5YR −2.6, DES-Dovekie −3.1, Unite −13.1). With the corrected
redshifts it is preferred only with Unite (−7.8); DES-SN5YR (+0.7) and DES-Dovekie (+0.4)
come out essentially even. Once z_min ≥ 0.075, flat ΛCDM is preferred in every dataset
and frame.

**Everything rests on how the nearby supernovae line up with the distant ones.** The
`checks` command lets all supernovae below z = 0.1 shift together by an amount of width
σ. With σ = 0.02 mag every timescape preference disappears or nearly so; with the shift
left free, flat ΛCDM is preferred in every case (`results/checks.txt`):

| Unite | σ = 0 | 0.01 mag | 0.02 mag | free |
|---|---|---|---|---|
| corrected, z > 0.033 | −7.83 | −2.49 | +1.81 | +5.33 |
| uncorrected, all | −13.42 | −4.75 | +1.02 | +5.11 |
| uncorrected, z > 0.033 | −13.13 | −6.35 | −0.77 | +3.86 |

Offsets of this size occur between analyses of the same supernovae. The Unite paper
(Section 9.2) reports a low- versus high-redshift distance offset of −0.0031 mag between
Unite and DES-Dovekie and −0.0199 mag between Unite and Pantheon++, and notes that
Vincenzi et al. (2025) found that different host-galaxy mass measurements could lead to
0.01 mag shifts between the low- and high-redshift distance moduli.

**The difference between the two redshift choices is a shared shift, not galaxy-to-galaxy
scatter.** Dropping the peculiar-velocity corrections moves the supernovae between
z ≈ 0.01 and 0.075 by about 0.02 mag on average, and has a negligible effect above
z = 0.1. Moving the corrected data by only that bin-averaged shift reproduces the
uncorrected result (Δχ², all supernovae: DES-SN5YR −4.5 against −3.8, DES-Dovekie −3.4
against −3.0, Unite −14.7 against −13.4).

**Where to cut is contested.** DES quotes the statistical homogeneity scale as
"z ∼ 0.021 − 0.040" and adopts z_min = 0.033, following Dam et al. (2017). Seifert et al.
give a similar range (about 0.023–0.04), but argue that because timescape's uniform
quasilocal Hubble expansion condition "holds down to scales ∼4–15 Mpc", the evidence for
timescape should increase at lower cuts "if the model accurately captures the average
cosmic expansion deep in the nonlinear regime".

**The Unite preference is steady across the homogeneity range.** A finer scan
(`results/zmin_scan.txt`) gives, for Unite with corrected redshifts, Δχ² between −3.8 and
−7.8 for z_min from 0.025 to 0.05, falling to −1.3 at 0.06. DES-Dovekie over the same
range goes from +0.4 to +4.5, then +6.3 at 0.06.

**The void fraction the supernovae need differs by sample.** Supernova-only fits give
f_v0 = 0.791 for DES-SN5YR in Camilleri et al. 2024, 0.737 ± 0.029 for Pantheon+ in
Seifert et al., 0.78–0.85 for the DES releases here, and 0.87–0.93 for Unite here, a
dressed matter density of 0.10–0.18. Combining DES-SN5YR with BAO, Camilleri et al. 2024
found f_v0 = 0.665 and "a strong tension between the DES-SN5YR with BAO-θ∗⊥ datasets when
fitting the Timescape model"; Seifert et al. quote 0.695 (+0.041/−0.051) from the Planck
CMB (Duley et al. 2013).

**Other analyses reach different conclusions above z = 0.075.** Seifert et al. find
timescape preferred over ΛCDM "with ln B > 1" for z > 0.075 on Pantheon+, using their own
standardization without peculiar-velocity or cosmology-dependent bias corrections. This
analysis of the bias-corrected DES and Unite distances finds flat ΛCDM preferred there.
Lane et al. (Appendix C) applied the FLRW peculiar-velocity corrections to both models:
with their original method the full-sample evidence moved to favour ΛCDM "at a moderate
level", while with the method of Seifert et al. it gave "no significant preference for
either model". They describe these corrections as "artificial in the case of timescape".

**The Bayes factor column** assumes the same uniform prior on the matter density for both
models. It runs higher than −Δχ²/2 mainly because timescape's fit range in that density
is several times wider (Unite, corrected, all supernovae: 0.025–0.152 against
0.299–0.322), so it depends on that prior. Δχ² is the prior-free comparison.

## Validation

Flat ΛCDM, supernovae only:

| Sample | This code (posterior mean, χ²) | Published |
|---|---|---|
| DES-SN5YR | Ωm = 0.353 ± 0.017 | 0.352 ± 0.017 (paper); chain 0.3520 ± 0.0171 |
| DES-Dovekie | 0.331 ± 0.015, χ² = 1640.27 | 0.330 ± 0.015, χ² = 1640.3 (paper); chain 0.3306 ± 0.0154 |
| Unite, all | 0.311 ± 0.011, χ² = 2792.72 | 0.310 (+0.012/−0.011), χ² = 2793 (paper); chain 0.3103 ± 0.0112 |
| Unite, z > 0.01 | 0.311 ± 0.011 | 0.311 ± 0.011 (paper, appendix table) |
| Unite, z > 0.1 | 0.291 ± 0.014 (2197 SNe) | 0.290 ± 0.015 with 687 SNe removed (paper, Section 9.1) |

DES's 2024 timescape setup (zCMB, z > 0.033, 1761 supernovae; DES removed 68): this
code gives flat ΛCDM Ωm = 0.363 and timescape f_v0 = 0.786, against DES's
0.362 (+0.019/−0.018) and 0.791 (+0.039/−0.034). This code's Δχ² is −2.6; DES's Table 6
gives χ² = 1612 for timescape against 1616 for flat ΛCDM, and ½ΔAIC = −1.7. DES re-ran its
whole pipeline with the cut; this code only takes a subset of the released distances.

## Caveats

- The released distances include selection-bias corrections from survey simulations
  that assume a ΛCDM reference cosmology. Camilleri et al. 2024 found that "using a
  reference cosmology even 10σ away from the true cosmology has less than a 1σ shift in
  the results" for the models they tested, and showed "a region of expansion histories
  where we are confident in our bias corrections". Whether timescape's expansion history
  falls inside that region is not checked here, so the effect on this comparison is not
  quantified.
- Redshift cuts take a subset of the released distances instead of re-running those
  bias corrections. Unite's likelihood notes that "for cosmology-grade results, BBC should
  be re-run with the desired redshift cut applied", and DES re-ran its pipeline for its
  2024 timescape test.
- The `cmb` rows use distances and covariances built for corrected redshifts. The
  covariance has no term for the shared shift that dropping the corrections introduces,
  so that shift counts fully as signal.
- Unite's distances include a weak-lensing correction; Unite is "the first major
  supernova cosmology analysis to implement the lensing correction as default".
- Supernovae only: no BAO or CMB.

## Sources

- Camilleri et al. 2024, MNRAS, arXiv:2406.05048 (DES 2024 timescape test): Section 7.8
  (Eqs. 44–50, z_min = 0.033, the redshift choice, the homogeneity scale), the results table
  (f_v0, Ωm, the BAO fit), Table 6 (χ², ½ΔAIC), Section 8 (tension with BAO), Section 4
  (reference-cosmology tests).
- DES Collaboration 2024, arXiv:2401.02929, abstract (DES-SN5YR sample and Ωm).
- Popovic et al. 2026, MNRAS, arXiv:2511.07517: abstract (changes and Ωm), results table (χ²).
- Camilleri et al. 2026, arXiv:2609.05053 (Unite): abstract (sample and Ωm), results table
  (χ²), appendix table (z > 0.01), Section 9.1 (z > 0.1), Section 9.2 (offsets),
  Section 7.1 (delensing); `3_DATA_AND_LIKELIHOOD/SN-Unite_likelihood.py` (re-running BBC).
- Seifert et al. 2025, MNRAS Letters 537, L55, arXiv:2412.15143: f_v0 values, the z > 0.075
  result, the homogeneity range, the small-scale argument and the omitted corrections.
- Lane et al., arXiv:2311.01438 (cited as Lane et al. 2025 by Seifert et al.): Appendix C
  and Fig. C15.
