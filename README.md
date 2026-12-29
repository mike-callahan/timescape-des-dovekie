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
uv run python -I -m timescape_fit fit --dovekie data/des-dovekie-c9a4fcaf \
    --unite data/unite-432f1dfd --zmin 0.025 0.028 0.03 0.033 0.036 0.04 0.045 0.05 0.06
uv run python -I -m timescape_fit checks --sn5yr-2024 data/des-sn5yr-e3493cb3 \
    --dovekie data/des-dovekie-c9a4fcaf --unite data/unite-432f1dfd
uv run python -I -m timescape_fit calibrate --sn5yr-2024 data/des-sn5yr-e3493cb3 \
    --dovekie data/des-dovekie-c9a4fcaf --unite data/unite-432f1dfd
uv run python -I scripts/bias_correction_band.py
uv run python -I -m timescape_fit models --sn5yr-2024 data/des-sn5yr-e3493cb3 --zmin 0 --frames hd
OMP_NUM_THREADS=1 uv run python -I -m timescape_fit models --unite data/unite-432f1dfd --workers 22 \
    --zmin 0 0.01 0.021 0.0233 0.025 0.028 0.03 0.033 0.036 0.04 0.045 0.05 0.06 0.075 0.1
uv run python -I -m timescape_fit chain <chain files>   # Omega_m from the published chains
```

`scripts/fetch_data.sh` downloads the files pinned to exact commits:
https://github.com/des-science/DES-SN5YR at `e3493cb3` (2024 release) and `c9a4fcaf`
(DES-Dovekie), and https://github.com/RyanCamo/Unite at `432f1dfd`. The data are not
redistributed here.

Results, in the order of the commands above: `results/quick_fit.txt` (DES releases),
`results/unite_fit.txt` (Unite), `results/zmin_scan.txt` (a fine scan of the redshift
cut), `results/checks.txt` (how much the comparison rests on the nearby supernovae),
`results/calibration.txt` (the range of Δχ² under each model),
`results/bias_correction_band.txt` (see Caveats) and `results/other_models.txt` (the other
models of Camilleri et al. 2024). The header lines at the top of each
file were added by hand.

This is an outside check by a non-cosmologist, written with help from Claude (an AI
assistant) and reviewed four times by independent Claude sessions. Every statement about
a paper or dataset below was checked against the source listed under Sources.
Corrections are welcome.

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
- To give Δχ² a scale, `calibrate` simulates 4000 datasets from the published covariance
  around each of three assumed true models: flat ΛCDM with corrected redshifts, timescape
  with corrected redshifts, and timescape with uncorrected redshifts, each at its best fit
  to all supernovae. It refits both models to every simulated dataset on every cut used in
  these results (15 cuts, each with both redshift choices). This parametric bootstrap takes
  the published covariance as complete and Gaussian.
- `models` fits the 18 other models of Camilleri et al. 2024 (Section 7) with the same
  likelihood: each model's expansion rate from the paper, curvature where the model has it,
  and a bounded Nelder–Mead fit of all its parameters. Every model that contains flat ΛCDM
  starts from flat ΛCDM's best fit, so none can end worse than flat ΛCDM. These models have
  up to three parameters, so the results file also gives ΔAIC (2 per extra parameter) and
  ΔBIC (ln N, about 8 for Unite, per extra parameter).

## How to read the results

Δχ² below is timescape minus flat ΛCDM, so negative values favour timescape. Both models
have one free parameter, so Δχ² equals ΔAIC. The models are not nested, so Δχ² is not by
itself a significance; the simulations below give its range under each model.

**Δχ² by redshift range** (corrected redshifts unless stated):

| Cut | DES-SN5YR | DES-Dovekie | Unite |
|---|---|---|---|
| none | +0.34 | +1.97 | −2.15 |
| z > 0.033 | +0.73 | +0.38 | −7.83 |
| z > 0.1 | +6.04 | +7.36 | +6.91 |
| z > 0.033, uncorrected (DES's 2024 setup) | −2.61 | −3.09 | −13.13 |

**What each model predicts** (`results/calibration.txt`). Mean ± standard deviation of
the simulated Δχ², and p, the fraction of simulations at least as far toward the other
model as the observation. "Timescape true" uses corrected redshifts; the results file also
has timescape with uncorrected redshifts, and every other cut.

| Sample, cut (corrected redshifts) | Δχ² | If flat ΛCDM is true | p | If timescape is true | p |
|---|---|---|---|---|---|
| Unite, none | −2.15 | +17.4 ± 8.3 | 0.0088 | −17.0 ± 8.3 | 0.038 |
| Unite, z > 0.033 | −7.83 | +12.6 ± 7.1 | 0.0018 | −13.1 ± 7.4 | 0.24 |
| Unite, z > 0.1 | +6.91 | +5.6 ± 4.8 | 0.62 | −6.9 ± 5.4 | 0.0053 |
| DES-Dovekie, z > 0.033 | +0.38 | +6.3 ± 5.2 | 0.12 | −6.4 ± 5.2 | 0.092 |
| DES-Dovekie, z > 0.1 | +7.36 | +1.9 ± 2.8 | 0.97 | −2.4 ± 3.2 | 0.0032 |
| DES-SN5YR, z > 0.033 | +0.73 | +5.0 ± 4.6 | 0.18 | −5.2 ± 4.7 | 0.091 |
| DES-SN5YR, z > 0.1 | +6.04 | +1.3 ± 2.4 | 0.97 | −1.8 ± 2.8 | 0.0025 |

Across all 30 rows of each sample (15 cuts × 2 redshift choices), the row furthest from
flat ΛCDM is Unite's z > 0.033 with corrected redshifts (p = 0.0018 on its own); a
simulated dataset has some row at least that far with probability 0.0067 (2.5σ,
one-sided). For DES-SN5YR and DES-Dovekie that probability is 0.25 and 0.29. The rows
furthest from timescape with corrected redshifts are the z > 0.1 rows; a simulated dataset
has some row that far with probability 0.020 for Unite (2.1σ), 0.015 for DES-Dovekie (2.2σ)
and 0.012 for DES-SN5YR (2.3σ). With timescape and uncorrected redshifts as the assumed
model, these are 0.023, 0.009 and 0.009.

The samples are not independent: DES-SN5YR and DES-Dovekie are two analyses of the same
supernovae, Unite and DES-Dovekie have 1555 supernovae in common (Unite paper, Section
9.2.1), and 1545 of Unite's 2197 supernovae above z = 0.1 are from DES.

**The nearby supernovae against the distant ones.** Giving the supernovae below z = 0.1
their own free magnitude offset changes the fits as follows (`results/checks.txt`). The
offset is data minus model for those supernovae, relative to the distant ones: positive
means they are fainter than the model predicts.

| Sample, cut (corrected redshifts) | Flat ΛCDM: χ² drop | Offset (mag) | Timescape: χ² drop | Offset (mag) |
|---|---|---|---|---|
| Unite, none | 9.80 | +0.0327 | 0.05 | −0.0021 |
| Unite, z > 0.033 | 14.90 | +0.0462 | 1.74 | +0.0147 |
| DES-Dovekie, none | 4.53 | +0.0345 | 0.11 | −0.0047 |
| DES-Dovekie, z > 0.033 | 5.58 | +0.0402 | 0.03 | +0.0027 |
| DES-SN5YR, none | 5.08 | +0.0377 | 0.00 | −0.0003 |
| DES-SN5YR, z > 0.033 | 4.61 | +0.0372 | 0.00 | +0.0003 |

For one extra parameter in nested fits, Wilks' theorem turns Unite's χ² drops of 9.80 and
14.90 into p = 0.0017 and 0.0001 (3.1σ and 3.9σ, two-sided).

The published covariances already allow for such an offset. At fixed cosmology they give it
a 1σ uncertainty of 0.0083–0.0103 mag for Unite and 0.0117–0.0131 mag for the DES releases
(all supernovae, and above z = 0.033). The part from systematics alone, expressed as the
width of an equivalent common offset, is 0.0057–0.0062 mag for Unite and 0.0077–0.0086 mag
for the DES releases. Unite releases only its total covariance, so its statistical part is
approximate (see `data.py`).

The `checks` command also widens that allowance, letting the z < 0.1 supernovae shift
together by an extra amount drawn from a Gaussian of width σ. With σ free, the nearby
supernovae no longer pin the low-to-high-redshift alignment, so that column is close to the
z > 0.1 comparison (Unite above z = 0.1: +6.91 corrected, +6.45 uncorrected):

| Unite | σ = 0 | 0.01 mag | 0.02 mag | free |
|---|---|---|---|---|
| corrected, z > 0.033 | −7.83 | −2.49 | +1.81 | +5.33 |
| uncorrected, all | −13.42 | −4.75 | +1.02 | +5.11 |
| uncorrected, z > 0.033 | −13.13 | −6.35 | −0.77 | +3.86 |

**Offsets between analyses.** The Unite paper (Section 9.2) defines
Δμ_offset = ⟨μ_HD − μ_Unite⟩_high-z − ⟨μ_HD − μ_Unite⟩_low-z over the supernovae Unite
shares with another Hubble diagram, split at z = 0.1. It reports −0.0031 mag against
DES-Dovekie and −0.0199 mag against Pantheon+. For Pantheon+ the offset becomes −0.0077 mag
when Unite uses the Pantheon+ host-galaxy masses, and 0.0002 mag when it also reverts to the
original BS21 dust parameters; host-mass uncertainties and the BS21 dust parameters are
both among the systematics in Unite's covariance (Table 4). A negative Δμ_offset means the
other analysis puts its nearby supernovae fainter, relative to its distant ones, than Unite
does. The positive flat-ΛCDM offsets above mean that flat ΛCDM would fit Unite better if
Unite's nearby supernovae were brighter, relative to the distant ones.

**Dropping the peculiar-velocity corrections** moves the supernovae between z ≈ 0.01 and
0.075 by about 0.02 mag on average, and has a negligible effect above z = 0.1. Moving
the corrected data by only that bin-averaged shift reproduces the uncorrected result
(Δχ², all supernovae: DES-SN5YR −4.5 against −3.8, DES-Dovekie −3.4 against −3.0, Unite
−14.7 against −13.4). The simulations give a change of similar size whichever model is
true. For all Unite supernovae, Δχ² changes by −11.27 from corrected to uncorrected
redshifts; the simulations give −12.75 ± 1.00 if flat ΛCDM is true, −9.99 ± 1.06 if
timescape is true, and −10.83 ± 1.06 if timescape with uncorrected redshifts is true. For
DES-Dovekie the change is −4.92 (simulations −5.10, −4.15 and −4.41, each ± 0.50), and for
DES-SN5YR −4.13 (−4.30, −3.45 and −3.71, each ± 0.48).

**Where to cut is contested.** DES quotes the statistical homogeneity scale as
"z ∼ 0.021 − 0.040" and adopts z_min = 0.033, following Dam et al. (2017). Seifert et al.
give a similar range (about 0.023–0.04), but argue that because timescape's uniform
quasilocal Hubble expansion condition "holds down to scales ∼4–15 Mpc", the evidence for
timescape should increase at lower cuts "if the model accurately captures the average
cosmic expansion deep in the nonlinear regime". For Unite with corrected redshifts, Δχ² is
−7.83 above z = 0.033, −1.32 above 0.0233, −2.45 above 0.01 and −2.15 with no cut; with
uncorrected redshifts it is −13.13, −10.79, −11.96 and −13.42.

**Across the homogeneity range.** For Unite with corrected redshifts, Δχ² is negative for
every cut from 0.01 to 0.06, between −1.31 (above 0.06) and −7.83 (above 0.033), then +2.74
above 0.075 and +6.91 above 0.1 (`results/zmin_scan.txt`, `results/calibration.txt`).
DES-Dovekie lies between +0.38 and +4.53 for cuts from 0.025 to 0.05, then +6.30 above 0.06.

**The void fraction the supernovae need differs by sample.** Supernova-only fits give
f_v0 = 0.791 for DES-SN5YR in Camilleri et al. 2024, 0.737 ± 0.029 for Pantheon+ with cuts
z_min ≥ 0.055 in Seifert et al., 0.78–0.85 for the DES releases here, and 0.87–0.93 for Unite
here, a dressed matter density of 0.10–0.18. Seifert et al. quote 0.695 (+0.041/−0.051) from
the Planck CMB (Duley et al. 2013). Combining the uncertainties in quadrature, the Unite
values are 3.3–4.2σ above that, DES-Dovekie's 2.2–2.9σ and DES-SN5YR's 1.7–2.2σ.
Combining DES-SN5YR with BAO, Camilleri et al. 2024 found f_v0 = 0.665 and "a strong tension
between the DES-SN5YR with BAO-θ∗⊥ datasets when fitting the Timescape model".

**Other analyses.** Seifert et al. find timescape preferred over ΛCDM "with ln B > 1" for
z > 0.075 on Pantheon+, using their own standardization without peculiar-velocity or
cosmology-dependent bias corrections. The comparable number here is the Bayes factor
column: above z = 0.075 it is +0.10 (corrected) and +0.60 (uncorrected) for Unite and
−1.3 to −2.0 for the DES releases; above z = 0.1 it is −1.8 to −2.5 in every sample. Lane
et al. (Appendix C) applied the FLRW peculiar-velocity corrections to both models: with
their original method the full-sample evidence moved to favour ΛCDM "at a moderate level",
while with the method of Seifert et al. it gave "no significant preference for either
model". They describe these corrections as "artificial in the case of timescape".

**The Bayes factor column** assumes the same uniform prior on the matter density for both
models. It runs higher than −Δχ²/2 mainly because timescape's fit range in that density
is several times wider (Unite, corrected, all supernovae: 0.025–0.152 against
0.299–0.322), so it depends on that prior. Δχ² is the prior-free comparison.

**Other models from Camilleri et al. 2024** (`results/other_models.txt`). Δχ² is each
model minus flat ΛCDM on Unite with corrected redshifts; negative favours the model; k is
the number of cosmological parameters. * marks a best fit on one of this repository's
parameter bounds (the paper does not give its prior ranges).

| Model | k | none | z > 0.033 | z > 0.1 |
|---|---|---|---|---|
| Timescape | 1 | −2.1 | −7.8 | +6.9 |
| ΛCDM (curved) | 2 | −5.5 | −7.9 | 0.0 |
| Flat wCDM | 2 | −5.5 | −8.3 | 0.0 |
| Flat w0waCDM | 3 | −5.5 | −11.3 | −0.1 |
| wCDM (curved) | 3 | −5.5 | −8.3 | −0.2 |
| Flat w0wzCDM | 3 | −5.5 | −10.7 | 0.0 |
| Cosmography, 3rd order | 2 | −4.8 | −8.7 | +1.4 |
| Cosmography, 4th order | 3 | −5.9 | −8.8 | −0.9 |
| Thawing scalar field | 3 | −5.4* | −9.0* | 0.0* |
| SCG | 2 | −5.6 | −8.0 | −0.3 |
| FGCG | 2 | −5.5 | −8.2 | 0.0 |
| GCG | 3 | −6.3* | −9.1* | −0.8* |
| NGCG | 3 | −5.5 | −8.6 | −0.1* |
| MPC | 3 | −5.5 | −8.6 | −0.1* |
| IDE1 | 3 | −5.5 | −8.3 | 0.0 |
| IDE2 | 3 | −5.5 | −8.5 | −0.2 |
| IDE3 | 3 | −5.5 | −8.6 | −0.1* |
| DGP | 2 | −5.5 | −7.9 | 0.0 |
| GAL | 2 | −5.5 | −7.6 | −0.2 |

- With no cut, every model with more than one parameter gains 4.8 to 6.3 over flat ΛCDM,
  and none of the three-parameter models goes beyond −6.3. Unite's own Table 8 gives the
  same −5.5 for flat wCDM and flat w0waCDM.
- At z > 0.075 and z > 0.1, every model is within 1.5 of flat ΛCDM, while timescape is
  worse by 2.7 and 6.9.
- Timescape has one parameter, so its ΔAIC and ΔBIC equal its Δχ². With no cut, AIC puts
  the two-parameter models (−2.8 to −3.6) ahead of timescape (−2.1) and BIC puts timescape
  first. At z > 0.033, timescape is first by both, just ahead of flat w0waCDM by AIC (−7.8
  against −7.3).
- With uncorrected redshifts and no cut, every model gains 12.8 to 15.3 over flat ΛCDM
  (timescape 13.4; see the results file).
- Only timescape and flat ΛCDM are calibrated with simulations, and only timescape's fits
  are checked against the bias-correction band.

## Validation

Flat ΛCDM, supernovae only. Where the papers say so (Camilleri et al. 2024 results table,
Unite Table 8), the published values are posterior medians; this code reports posterior
means.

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
gives χ² = 1612 for timescape against 1616 for flat ΛCDM, and ½ΔAIC = −1.7, which for two
one-parameter models is Δχ² = −3.4. DES re-ran its whole pipeline with the cut; this code
only takes a subset of the released distances.

The other models of Camilleri et al. 2024, refitted to DES-SN5YR (corrected redshifts, all
supernovae; `results/other_models.txt`): 11 of the 17 models in its Table 6 come within
0.35 of its ½ΔAIC, that is within 0.7 in χ² (the thawing model's α ends on the edge of the
range the paper gives for it). The other 6 end on one of this repository's parameter
bounds; wCDM, GCG and MPC still come within 0.5 in ½ΔAIC, while NGCG, IDE2 and
IDE3 fit better than the paper by 2.2, 6.1 and 1.4 in χ², so they depend on prior ranges
the paper does not state. Flat wCDM, not in Table 6, gives Ωm = 0.267 and w = −0.801
against the DES-SN5YR key paper's 0.264 and −0.80 (as quoted in Table 5). On Unite, Table 8 of the
Unite paper gives Δχ² = −5.5 for flat wCDM and flat w0waCDM (this code: −5.5 for both). For
curved ΛCDM it gives Ωm = 0.212 and ΩK = 0.26 with χ² = 2787, and Δχ² = −4.6; this code
finds Ωm = 0.213 and Ωk = 0.25 with χ² = 2787.2, which is Δχ² = −5.5 from 2792.7.

## Caveats

- The released distances include selection-bias corrections from survey simulations
  that assume a ΛCDM reference cosmology. Camilleri et al. 2024 (Section 4.1) write that
  "we can be confident in our bias corrections if the expansion history of a non-standard
  cosmological model falls within the region bounded by the blue and brown dashed lines in
  Fig. 4e": reference cosmologies with w = −1.05, and with (Ωm, w) = (0.35, −0.8), relative
  to flat ΛCDM with Ωm = 0.315. `scripts/bias_correction_band.py` compares the fitted
  timescape curves with that band (`results/bias_correction_band.txt`). The fits to the DES
  releases (f_v0 = 0.78–0.85) stay inside it, running along its lower edge (within 0.0001
  mag) below z = 0.02. The Unite fits (f_v0 = 0.87–0.93) rise above its upper edge from
  z ≈ 1.2 (f_v0 = 0.872) or z ≈ 1.0 (f_v0 = 0.934) on, by up to 0.03 mag at z = 1.2. Unite
  has 23 supernovae above z = 1, 4 of them beyond the figure's range (z > 1.2, up to 1.55),
  and the tests behind the band used DES-SN5YR simulations, not Unite's.
- Redshift cuts take a subset of the released distances instead of re-running those
  bias corrections. Unite's likelihood notes that "for cosmology-grade results, BBC should
  be re-run with the desired redshift cut applied", and DES re-ran its pipeline for its
  2024 timescape test.
- The `cmb` rows use distances and covariances built for corrected redshifts. The Unite and
  DES-Dovekie covariances include peculiar-velocity systematics (2M++ integrated along the
  line of sight, or the 2MRS velocity map instead; Unite Table 4, DES-Dovekie Section 7.6),
  but no term sized for dropping the corrections altogether, so the shared shift counts
  fully as signal. The simulations for those rows use the same covariance.
- The simulation calibration takes each published covariance as complete and Gaussian.
- Unite's distances include a weak-lensing correction; Unite is "the first major
  supernova cosmology analysis to implement the lensing correction as default".
- The other models are implemented from the equations in Camilleri et al. 2024, Section 7:
  its code repository (github.com/RyanCamo/DESSN_extensions) is no longer public. The
  cosmography models use the Taylor series of the luminosity distance, not the E(z) series
  the paper prints: on DES-SN5YR the E(z) series reaches only Δχ² = −1.58 at third order,
  while the luminosity-distance series gives the paper's values (q0 = −0.358, j0 = 0.14,
  Δχ² = −3.92, against −0.362, 0.16 and about −3.8). The paper does not give its prior
  ranges, so the bounds are this repository's choice.
- Supernovae only: no BAO or CMB.

## Sources

- Camilleri et al. 2024, MNRAS, arXiv:2406.05048 (DES 2024 timescape test): Section 7.8
  (Eqs. 44–49, z_min = 0.033, the redshift choice, the homogeneity scale), the results table
  (f_v0, Ωm, the BAO fit; medians), Table 6 (χ², ½ΔAIC), Section 8 (tension with BAO),
  Section 4 and Fig. 4e (reference-cosmology tests and the band), Section 7.1–7.7 (the
  other models' expansion rates), Table 5 (their medians) and Table 6 (their ½ΔAIC); the
  Data Availability section (the code repository).
- DES Collaboration 2024, arXiv:2401.02929, abstract (DES-SN5YR sample and Ωm).
- Popovic et al. 2026, MNRAS, arXiv:2511.07517: abstract (changes and Ωm), results table
  (χ²), Section 7.6 (peculiar-velocity systematics).
- Camilleri et al. 2026, arXiv:2609.05053 (Unite): abstract (sample and Ωm), Table 8 (χ²,
  medians; Δχ² for curved ΛCDM, flat wCDM and flat w0waCDM), appendix table (z > 0.01), Section 9.1 (z > 0.1), Section 9.2 (the offset
  definition; 9.2.1 and 9.2.2 for DES-Dovekie and Pantheon+), Table 4 (sources of
  uncertainty), Section 7.1 (delensing); `3_DATA_AND_LIKELIHOOD/SN-Unite_likelihood.py`
  (re-running BBC); the data README (survey IDs).
- Seifert et al. 2025, MNRAS Letters 537, L55, arXiv:2412.15143: f_v0 values (0.737 ± 0.029
  for z_min ≥ 0.055), the z > 0.075 result, the homogeneity range, the small-scale argument
  and the omitted corrections.
- Lane et al., arXiv:2311.01438 (cited as Lane et al. 2025 by Seifert et al.): Appendix C
  and Fig. C15.
