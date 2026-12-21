# Data-vector and likelihood tests

[View all saved plots](FIGURES.md).

The tests check three things:

- the Roman kinematic-lensing likelihood (cosmic shear, galaxy–shear
  and galaxy clustering as Fourier band powers) reads its inputs
  correctly;
- a change of a parameter or a setting updates the prediction;
- the numerical settings are accurate enough for the data vector.

In this guide, "joint 3×2pt" combines cosmic shear, galaxy–shear
and galaxy clustering in one data vector. Joint draws vary the sampled
cosmology and nuisance parameters together, retaining their correlations.

The same test code runs in several CosmoLike projects. The shared
test units README of Cosmolike Core, section "Running a project's
data-vector tests", sorts the tests into four categories (numerical
accuracy, emulators, general checks and sensitivity to physics choices)
and names the pages that explain the shared checks once; its section
"Reading a prediction comparison" defines the prediction distance
$`\Delta\chi^2`$ and its limit, 0.2. This guide records what Roman
KL runs and what it measured, and the commands that differ.

Some checks are advisory: they report their distances and have no pass
limit. The advisory checks are the accuracy checks of
`test_accuracy.py`, the E1–E4 emulator checks and the E5
hybrid-emulator comparison. Every other check asserts its stated
condition.

The tests compare against a saved snapshot of the project, the folder
`tests/frozen/`; in this guide, "frozen" means "stored in that
snapshot".

The appendix section [FAQ: What do the survey terms mean?](#terms)
defines the Roman KL bins, probes and likelihoods.

# Table of contents

1. [Running the tests](#run_tests)
    1. [End-to-end run](#end_to_end)
    2. [Numerical selections](#numerical_selections)
    3. [How the run works](#how-the-run-works)
2. [The tests](#the_tests)
    1. [CAMB settings of the checks](#camb_baseline)
    2. [The CFASTPT vs FASTPT comparison](#cfastpt_fastpt)
        1. [Accuracy of the FAST-PT grids](#fastpt_minimum)
    3. [HMCode2020 and EuclidEmulator2](#halofit_ee2)
    4. [The EE2 modification tests](#ee2_tests)
    5. [Frozen emulator checks](#advisory_checks)
    6. [Scale-cut diagnostics](#scale_cut_diagnostics)
    7. [Native integration accuracy](#native_integration_accuracy)
        1. [Cosmologies and nuisance parameters](#native_integration_points)
        2. [Broad-prior stress points](#native_integration_selection)
        3. [Shear refinement for postprocessing](#native_integration_results)
        4. [Running the native integration check](#native_integration_running)
    8. [Accuracy checks](#accuracy_checks)
        1. [All-settings cost diagnostic](#accuracy_cost)
    9. [The N-random-models check](#nmodels_check)
        1. [Running the N-random-models check](#nmodels_running)
        2. [How the points are drawn](#nmodels_draw)
        3. [The N-random-models figure](#nmodels_figure)
        4. [Measured N-random-models results](#nmodels_results)
    10. [Baryonic feedback checks](#baryon_checks)
    11. [The photo-z convention checks](#photoz_conventions)
        1. [Redshift-table state](#nz_cache_roundtrip)
    12. [The non-Limber checks](#nonlimber_checks)
        1. [Fourier cap scan](#fourier_cap_scan)
        2. [Clustering settings for sampling and reweighting](#nonlimber_kl_settings)
        3. [Reweighting a Roman KL joint chain](#nonlimber_kl_reweighting)
    13. [The sector-ladder cache check](#cache_ladder)
    14. [Setting sequences](#setting_sequences)
    15. [The non-Limber early-exit tolerance checks](#nonlimber_tolerance)
3. [Hybrid-emulator accuracy test](#hybrid-emulator-accuracy-test)
    1. [Analysis and emulator bounds](#emulator_training_range)
    2. [Saved comparison figures](#emulator_figures)
    3. [Benchmarks and the physics guard](#emulator_benchmarks)
    4. [Running the comparison](#emulator_running)
    5. [Regenerating the saved reference](#fisher_reference_regeneration)
4. [FoM convergence](#fom-convergence)
    1. [FoM changes along the ladder](#fom_ladder_results)
    2. [Running the FoM checks](#fom_running)

### Common questions

5. [Appendices about the terms and the run](#appendix_run)
    1. [FAQ: What do the survey terms mean?](#terms)
    2. [FAQ: How do I run the tests on a cluster?](#hpc_mpi_accuracy)
6. [Appendices about the stored inputs](#appendix_inputs)
    1. [FAQ: What does this project's snapshot hold?](#frozen_copy)

## Running the tests <a name="run_tests"></a>

Every output of the tests goes below `chains/`, the untracked folder
`projects/roman_kl/chains/`; this guide writes output paths from
`chains/` on.

To run every pytest check of this folder, run the commands of the
shared test units README of Cosmolike Core, section "Running only the
pytest checks", with `COCOA_PROJECT=roman_kl`. Some checks run in a child
process: the parent test checks the exit status and the assertions, so
an error message from the C library alone proves nothing.

**Threads.** Most scripts of this project read
`COCOA_TEST_OMP_THREADS` (default 4), which the shared section "Running
a project's data-vector tests" explains. A section of this guide that
needs another count sets both variables in its first step; the commands
of a section without its own thread step use the four threads of the
shared steps.

### Run the end-to-end tests <a name="end_to_end"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the end-to-end tests", with `COCOA_PROJECT=roman_kl`. The
driver sets `COCOA_TEST_OMP_THREADS` of each step from
`OMP_NUM_THREADS`. The [covariance tests](../covariance/README.md) have
a separate runner. They hold the data-vector derivatives fixed and vary
the covariance.

### What the numerical selections measure <a name="numerical_selections"></a>

The checks use **kinematic shear, 2×2pt and 3×2pt band powers**.
The production galaxy clustering calculation uses SVD rank 2 through
multipole 4000. Galaxy–shear uses FKEM through multipole 225. The
diagnostic matches the multipole limits of the two clustering methods
when measuring the SVD approximation. It preserves the production limits
for the ordinary prediction.

The additional TATT tests use the project's specified alignment amplitudes
for coordinates fixed by the example. A fixed TATT coefficient tests the
model response at that value. It does not measure a forecast marginalized
over that coefficient.

**Which points set the accuracy?** Each probe is scored at 25 focused
points, which set the MCMC setting ($`\Delta\chi^2 < 0.2`$ at every one),
and at 25 broad points, which guide the postprocessing setting; the
2×2pt diagnostic uses the 3×2pt controls with its own masked data
vector. The [numerical runner](run_numerical_accuracy.sh) evaluates every
candidate at the same points. The shared test units README of Cosmolike
Core, sections "Test points and the selection rule" and "Reading a
prediction comparison", explains how the points are drawn and how a scan
selects.

**Table 1.** What each comparison of the numerical selections changes, and the record that holds its result.

| Question | What changes | Where to read the result |
| --- | --- | --- |
| Which observable is sensitive to integration? | One local multiplier changes at a time. Other blocks must keep their original predictions in the block check. | `blocks.json` and `grid_selection.json` |
| Is Limber accurate enough? | Compare Limber with a low-multipole non-Limber calculation for galaxy clustering and galaxy–shear where present. Only galaxy clustering uses the SVD comparison. | `projection_checks.json` |
| Is the target accurate enough? | Compare the reference prediction with a second, more finely sampled prediction at the same physical point. This measures how much the target itself moved. | `distances.json`, `reference_to_finer` |
| Is the MCMC setting accurate enough? | Compare each candidate with the more finely sampled prediction. Report focused and broad errors separately. | `results.json` and `accuracy.png` |
| What does the improvement cost? | Pair the baseline and candidate on the same MPI rank for each timing point. Measure CosmoLike and CAMB separately. | `table1_paired.md` in the run's `tests/data_vector/survey_accuracy/` folder |
| Which postprocessing setting fixes the broad points? | Refine the native controls with the CAMB options fixed, recording the wavenumber range CosmoLike requests from CAMB; then refine both sets of controls against the same more finely sampled prediction. | `native_postprocessing.json` and `combined_postprocessing.json` |

The [N-random-models check](run_nmodels.sh) uses 25 focused and 50 broad
points. The [quadratic-bias comparison](run_bias_study.sh) checks the
clustering approximation separately. The additional quadratic-bias coordinates come from their own uniform priors. The focused region applies to the original survey coordinates.

### How the run works <a name="how-the-run-works"></a>

The shared test units README of Cosmolike Core, FAQ "What does the
end-to-end run do?", describes the stages of the run, and its FAQ "How
do I resume a run or repeat a step?" the resume. The numerical records
of a run sit under its `tests/data_vector/survey_accuracy/<probe>/`; the
paired timing files belong to the run and are never read from another
run. The run changes no yaml of the repository: its
`recommended_settings.tsv` lists the selected settings, and users copy
them into their own yamls, or ask an AI assistant to do the transfer.

## The tests <a name="the_tests"></a>

The frozen examples cover cosmic shear, galaxy clustering and
galaxy–shear correlations. The ten source bins give 55 shear pairs, and
each pair has 20 band powers, so the shear example has 1,100 entries.
The full example adds 45 galaxy–shear pairs and ten clustering pairs,
for 2,200 entries.

Each standard configuration has four tests: the frozen-reference drift
check and the race-condition check, each with NLA and with TATT
(mechanism: the CosmoLike core README, section "Frozen references and the race check").
The TATT variants set the parameters of Table 2.

**Table 2.** The settings of the TATT variants.

| Setting | Value |
| --- | ---: |
| `IA_model` | 1 |
| `ROMAN_KL_A2_1` | 0.05 |
| `ROMAN_KL_BTA_1` | 0.05 |
| `ROMAN_KL_A2_2` | -1.51541 |

Each test file groups related calculations. Table 3 lists the configurations and test numbers.

**Table 3.** The pytest numbers of the regression, FAST-PT and EE2 tests, per configuration.

| file | data | configuration | tests |
|---|---|---|---|
| `test_examples.py` | Roman KL | cosmic shear | 1-4 |
| `test_examples.py` | Roman KL | 3×2pt | 5-8 |
| `test_examples.py` | Roman KL | 2×2pt | 11-14 |
| `test_matter_power.py` | Roman KL | CFASTPT versus FASTPT sweep | 15-17 |
| `test_matter_power.py` | Roman KL | EE2 race condition | 18 |

The shared test units README of Cosmolike Core, FAQ "What does each
file of a data-vector folder do?", lists the standard files of a
data-vector folder. Of that list, this folder keeps the run scripts,
`test_examples.py`, `test_accuracy.py`, `test_matter_power.py`,
`test_fastpt.py`, `test_nonlimber.py`, `nonlimber_settings_scan.py`,
`nonlimber_joint_refinement.py`, `test_nonlimber_endpoint.py`, the two
photo-z files, `test_nz_cache_roundtrip.py`, `test_cache_consistency.py`
and `test_emul2.py`. Table 4 lists the files that run differently or
that this folder adds.

**Table 4.** The files of `tests/data_vector/` that differ from the
shared list or that it does not hold.

| File | What it does |
| --- | --- |
| [test_matter_power.py](test_matter_power.py) | Also compare the C and Python FAST-PT data-vector predictions over the alignment sweep. |
| [test_fastpt.py](test_fastpt.py) | Compare the unprojected C and Python FAST-PT kernels using identical linear-power inputs. |
| [test_nonlimber.py](test_nonlimber.py) | Split the shear and galaxy–shear spectra at a wavenumber cut and check the retained multipole bands, in place of the clustering cut. |
| [nonlimber_settings_scan.py](nonlimber_settings_scan.py) | Compare the clustering caps and engines (Table 16) and run the Fourier cap scan against cap 5000. |
| [test_emul2.py](test_emul2.py) | Check the EMUL2 providers of the examples and run the E1–E5 emulator comparisons. |
| [accuracy_run.py](accuracy_run.py) | Bind the survey inputs of the shared MPI accuracy tests to this project. |
| [run_nmodels.sh](run_nmodels.sh) | Compute the reference vectors of the 50 broad and 25 focused draws and run the N-random-models check; stage 4 sources it. |
| [run_bias_study.sh](run_bias_study.sh) | Run the quadratic-bias comparison; stage 2 sources it. |
| [run_fisher_summaries.sh](run_fisher_summaries.sh) | Compute the run's ΛCDM Fisher references for shear and 3×2pt. |

Run Steps :one: and :two: of the shared test units README of Cosmolike
Core, section "Frozen regression and likelihood checks", with
`COCOA_PROJECT=roman_kl`: the twelve frozen regression tests for
cosmic shear, 2×2pt and 3×2pt. This project has no independent
likelihood check (`test_native_likelihood.py`), so its Step :three:
does not apply.

### CAMB settings of the checks <a name="camb_baseline"></a>

These checks use the CAMB settings of the examples
(`EXAMPLE_EVALUATE1.yaml` for cosmic shear, `EXAMPLE_EVALUATE2.yaml`
for 3×2pt), listed in Table 5 as the MCMC settings:

- the frozen configurations;
- the fiducial accuracy checks;
- the N-random-models check, which repeats the accuracy comparison at
  many saved random points of cosmology and nuisance parameters;
- the hybrid-emulator benchmark;
- the default row of the FoM convergence check.

The refined side of the accuracy and N-random-models checks raises
them to `AccuracyBoost: 2`, `k_per_logint: 50` and `kmax: 50` (Mpc⁻¹).
The refined likelihood requests matter power up to
`accuracyboost × kmax_boltzmann` = 3 × 40 = 120 Mpc⁻¹. This product
sets the effective CAMB transfer cutoff.

**Table 5.** The CAMB settings of the examples (the MCMC settings).

| Setting | MCMC setting |
| --- | ---: |
| `halofit_version` | `mead2020` |
| `AccuracyBoost` | 1.05 |
| `k_per_logint` | 10 |
| `kmax` (Mpc⁻¹) | 10 |
| `lens_potential_accuracy` | 1 |
| `nnu` | 3.046 |
| `standard_neutrino_neff` | 3.046 |
| `num_massive_neutrinos` | 1 |
| `mnu` (eV) | 0.06 |

The shear class uses integration level 0 and radial multiplier 1. The
joint examples with galaxies override the class with level 1 and radial
multiplier 4. Galaxy clustering uses SVD rank 2 up to cap 4000, and
galaxy–shear uses FKEM up to cap 225. The radial integrals extend to
redshift 4.5.
[Shear settings](../../EXAMPLE_EVALUATE1.yaml) · [Joint settings](../../EXAMPLE_EVALUATE2.yaml)

### The CFASTPT vs FASTPT comparison <a name="cfastpt_fastpt"></a>

The shared test units README of Cosmolike Core, section "The CFASTPT vs
FASTPT comparison", describes the sweep on cosmic shear, 3×2pt and
2×2pt and the saved comparison of the FAST-PT grids. Here tests 15, 16
and 17 of `test_matter_power.py` run the sweep on cosmic shear, 3×2pt
and 2×2pt, and the 3×2pt sweep fixes the one-loop bias amplitudes
`ROMAN_KL_B2_*` at zero.

#### Accuracy of the FAST-PT grids <a name="fastpt_minimum"></a>

Each entry of Table 6 is the largest prediction distance from CFASTPT
over the 30 TATT points of the saved comparison, with the frozen mask,
at the MCMC CAMB and CosmoLike settings, with the default and the
refined FAST-PT grids of the shared section.

**Table 6.** Largest distance from CFASTPT over the 30 TATT points, at the MCMC CAMB and CosmoLike settings, with the default and the refined FAST-PT grids.

| Probe | Default FAST-PT grids, max Δχ² | Refined FAST-PT grids, max Δχ² |
| --- | ---: | ---: |
| Cosmic shear | 0.19 | 0.18 |
| 3×2pt | 0.18 | 0.17 |
| 2×2pt | 1.2×10⁻⁵ | 1.1×10⁻⁵ |

[Saved 30-point distances at both CAMB and CosmoLike settings](figures/fastpt_grid_comparison.json)

![CFASTPT versus the default and refined FAST-PT grids at 30 TATT points, under the MCMC and raised numerical settings](figures/fastpt_grid_comparison.png)

**Figure 1.** CFASTPT against the default and the refined Python
FAST-PT grids: the prediction distance at each of the 30 TATT points,
at the MCMC and at the raised settings.

Table 6 lists the largest distance at the MCMC settings; Figure 1 shows
both the MCMC and the raised numerical settings. Values printed as zero
are shown at $`5\times10^{-7}`$ in Figure 1.

Run the commands of the shared test units README of Cosmolike Core,
section "The CFASTPT vs FASTPT comparison", with
`COCOA_PROJECT=roman_kl`. This project runs the sweep from
`test_matter_power.py`: take that alternative in Steps :two: and
:three:. Its Step :four: redraws Figure 1.


### HMCode2020 and EuclidEmulator2 <a name="halofit_ee2"></a>

The shared test units README of Cosmolike Core, section "HMCode2020 and
EuclidEmulator2", describes tests NL1 (cosmic shear) and NL2 (3×2pt),
which compare the three nonlinear prescriptions of Table 7 at the same
ten cosmologies.

**Table 7.** The three nonlinear prescriptions of the comparison.

| Nonlinear prescription | Matter power used in the prediction |
| --- | --- |
| EuclidEmulator2 (EE2) | Linear CAMB power times EE2's gravity-only boost at $`z<10`$. At $`z\geq10`$ the reference uses gravity-only HMCode2020. |
| HMCode2020 | CAMB with `halofit_version: mead2020` at every redshift. |
| HMCode2020 with feedback | CAMB with `halofit_version: mead2020_feedback` and $`\log_{10}(T_{\rm AGN}/{\rm K})=7.7`$. |

Table 8 gives the median and range of each distance over the ten
cosmologies, with the frozen survey mask.

**Table 8.** Distance of each HMCode2020 prediction from the EE2 prediction over the ten cosmologies, with the frozen survey mask: median and range.

| Probe | Gravity-only HMCode2020 Δχ², median (range) | HMCode2020 with feedback Δχ², median (range) |
| --- | ---: | ---: |
| Cosmic shear | 2×10² (3.3–510) | 2.8×10³ (6.6×10²–4.4×10³) |
| 3×2pt | 8×10² (96–3300) | 8.2×10³ (2.8×10³–1.6×10⁴) |

![Distances from the EuclidEmulator2 prediction across ten cosmologies](figures/hmcode2020_vs_ee2.png)

**Figure 2.** Distance of gravity-only HMCode2020 and of HMCode2020 with
feedback from EE2, for cosmic shear and 3×2pt, at the ten cosmologies.

[Cosmic shear values](figures/nonlinear_example1.txt) ·
[3×2pt values](figures/nonlinear_example2.txt)

Run the commands of the shared test units README of Cosmolike Core,
section "HMCode2020 and EuclidEmulator2", with `COCOA_PROJECT=roman_kl`;
its Step :three: redraws Figure 2.

### The EE2 modification tests <a name="ee2_tests"></a>

Cocoa runs a modified EuclidEmulator2 build. The shared test units
README of Cosmolike Core, section "The EE2 modification tests", says
what the build changes and when the tests pass; run its commands with
`COCOA_PROJECT=roman_kl`. Its Step :two: runs the repeatability
check `TestEE2Race`, and its Step :four: redraws Figure 3.

Cocoa returned identical boost arrays at 1, 4 and 8 OpenMP threads. On
the likelihood's grid of 111 redshifts by 1,500 wavenumbers, the boost
differs only slightly from the unmodified boost; the
[record](figures/ee2_modifications/ee2_timing.json) holds the largest
difference. In Figure 3, the color gives the shear prediction
distance Δχ², computed after the projection with the survey covariance.

![Ten shear comparisons against the original EE2 across matter density and primordial amplitude](figures/ee2_modifications/ee2_modifications.png)

**Figure 3.** The shear prediction distance of the Cocoa EE2 build from
the original EE2 at ten cosmologies.

[Measured grids and revisions](figures/ee2_modifications/ee2_timing.json) ·
[Shear vectors and precision](figures/ee2_modifications/ee2_predictions.npz)

### Frozen emulator checks (`test_emul2.py`, E1–E4) <a name="advisory_checks"></a>

At the frozen NLA fiducials, E1 (cosmic shear) and E3 (3×2pt) compare
the EMUL2 likelihood score, the fit χ², with its frozen value. E2 and E4
evaluate the same point on its own and again after nine other
evaluations, with the configured OpenMP threads. They compare the two
scores.

Run the commands of the shared test units README of Cosmolike Core,
section "Frozen emulator checks", with `COCOA_PROJECT=roman_kl`. The
same section says how to read a frozen-score result and a repeatability
result; the [reference scores](../frozen/reference_chi2.json) hold the
frozen values. [E5](#hybrid-emulator-accuracy-test) answers a different question: it
compares the **EMUL2 and CAMB prediction vectors** at the same cosmology
and nuisance parameters, with the full survey precision.

**Check the configured providers.** Step :two: of the shared test units
README of Cosmolike Core, section "Running the hybrid-emulator
comparison", runs the six EMUL2 Evaluate and MCMC configurations with
`COCOA_PROJECT=roman_kl` and checks the Cobaya theory blocks that
supply each quantity; this project's `test_emul2.py` holds only the
provider check of its selector.

### Scale-cut diagnostics (`test_nonlimber.py`) <a name="scale_cut_diagnostics"></a>

**Which matter-power scales contribute to shear and galaxy–shear?**
The shared test units README of Cosmolike Core, section "Scale-cut
diagnostics", defines the UV-fraction cut of clustering. Roman KL
applies it to the shear and galaxy–shear band powers instead: it splits
each spectrum at $`k_{\rm max}/D(z)`$ and, for each redshift pair, keeps
consecutive low-multipole bands until the fraction
$`|C_{\rm UV}|/(|C_{\rm IR}|+|C_{\rm UV}|)`$ reaches 5%.

Run Step :one: of the shared test units README of Cosmolike Core,
section "Scale-cut diagnostics", and the steps of its part "Run the
Fourier cut", with `COCOA_PROJECT=roman_kl`: the four Fourier checks,
then Figure 4 and its redraw from the saved arrays. The other steps
of that section do not apply.

![Highest retained Fourier band across shear and galaxy–shear redshift pairs at each scale cut](figures/fourier_scale_cuts/fourier_scale_cuts.png)

**Figure 4.** The highest retained Fourier band of shear and
galaxy–shear at each scale cut: the median over redshift pairs and
their full range.

Each step of the curves of Figure 4 gives the highest kept band center among the 20
Fourier bands. Zero means that no band is kept. The line marks the
median over redshift pairs, and the shading spans their full range. The
last cut, at $`50\,h\,\mathrm{Mpc}^{-1}`$, is tested separately and
saved in the arrays. Both plotting commands also write a PDF. [Shear grid](figures/fourier_scale_cuts/fourier_ss.npz) ·
[Galaxy–shear Limber grid](figures/fourier_scale_cuts/fourier_gs_limber.npz) ·
[Galaxy–shear FKEM grid](figures/fourier_scale_cuts/fourier_gs_fkem.npz).


### Native integration accuracy (`test_accuracy.py`) <a name="native_integration_accuracy"></a>

The shared test units README of Cosmolike Core, section "Native
integration accuracy", explains the check.

**How the three checks build on one another**

1. Choose the MCMC settings of the line-of-sight integration on the
   focused draws of cosmology and nuisance parameters.
2. Carry those settings into the [fiducial accuracy checks](#accuracy_checks),
   which change the CAMB and native grids one control at a time and then
   all together.
3. [Test the accepted settings at 75 saved points](#nmodels_check), which
   measures the combined error away from the fiducial.

To change a setting, update the likelihood class, the example
overrides that apply and the matching saved test configuration. The diagnostic does not copy a refined setting into the
MCMC YAMLs.

Table 9 gives the node counts at the global integration level 0.

**Table 9.** The number of integration nodes of each observable at
`integration_accuracy: 0`.

| Observable | Nodes at level 0 |
| --- | ---: |
| Cosmic shear | 96 |
| Galaxy–galaxy lensing | 64 |
| Galaxy clustering | 128 |

Table 10 gives the per-observable keys.

**Table 10.** The integration keys of the native check, with their
MCMC, postprocessing and reference values. The postprocessing setting is
written L2(1, 1, 1): level 2 with the three local multipliers at 1.

| Observable | Key | MCMC setting | Postprocessing | Reference |
| --- | --- | ---: | ---: | ---: |
| **All integrations** | `integration_accuracy` | **0 / 1** | **2** | **7** |
| Cosmic shear $`C_\ell^{ss}`$ | `integration_accuracy_ss` | 1 | 1 | 2 |
| Galaxy–galaxy lensing $`C_\ell^{gs}`$ | `integration_accuracy_gs` | 1 | 1 | 2 |
| Galaxy clustering $`C_\ell^{gg}`$ | `integration_accuracy_gg` | 1 | 1 | 2 |

The scan uses level 7 with local multipliers of 2 as its reference,
with 16384 nodes per integral. A finer setting, level 7 with
multipliers of 4, checks that this reference is stable.

The MCMC global levels are 0 for cosmic shear and 1 for the joint
3×2pt examples, and all local multipliers are 1. The non-Limber radial
boost and the SVD rank are separate settings, described in the
[non-Limber checks](#nonlimber_checks).

#### Cosmologies and nuisance parameters <a name="native_integration_points"></a>

The MCMC settings must give $`\Delta\chi^2<0.2`$ at every focused
point. For each probe, the points are full rows (every sampled
parameter) of the bounded NLA Fisher draws, which keeps the
correlations among the sampled cosmology and nuisance parameters.
[Shear inputs](../fisher_reference/focused_nuisance_25.npz) ·
[3×2pt inputs](../fisher_reference/3x2pt/focused_nuisance_25.npz)

Each NLA Fisher forecast supplies 25 focused CPL draws. They vary all
27 sampled cosmological and nuisance parameters for shear, or all 37
for 3×2pt, and keep the correlations of the forecast. The TATT test
evaluates the same points with its three extra alignment parameters
fixed at the values the TATT variants set (the section
[The tests](#the_tests)), so it tests the response for that
choice. The contours come from the NLA forecast.

All four comparisons passed at every focused draw. These focused checks
use level 7 with unit local multipliers as their reference. The largest
shear distances were
[$`4.4\times10^{-4}`$ for NLA](figures/focused_shear_nla.txt) and
[0.12 for TATT](figures/focused_shear_tatt.txt). For 3×2pt they were
[$`1.9\times10^{-4}`$ for NLA](figures/focused_3x2pt_nla.txt) and
[0.040 for TATT](figures/focused_3x2pt_tatt.txt).

#### Broad-prior stress points <a name="native_integration_selection"></a>

The tail check takes ten demanding points from the [50-point
numerical-accuracy check](#nmodels_check). Here $`A_s`$ is the
primordial amplitude, $`b_i`$ the linear bias of lens bin $`i`$, and
"fid" marks the fiducial value. Ten points maximize
$`(A_s/A_s^{\rm fid})(b_i/b_i^{\rm fid})^2`$ over the ten lens bins;
the KL prior fixes the alignment amplitudes. The check evaluates each point
for cosmic shear, 2×2pt and 3×2pt, with NLA and with TATT. A warm-up
evaluation at the fiducial fills the caches before the ten
measurements.

#### Shear refinement for postprocessing <a name="native_integration_results"></a>

The measured distances at the demanding points identify candidates for
postprocessing. A failure in the broad prior alone does not show that the
MCMC settings must change.

The last YAML rows of the scan output show the class defaults. The
joint MCMC example overrides the class level 0 with level 1 and unit
local multipliers. At these ten broad points, this setting reached a
maximum $`\Delta\chi^2`$ of 0.0021 for NLA and 10.4 for TATT. Moving
to level 0 changed the measured joint native time by less than 1% with
either alignment model.

Level 2 with unit multipliers passed all 60 stress comparisons, with a
maximum of 0.169. This setting refines the line-of-sight integral.
Radial boost 8 separately refines the non-Limber radial grid when
chains are reweighted.

In the upper panel of Figure 5, each marker is the **largest error among the ten
selected broad-prior stress points**. The error is relative to level 7
with local multipliers of 2. A marker above the dashed $`\Delta\chi^2=0.2`$ line
means that at least one point fails, not that every point fails. These
stress points are separate from the focused MCMC checks.

**Conclusion.** Ten of the 17 candidates pass all six likelihoods at
all ten stress points. With the 5% timing tie rule, the cheapest passing
setting is the postprocessing setting of Table 10. Its largest distance is
Δχ² = 0.169, and its summed native time is 60.8% below that of the
level-7 (2, 2, 2) reference.

The gray band of Figure 5 marks the **native integration settings
selected for postprocessing**, L2(1, 1, 1). These settings
pass the ten tested points in all six likelihoods, with CAMB and the
other likelihood settings fixed. They pass against both the level-7
(2, 2, 2) and the finer (4, 4, 4) references.

The tested points do not cover the full prior. At the separate broad
point, L2 alone fails ($`\Delta\chi^2=0.925`$). The
[all-settings cost diagnostic](#accuracy_cost) shows that raising the
other controls makes it pass. The MCMC settings pass at every focused
point, so this tail result does not require raising them.

<img src="figures/native_integration_candidates.png" width="900" alt="Roman KL: 17 native settings, worst broad-prior errors, and runtime relative to level 7 with local multipliers of 2">

**Figure 5.** Native integration accuracy and CosmoLike time of the 17
candidate settings in the six likelihoods at the ten broad stress
points; the gray band marks the postprocessing setting.

The lower panel of Figure 5 shows the change, in percent, of the mean CosmoLike
evaluation time relative to the level-7 (2, 2, 2) reference of the same
likelihood. Zero means equal time; negative values mean a shorter
evaluation time.

[Six-family maxima and timings](figures/native_integration_selection.txt) ·
[Joint TATT values at each cosmology](figures/native_integration_3x2pt_tatt.txt).

> [!Warning]
> The reference and finer-reference integration settings need far more
> memory than the MCMC settings. The shared test units README of
> Cosmolike Core, FAQ "How much RAM should I allow for a data-vector
> run?", explains the estimate, and the appendix section
> [FAQ: How do I run the tests on a cluster?](#memory_estimate) says how
> to run it for this project's ten lens bins.

#### Running the native integration check <a name="native_integration_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`). The broad-prior timing comparison uses eight
OpenMP threads and one BLAS thread.

**Step :one:**: Set eight OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Check the MCMC settings at the focused points of the four combinations of probe and alignment model.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_accuracy.py -k focused_native_accuracy
```

**Step :three:**: Measure the targeted tail errors and native costs.

```bash
COCOA_TEST_NATIVE_SCAN=1 python -m pytest -s -v \
  projects/roman_kl/tests/data_vector/test_accuracy.py::TestNativeIntegrationAccuracy
```

Without `COCOA_TEST_NATIVE_SCAN=1`, pytest skips this hours-long scan.

The check writes one table per likelihood, `native_integration_selection.txt`
and `native_integration_candidates.png` to `chains/native_integration`.

**Step :four:**: Redraw the broad-prior figure from the selection table
of Step :three:.

```bash
python projects/roman_kl/tests/data_vector/test_accuracy.py --redraw-native projects/roman_kl/chains/native_integration
```

### Accuracy checks (`test_accuracy.py`) <a name="accuracy_checks"></a>

These checks start from the MCMC integration settings selected in the
[native check](#native_integration_accuracy). They read the frozen
configuration, report the distance of each change of numerical
settings from the MCMC prediction at the frozen fiducial, and do not
change the project settings. There are two kinds of check:

- the single-setting scan raises one setting at a time, for 3×2pt with
  NLA, and reuses the same baseline prediction;
- the combined checks raise all settings together, for cosmic shear,
  2×2pt and 3×2pt, each with NLA and with TATT.

The combined checks use the values of Table 11. The CosmoLike
core README, section "Accuracy checks", explains each setting.

<a name="accuracy_raised_settings"></a>

**Table 11.** The raised values of the combined accuracy checks.

| setting | raised to |
|---------|-----------|
| `accuracyboost` (cosmolike) | 3 |
| `integration_accuracy` (cosmolike) | 10 |
| `internal_accuracyboost` (cosmolike) | 2 |
| `kmax_boltzmann` (cosmolike) | 40 |
| `AccuracyBoost` (CAMB) | 2 |
| `k_per_logint` (CAMB) | 50 |
| `kmax` (CAMB) | 50 |

The measured Fourier band centers stay fixed, so this check does not
raise `lmax`, the multipole cutoff of the real-space transform.

Table 12 gives the prediction distances at the fiducial when all
settings are refined together, with the survey precision of the rows
kept by the mask.

**Table 12.** Distance of the prediction with every setting raised from the MCMC prediction, at the fiducial.

| Data vector | NLA $`\Delta\chi^2`$ | TATT $`\Delta\chi^2`$ |
|---|---:|---:|
| Cosmic shear | 0.0073 | 0.11 |
| Galaxy clustering and galaxy–shear | 0.016 | 0.016 |
| Joint shear, galaxy–shear and clustering | 0.023 | 0.060 |

At the joint NLA fiducial, single setting changes give these
prediction distances:

- global native table boost raised to 3: Δχ² = 0.025;
- integration level raised to 10: Δχ² = 0.00018;
- native power cutoff 40 and CAMB cutoff 50: Δχ² = 0.0058;
- CAMB accuracy boost 2: Δχ² = 0.0030;
- CAMB samples per logarithmic wavenumber interval 50: Δχ² = 0.00020.

The quick fiducial checks of the shared test units README of
Cosmolike Core, section "Running the N-random-models check", run these
checks and the accepted range of `integration_accuracy`, with
`COCOA_PROJECT=roman_kl`.

#### All-settings cost diagnostic <a name="accuracy_cost"></a>

The diagnostic examines one broad draw of the
[combined numerical-accuracy check](#nmodels_results): the draw that
`--seed 140` selects below. The diagnostic record gives its
$`A_s b_i^2/(A_s b_i^2)_{\rm fid}`$ and its $`\Delta\chi^2`$. Inspect the
selected settings before timing.

Run Steps :one: to :three: of the shared test units README of
Cosmolike Core, section "Running the N-random-models check", part
"Run the postprocessing search", with `COCOA_PROJECT=roman_kl` and
`--seed 140` in place of `--cost-point largest`: this project's
`diagnose` names its point with `--seed`. Its Step :four: does not
apply. Use Bash in the main `cocoa/Cocoa/` directory with Cocoa
activated (`source start_cocoa.sh`).

**Step :one:**: Redraw Figure 6 from the saved scores and timings of
the search.

```bash
python projects/roman_kl/tests/data_vector/test_accuracy.py diagnose --replot projects/roman_kl/chains/accuracy_cost_refined
```

<img src="figures/accuracy_diagnostic/accuracy_cost.png" width="900" alt="Roman KL broad draw examined by the cost diagnostic: prediction distances against high-controls level 10 local ×4, independently checked against ×8, and relative full and CosmoLike costs for 30 measured configurations">

**Figure 6.** The all-settings cost diagnostic at the broad draw of the
diagnostic: the prediction distance of each setting from the local ×4
and ×8 references, and its full and CosmoLike time relative to the
local ×4 reference.

The level-10 local ×4 reference has 32,768 nodes per native integral.
It differs from the local ×8 result by only
$`\Delta\chi^2=2.21\times10^{-12}`$. This reference for the broad tail
is separate from the [75-point accuracy baseline](#nmodels_check).

At this point, the MCMC baseline gives $`\Delta\chi^2=0.92849`$, and
the native setting L2(1, 1, 1) (level two with unit local multipliers)
alone gives 0.92452. Neither passes 0.2. Raising only the CosmoLike
Boltzmann cutoff to 40 gives the smallest single-setting distance,
0.62281, and also fails. The **native L2(1, 1, 1) setting with the
other controls raised** passes both references with
$`\Delta\chi^2=4.72\times10^{-6}`$. Its measured full and CosmoLike
times are 5.6% and 53.3% lower than those of the local ×4 reference.
The high-controls local ×1 case also passes.

In Figure 6, red crosses fail the 0.2 limit against at least one of
the two references, and blue circles pass. The gray reference has zero
distance by definition.

The two time panels have different
denominators: the full time relative to the full time of the reference,
and the CosmoLike time relative to the CosmoLike time of the reference.
The two percentages therefore cannot be subtracted from each other. Each timing in the linked record is a mean over ten different
cosmology and nuisance points after a warm-up, with four OpenMP threads
and one BLAS thread.
[Scores and timings](figures/accuracy_diagnostic/diagnostic.json) ·
[Prediction vectors](figures/accuracy_diagnostic/vectors.npz) ·
[Finer reference vector](figures/accuracy_diagnostic/reference_stability.npz).

<details><summary>Run the same diagnostic for a different dark-energy model</summary>

The diagnostic needs a configured Roman KL Gaussian likelihood
with a CAMB model. It needs a YAML file that gives the value of every
sampled parameter at the target point. It also needs one more row with
different cosmologies and nuisance values inside the priors of that
model. For a runnable CPL example (dark energy with an equation of
state linear in the scale factor), take the first saved broad draw.
These steps use five OpenMP threads and one BLAS thread, as the search does.

**Step :one:**: Write the first saved broad draw as the target point.

```bash
python - <<'PYPOINT'
from pathlib import Path
import numpy as np
import yaml

bank = Path("projects/roman_kl/tests/fisher_reference/3x2pt")
row = np.genfromtxt(bank / "prior_25_joint.txt", names=True)[0]
point = {key: float(row[key]) for key in row.dtype.names}
target = Path("projects/roman_kl/chains/accuracy_diagnostic/cpl_point.yaml")
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(yaml.safe_dump(point))
PYPOINT
```

**Step :two:**: Copy the header line and the first focused row,
which sets the timing point.

```bash
head -n 2 projects/roman_kl/tests/fisher_reference/3x2pt/focused_25_joint.txt \
  > projects/roman_kl/chains/accuracy_diagnostic/cpl_timing.txt
```

**Step :three:**: Print the resolved configuration, priors, coordinates
and candidate settings without evaluating models.

```bash
python projects/roman_kl/tests/data_vector/test_accuracy.py diagnose \
  --config projects/roman_kl/tests/fisher_reference/3x2pt/benchmark.yaml \
  --point projects/roman_kl/chains/accuracy_diagnostic/cpl_point.yaml \
  --timing-points projects/roman_kl/chains/accuracy_diagnostic/cpl_timing.txt \
  --native-selection projects/roman_kl/tests/data_vector/figures/native_integration_selection.txt --dry-run
```

**Step :four:**: Run the measurements.

```bash
python projects/roman_kl/tests/data_vector/test_accuracy.py diagnose \
  --config projects/roman_kl/tests/fisher_reference/3x2pt/benchmark.yaml \
  --point projects/roman_kl/chains/accuracy_diagnostic/cpl_point.yaml \
  --timing-points projects/roman_kl/chains/accuracy_diagnostic/cpl_timing.txt \
  --native-selection projects/roman_kl/tests/data_vector/figures/native_integration_selection.txt \
  --output projects/roman_kl/chains/accuracy_diagnostic/cpl_base
```

For another dark-energy model in the code, supply its own
YAML and both sets of coordinates. Check that its refined reference
has converged. The frozen ΛCDM scores and the emulator training range
apply only to the physics and parameters they were made for.

</details>

### The N-random-models check <a name="nmodels_check"></a>

The shared test units README of Cosmolike Core, section "The
N-random-models check", explains the check.

**Carry the fiducial settings into the 75-point check.** The fiducial
checks read the [frozen 3×2pt configuration](../frozen/frozen_config_example2.py)
(`example2`). They only report distances; they never write the
settings of the next check.

1. The MCMC settings come from the [3×2pt class
   YAML](../../likelihood/combo_3x2pt.yaml) and the overrides and CAMB
   settings of the [Evaluate YAML](../../EXAMPLE_EVALUATE2.yaml): the
   [native integration settings](#native_integration_accuracy) and the
   [MCMC CAMB settings](#camb_baseline).
2. The 75-point check reads that **live** Evaluate YAML together with
   the class defaults. Its refined prediction uses the
   [raised settings table](#accuracy_raised_settings), set in
   [the project test settings](../cocoa_test_utils.py) and by the shared
   high-accuracy CAMB settings. Keep these settings
   equal to the table.
3. Run the command below. Check the printed MCMC settings for CosmoLike,
   the CAMB boost and the requested and effective transfer limits
   (10/10 Mpc⁻¹). The reference generator prints the refined settings
   (50/120 Mpc⁻¹). The focused test checks the resolved baseline and
   refined configurations, the input coordinates, the archive hashes
   and the masked precision. If one of them does not match, inspect the
   changed input before regenerating references.

The 75 input points are 50 broad draws and 25 joint Fisher draws
inside the 95% region of the 35-parameter ΛCDM model. The native
integration and emulator checks use their own sets of points.
[Original 50 inputs](../nmodels_points_example2.npz) ·
[25 focused inputs](../nmodels_focused_example2.npz)

#### Running the N-random-models check <a name="nmodels_running"></a>

Run Steps :one: and :two: of the shared test units README of Cosmolike
Core, section "Running the N-random-models check", with
`COCOA_PROJECT=roman_kl`. The section
[All-settings cost diagnostic](#accuracy_cost) runs its postprocessing
search with `--seed`.

#### How the points are drawn <a name="nmodels_draw"></a>

The 50 points were first drawn with seeds 137–186. The
[table](../nmodels_points_example2.npz) keeps the 31 rows that satisfy
the priors in their positions and redraws the other 19. For each row,
it records both seeds, the row index in the first draw, and the Git
revision and SHA-256 checksum of the first archive. The loader checks
the table checksum and all scalar and joint priors. Each draw satisfies
the galaxy-amplitude cut in all ten bins.

The [25 focused draws](../nmodels_focused_example2.npz) come from the
37-parameter joint CPL Fisher matrix with $`w_0=-1, w_a=0`$ fixed. They
vary the remaining 35 parameters together, inside the joint 95% Fisher
ellipsoid and the model priors.

**Step :one:**: Check the coordinates with the saved precision matrix
and random seed.

```bash
python projects/roman_kl/tests/check_frozen_inputs.py --replay-focused-draws example2
```

These 75 draws test the joint ΛCDM example. The hybrid-emulator CPL
comparison varies both dark-energy parameters.

#### The N-random-models figure <a name="nmodels_figure"></a>

In Figure 7, circles mark broad draws and triangles mark focused
(joint Fisher) draws. The amplitude axis shows the largest
$`A_s b_i^2/(A_s b_i^2)_{\rm fid}`$ among the ten lens bins. The
dashed line marks $`\Delta\chi^2=0.2`$, and the color scale stops at 1.

The upper-middle panel overlays the 68% and 95% marginalized contours
in $`\Omega_m`$ and $`10^9 A_s`$. A point selected inside the
35-dimensional region can lie outside a two-dimensional 95% contour.
The upper-right panel shows the same contours with tighter axis
ranges.
[Conditional ΛCDM contours](../fisher_reference/3x2pt/lcdm_accuracy_contours.json)

**Step :one:**: Redraw the figure from its saved points, scores and
contours.

```bash
python projects/roman_kl/tests/data_vector/plot_nmodels_accuracy.py --example example2 \
  --output projects/roman_kl/chains/plot_nmodels/nmodels75.png
```

#### Measured N-random-models results <a name="nmodels_results"></a>

All 25 focused draws pass the $`\Delta\chi^2<0.2`$ target, and 36 of
the 50 broad draws pass. The broad median is 0.12 and the maximum 4.9.
The focused median is 0.026 and the maximum 0.033. These distances
measure the combined change of the CAMB sampling, the CosmoLike grids
and the integration.

![Combined numerical accuracy at 50 broad and 25 joint Fisher-focused cosmologies](figures/accuracy_nmodels75_example2_seed137.png)

**Figure 7.** The combined numerical accuracy of the MCMC setting at the
50 broad (circles) and the 25 joint Fisher-focused (triangles)
cosmologies, with the conditional ΛCDM Fisher contours.

Read the [75 distances](figures/accuracy_nmodels75_example2_seed137.txt),
and use the [single-setting diagnostic](#accuracy_checks) to inspect a
broad draw.

### Baryonic feedback checks <a name="baryon_checks"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Baryonic feedback checks", with `COCOA_PROJECT=roman_kl`. This
project has no external suppression-table check, so its Step :three:
runs the drift tests only.

### The photo-z convention checks (`test_photoz_conventions.py`) <a name="photoz_conventions"></a>

The shared test units README of Cosmolike Core, section "The photo-z
convention checks", explains the conventions and the check; Table 13
lists those of this project.

**Table 13.** The photo-z conventions of the check: the default and each alternative tested.

| Setting | Roman KL default | Alternative tested |
| --- | --- | --- |
| `photoz_interpolation_type` | `0`, cubic spline | `1`, linear |
| `photoz_interpolation_type` | `0`, cubic spline | `2`, monotone Steffen |
| `photoz_zmid_convention` | `0`, left bin edges (`Z_LOW`) | `1`, sample points (`Z_MID`) |

Table 14 gives the distance of each alternative from the default.

**Table 14.** Distance of each photo-z convention from the default at the frozen cosmic-shear fiducial.

| Convention | Result |
| --- | --- |
| default | $`\chi^2 = 6.76\times10^{-11}`$, the [frozen reference](../frozen/reference_chi2.json) |
| linear | $`\Delta\chi^2 = 1.9\times10^{-5}`$ |
| Steffen | $`\Delta\chi^2 = 1.39\times10^{-6}`$ |
| Z_MID | $`\Delta\chi^2 = 2.16`$ |

[Saved measured values](figures/photoz_conventions_example1.json)

Run the commands of the shared test units README of Cosmolike Core,
section "The photo-z convention checks", with `COCOA_PROJECT=roman_kl`. Its
Step :three: draws Figures 8 and 9, and its Step :four: runs the
redshift-table state check.

The fractional change divides by the default band power. Near a zero
crossing of the band power, a large ratio can come from a small absolute
difference.

![Roman KL shear band-power change when redshifts are assigned at the cell midpoint](photoz_zmid_dcl.png)

**Figure 8.** Fractional change of the shear band powers when the n(z)
redshifts are assigned at the cell midpoint.

![Roman KL shear band-power changes for alternative redshift interpolation schemes](photoz_interp_dcl.png)

**Figure 9.** Fractional change of the shear band powers with linear and
Steffen n(z) interpolation instead of cubic splines.

#### Redshift-table state (`test_nz_cache_roundtrip.py`) <a name="nz_cache_roundtrip"></a>

The shared section "The photo-z convention checks" describes this
check; its Step :four: runs it.

### The non-Limber checks <a name="nonlimber_checks"></a>

The shared test units README of Cosmolike Core, section "The non-Limber
checks", explains the projections, FKEM and the low-rank engine. For
either switch of Table 15, `1` uses Limber at every multipole and `0`
uses the non-Limber engine of the table below its cap.

**Table 15.** The projection settings of the non-Limber checks and their values in this project.

| Observable | Setting | Roman KL default |
| --- | --- | --- |
| Galaxy–galaxy lensing | `adopt_limber_gs` | `0` |
| Galaxy clustering | `adopt_limber_gg` | `0` |
| FKEM cap | `lmax_nonlimber` | `225` |
| Clustering engine | `nonlimber_lowrank_gg` | `1` (SVD) |
| SVD rank | `nonlimber_lowrank_rank` | `2` |
| SVD cap | `nonlimber_lowrank_lmax` | `4000` |
| Radial grid boost | `nonlimber_accuracyboost` | `4 (3x2pt), 1 (shear)` |
| Radial grid end (redshift) | `nonlimber_zmax` | `4.5` |

Galaxy clustering uses the low-rank SVD projection of Table 15. All
20 measured band centers lie below 4000. Galaxy–shear keeps FKEM up
to cap 225 in every sampling and postprocessing comparison.

At the frozen NLA fiducial, replacing the default projection with
Limber at every multipole, for one probe at a time, gives these
prediction distances:

- Galaxy–shear: $`\Delta\chi^2=0.103`$, which the test requires within
  5%.
- Galaxy clustering: $`\Delta\chi^2=47.3`$, which the test requires
  within 5%.

Switching clustering to FKEM with cap 225 gives $`\Delta\chi^2=0.43`$.
[Saved fiducial comparison](figures/nonlimber_lowrank_fiducial.json)
Each test checks that switching back restores SVD exactly and that the
shear and galaxy–shear blocks stay the same.

**Running the fiducial non-Limber checks.** Run Steps :one: to :four:
of the shared test units README of Cosmolike Core, section "Running the
non-Limber checks", with `COCOA_PROJECT=roman_kl`: the projection
comparisons, the low-rank switch and the endpoint check. Its
quadratic-bias study, radial grid density and transition scans are not
part of this project's tests; the cap scans and the bias study below
take their place. The end-to-end run adds the joint refinement of the
shared section "The non-Limber to Limber transition".

**Why cover all clustering bands?** The cap comparison uses the same
25 broad prior draws and 25 focused 35-parameter ΛCDM draws in every
calculation. The focused forecast used FKEM cap 225, radial boost 4 and
integration level 1, with both early exits off. The 25 broad draws vary
every sampled cosmological and nuisance parameter. All ten quadratic
galaxy biases are fixed at zero. The diamond is the fiducial, separate
from both groups.

![Clustering projection at six caps, fixed quadratic bias](figures/nonlimber_clustering_caps.png)

**Figure 10.** Clustering projection at six caps with fixed quadratic
bias: FKEM against SVD rank 16 at the same cap, and each engine against
its own prediction at cap 2000.

In Figure 10, the left panel compares FKEM with SVD rank 16 at the same cap. The
middle and right panels compare each engine with its own prediction at
cap 2000. Against cap 2000, cap 600 gives maxima of 0.025 (FKEM) and
0.022 (SVD) at the focused draws. Both pass at 5/25 broad draws, with
maxima of 20 and 16. At cap 1500, the broad counts are 22/25 and 19/25.
The galaxy–shear prediction stays at cap 225. Three measured bands lie
above multipole 2000, so that cap is a finite reference.


**Step :one:**: Reevaluate the archived coordinates with the six clustering caps.

```bash
python projects/roman_kl/tests/data_vector/nonlimber_settings_scan.py --clustering-caps \
  --archived-points projects/roman_kl/tests/data_vector/figures/nonlimber_clustering_caps.npz \
  --output projects/roman_kl/chains/nonlimber_caps/clustering_caps.npz
```

**Step :two:**: Redraw the six-cap comparison from saved scores.

```bash
python projects/roman_kl/tests/data_vector/nonlimber_settings_scan.py --redraw-engine-caps \
  projects/roman_kl/tests/data_vector/figures/nonlimber_clustering_caps.npz \
  --output projects/roman_kl/chains/nonlimber_caps/clustering_caps.png
```

The [four-cap comparison](figures/nonlimber_engine_caps.png) changes the
clustering and galaxy–shear caps together. Its
[saved vectors and scores](figures/nonlimber_engine_caps.npz) contain
the contributions of both diagonal blocks and their signed covariance
cross term.

**Step :three:**: Reproduce that matched-cap comparison at the same archived points.

```bash
python projects/roman_kl/tests/data_vector/nonlimber_settings_scan.py --engine-caps \
  --archived-points projects/roman_kl/tests/data_vector/figures/nonlimber_engine_caps.npz \
  --output projects/roman_kl/chains/nonlimber_caps/engine_caps.npz
```

#### Fourier cap scan <a name="fourier_cap_scan"></a>

The [separate Fourier cap scan](nonlimber_settings_scan.py) compares the
ordinary 3×2pt prediction with caps 800, 1200, …, 4800 against an
independent cap-5000 reference. It also scores the production setting.
Galaxy clustering keeps SVD rank 2 while its cap follows each trial;
galaxy–shear keeps FKEM while its cap follows the same trial. Production
uses SVD cap 4000 for clustering and FKEM cap 225 for galaxy–shear.
All 20 measured band centers are below multipole 4000.

The scan includes the fiducial, the first 25 broad rows and 25 focused
ΛCDM rows from the checksum-pinned
[`nmodels_points_example2.npz`](../nmodels_points_example2.npz) and
[`nmodels_focused_example2.npz`](../nmodels_focused_example2.npz) banks.
Cosmology, nuisance parameters, CAMB spectra and ordinary native accuracy
stay fixed at each point; both non-Limber early exits are zero for the cap
comparisons. CAMB runs once per point.

The full retained 3×2pt precision
gives joint $`\Delta\chi^2`$, separate galaxy-clustering (gg) and
galaxy–shear (gs) terms, and their **signed covariance cross term**. These
terms sum to the joint distance. Cosmic shear must stay unchanged. The run
checks native cap and tolerance readbacks and restores the production
prediction exactly.

Changing the SVD cap also changes the wavenumber grid used by the fit.
The scan therefore recomputes both 4800 and 5000 even though both caps
cover every measured center. A difference here can include interpolation
changes. Test radial resolution and SVD rank separately. The
[six-cap clustering comparison](#nonlimber_checks) and
[matched-cap comparison](#nonlimber_kl_settings) retain their own archived
points and finite references.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`). Use a fresh output directory.

**Step :one:**: Set four OpenMP threads per MPI rank and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Check the archived inputs and resolved settings without evaluating the models.

```bash
python projects/roman_kl/tests/data_vector/nonlimber_settings_scan.py --fourier-cap-scan --dry-run \
  --output projects/roman_kl/chains/fourier_cap_scan
```

**Step :three:**: Run the scan. The end-to-end run also runs this step,
among its selections. When the end-to-end Slurm run uses at least 90
cores for its parallel steps, the scan uses six MPI ranks with 15
threads each, with three ranks per socket. The preflight checks this
layout before the scan.

```bash
mpirun -n 6 --bind-to none python -m mpi4py projects/roman_kl/tests/data_vector/nonlimber_settings_scan.py --fourier-cap-scan --mpi \
  --output projects/roman_kl/chains/fourier_cap_scan
```

Read `fourier_cap_scan.npz` for the vectors, precision, point coordinates,
settings and four score terms. `fourier_cap_scan.json` gives group maxima
and medians against cap 5000, plus the 4800-to-5000 comparison. An
end-to-end run writes both under `tests/data_vector/figures/fourier_cap_scan/` in its run folder.

The report lists the first scanned cap with full $`\Delta\chi^2<0.2`$ at
every focused point, excluding the reference itself. Broad scores are
advisory. The study leaves the example YAMLs unchanged.

#### Clustering settings for sampling and reweighting <a name="nonlimber_kl_settings"></a>

The [project summary](../../README.md#non-limber-galaxy-clustering)
uses the conditional Fisher draws of the SVD reference. It compares
FKEM at caps 225 and 4000, and SVD rank 2 at radial boosts 4 and 8,
with SVD rank 16 at boost 16. All four comparisons keep the whole
survey vector, its covariance and the same galaxy–shear cap of 225.
The FKEM cap-4000 diagnostic builds its clustering bands directly and
joins them to the galaxy–shear prediction of the same point at cap 225
and radial boost 4.

**Table 16.** Distance of each clustering setting from SVD rank 16 at radial boost 16, at the focused and broad draws (in parentheses: the draws below 0.2).

| Clustering setting | Focused max Δχ² (pass) | Broad max Δχ² (pass) |
| --- | ---: | ---: |
| FKEM, cap 225, boost 4 | 0.54 (0/25) | 74 (0/25) |
| FKEM, cap 4000, boost 4 | 0.068 (25/25) | 15 (8/25) |
| SVD rank 2, cap 4000, boost 4 | 0.0054 (25/25) | 0.45 (24/25) |
| SVD rank 2, cap 4000, boost 8 | 0.0030 (25/25) | 0.047 (25/25) |

Parentheses count the draws below 0.2. Both maxima are distances
against SVD rank 16 at radial boost 16, with the full inverse covariance
of the survey. The command requires both SVD rank-2 settings to pass at
all 25 focused draws, and it reports the broad draws and the FKEM
comparisons separately. The focused draws set the minimum accuracy for
MCMC. The broad draws guide the postprocessing check.

The timing used the same ten saved points after a warm-up, four OpenMP
threads, one BLAS thread and the same rank-2 and galaxy–shear settings.
The full evaluation (CAMB and CosmoLike) at cap 4000 took 0.069% longer
than at cap 600, and its CosmoLike part took 2.44% longer. So the MCMC choice of cap 4000
covers all measured clustering bands at a very small extra cost in this
workload. It also keeps a margin beyond the focused minimum.
[Saved cap timings](figures/nonlimber_bias/rank2_limit_timing_summary.json)

**Step :one:**: Evaluate the two FKEM caps and three SVD settings.

```bash
python projects/roman_kl/tests/data_vector/nonlimber_settings_scan.py --radial-ranks \
  --archived-points projects/roman_kl/tests/data_vector/figures/nonlimber_reference_summary.npz \
  --output projects/roman_kl/chains/nonlimber_caps/reference_summary.npz
```

**Step :two:**: Redraw the four-panel summary from its saved archive.

```bash
python projects/roman_kl/tests/data_vector/nonlimber_settings_scan.py --redraw-engine-caps \
  projects/roman_kl/tests/data_vector/figures/nonlimber_reference_summary.npz \
  --output projects/roman_kl/chains/nonlimber_caps/reference_summary.png
```

**Clustering with quadratic bias.** The [separate bias study](figures/nonlimber_bias/)
adds one free quadratic density bias in each of the ten lens bins, each
with a flat prior from −3 to 3. Both projection studies use ΛCDM. The
25 focused draws with free bias come from a 45-parameter FKEM Fisher
forecast at cap 600 with nonzero quadratic bias. The 25 broad draws
come from the priors. All 45 parameters vary together. The
35-parameter comparison above fixes all quadratic biases at zero.

At matched clustering cap 600, FKEM and rank-16 SVD agree within
$`\Delta\chi^2<0.2`$ at all 25 focused points (maximum 0.044). Eight
of the 25 broad draws pass. At matched cap 1000, the focused maximum
is 0.047 and the same eight broad draws pass.
[Saved scores for both caps](figures/nonlimber_bias/bias_comparison.json)

![Roman KL FKEM versus SVD rank 16 with ten free quadratic biases at matched clustering cap 600](figures/nonlimber_bias/bias_comparison.png)

**Figure 11.** FKEM against SVD rank 16 with ten free quadratic biases at
matched clustering cap 600, at the 25 focused and the 25 broad draws.

At clustering cap 4000, galaxy–shear cap 225 and radial boost 4, FKEM
and two-term SVD agree within $`\Delta\chi^2<0.2`$ at all 25 focused
points (maximum 0.052). Only five broad draws pass. The median distance
is 1.3 and the largest is $`1.2\times10^5`$. These distances measure
the disagreement between two finite projection calculations on the same
inputs. At the worst broad draw, both methods give a negative galaxy
auto-spectrum in the highest band of lens bin 1. Agreement between the
projections cannot show whether the bias model is physically valid
there.

![Comparison of galaxy-clustering predictions across ten free quadratic biases](figures/nonlimber_bias/all_gg_engines.png)

**Figure 12.** FKEM against two-term SVD at clustering cap 4000 with ten
free quadratic biases, at the 25 focused and the 25 broad draws.

For SVD at cap 4000 and rank 2, changing the radial boost from 4 to 16
gives a maximum distance of 0.0016 over the focused draws. Three broad
draws exceed 0.2, and the largest distance is 0.87. Starting from boost
8 instead puts all 50 below 0.0029 relative to boost 16. The three
settings do different things: quadratic bias changes the galaxy
physics, the rank sets the number of separable terms, and the radial
boost sets the resolution of the integration.

**Step :one:**: Copy the measured points and the Fisher contours into a new
working folder below `chains/`.

```bash
mkdir -p projects/roman_kl/chains
```

```bash
cp -R projects/roman_kl/tests/data_vector/figures/nonlimber_bias projects/roman_kl/chains/nonlimber_free_bias
```

**Step :two:**: Compare FKEM and SVD at clustering cap 4000 with the same
galaxy–shear prediction at 225.

```bash
python projects/roman_kl/tests/data_vector/test_nonlimber.py --bias-study all-gg --output projects/roman_kl/chains/nonlimber_free_bias
```

**Step :three:**: Redraw the saved FKEM–SVD comparison.

```bash
python projects/roman_kl/tests/data_vector/test_nonlimber.py --bias-study redraw-all-gg --output projects/roman_kl/chains/nonlimber_free_bias
```

**Step :four:**: Redraw the saved matched-cap 600 and 1000 comparisons.

```bash
python projects/roman_kl/tests/data_vector/test_nonlimber.py --bias-study redraw-comparison --output projects/roman_kl/chains/nonlimber_free_bias
```

#### Reweighting a Roman KL joint chain <a name="nonlimber_kl_reweighting"></a>

The joint chain uses two SVD terms per lens bin for galaxy clustering,
a clustering cap of 4000, a galaxy–shear cap of 225 and radial boost 4.
To check how the inference depends on the radial integration, evaluate
the same parameter samples with radial boost 8. Keep the same
clustering rank, multipole caps, integration level 1, priors, survey
inputs and scale cuts. The comparison evaluates both clustering and
galaxy–shear on the finer radial grid.

The postprocessing files of case 2 and case 3 also replace the EMUL2
matter power with CAMB.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Reweight the saved chain. Run the one of these
alternatives that matches the chain.

Case 2, the joint ΛCDM chain:

```bash
cobaya-run ./projects/roman_kl/post/EXAMPLE_POST2.yaml
```

Case 3, the joint CPL chain:

```bash
cobaya-run ./projects/roman_kl/post/EXAMPLE_POST3.yaml
```

Each file reads the chain named by `output` and writes the reweighted
chain under `post.suffix`. Its log weights include both the change of
theory code and the change of radial sampling. Compare the effective
sample size and the parameter constraints before and after
reweighting.

For a case 2 chain sampled with CAMB, a separate postprocessing file
isolates the radial change. With the same prior, Cobaya adds the new
minus the old log-likelihood to each log weight.

**Step :one:**: Set four OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Write the file `post_radial.yaml` in the Cocoa directory.

```yaml
output: ./projects/roman_kl/chains/EXAMPLE_MCMC2
post:
  suffix: radial8
  remove:
    likelihood:
    - roman_kl.combo_3x2pt
  add:
    likelihood:
      roman_kl.combo_3x2pt:
        path: ./external_modules/data/roman_kl
        integration_accuracy: 1
        nonlimber_accuracyboost: 8.0
```

**Step :three:**: Run it.

```bash
cobaya-run post_radial.yaml
```

### The sector-ladder cache check <a name="cache_ladder"></a>

The shared test units README of Cosmolike Core, section "The
sector-ladder cache check", explains the check; Table 17 lists the two
models of this project.

**Table 17.** The two 3×2pt models of the sector ladder.

| 3×2pt model | Configuration |
| --- | --- |
| NLA | the frozen 3×2pt configuration (`EXAMPLE_EVALUATE2.yaml`) |
| TATT | the frozen 3×2pt configuration with the TATT point |

The TATT ladder starts from nonzero tidal amplitudes. Its steps
therefore also test the FAST-PT tables, which NLA does not use.

Run the commands of the shared test units README of Cosmolike Core,
section "The sector-ladder cache check", with `COCOA_PROJECT=roman_kl`.

### Setting sequences <a name="setting_sequences"></a>

The shared test units README of Cosmolike Core, section "Setting
sequences", explains the check.

The sequences start from the cosmic-shear example (ten source bins)
and the 3×2pt example (ten lens bins), with NLA and with TATT. They
change the number of redshift bins, the intrinsic alignment, the galaxy
bias, the choice of linear or nonlinear power and the `antilles-2`
baryonic-feedback scenario. They also rebuild the 2×2pt model and check
that a second model in the same process starts from its own settings.

Run Steps :one: to :three: of the shared test units README of
Cosmolike Core, section "Setting sequences", with
`COCOA_PROJECT=roman_kl`. This project has no ownership check
(`test_cache_transitions.py`), so its Step :four: does not apply.

### The non-Limber early-exit tolerance checks <a name="nonlimber_tolerance"></a>

Fourier band powers are evaluated at fixed band centers and do not use
the early exit of the real-space projects (the shared FAQ "What do the
terms of the data-vector guides mean?" defines it). Changing only
the configured clustering and galaxy–shear tolerances (0.002 and 0.01)
must leave the predictions the same bit for bit. This checks the state
of the code.

The full-covariance $`\Delta\chi^2`$ at the focused points measures the
accuracy of the chosen non-Limber cap. Runtime choices use the saved
paired timings of the [cap comparison](#nonlimber_checks).
The broad-prior tails guide postprocessing. The derivative tests turn
both exits off. The separate Limber-switch checks in that section score
a different change of the projection.

Table 16 gives the accuracy of the MCMC setting, rank 2 with cap
4000, at the focused points, and the section
[Clustering settings for sampling and reweighting](#nonlimber_kl_settings)
its cost.

**Step :one:**: Run the independent tolerance, stencil and return-to-baseline checks.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_nonlimber.py::TestNonLimberTolerance
```

The [CPL evaluation](../../EXAMPLE_EVALUATE3.yaml) varies the physical
$`w_0`$, $`w_a`$ and the bias of the last lens bin separately. At caps
150 and 200, the FKEM fourth-difference statistic (the fourth difference
of the five predictions of a five-point finite-difference derivative)
was $`5.1\times10^{-2}`$ for $`w_0`$ and $`1.6\times10^{-2}`$ for
$`w_a`$. Both exceed the absolute bound $`6.0\times10^{-3}`$, so the
FKEM test of the switch between caps fails. The statistic contains
physical curvature as well as numerical noise.

This check selects the two FKEM caps on purpose. The joint MCMC
examples use SVD rank 2 and cap 4000 for clustering. Rank-5 SVD passed
its comparison with FKEM at caps 150 and 200, and the test restored the
MCMC configuration bit for bit.

## Hybrid-emulator accuracy test <a name="hybrid-emulator-accuracy-test"></a>

The shared test units README of Cosmolike Core, section "Testing a
hybrid emulator", explains the comparison. [The driver](../compare_emulator_camb.py)
compares EMUL2 with CAMB at 25 broad and 25 focused points per probe.

<!-- hybrid-emulator figure -->

### Analysis and emulator bounds <a name="emulator_training_range"></a>

The shared section "Testing a hybrid emulator" gives the bounds that
every comparison applies; Table 18 lists the analysis limits of this
project.

**Table 18.** The analysis limits of the EMUL2 against CAMB comparison.

| Parameter | Range |
| --- | --- |
| Total matter density | 0.2 < Ωm < 0.475 |
| Scalar spectral index | 0.89 ≤ nₛ ≤ 1.04, within the example prior |
| Primordial amplitude | 1 < 10⁹ Aₛ ≤ 3.5 |
| Hubble constant | H₀ < 85 km/s/Mpc |
| Present dark-energy equation of state in CPL | w₀ > −2 |
| Early-time dark-energy equation of state | w₀ + wₐ < −0.4 |
| Physical baryon density | Ωb (H₀ / 100)² < 0.035 |

[EMUL2 configuration](../../EXAMPLE_EMUL2_EVALUATE3.yaml)

### Saved comparison figures <a name="emulator_figures"></a>

In Figures 13 and 14, open symbols show broad draws and filled symbols show
focused draws. Solid and dashed curves show the 68% and 95% Fisher
regions, with the nuisance parameters marginalized.

Both benchmarks use one massive neutrino with total mass 0.06 eV, the
MCMC CAMB settings (1.05/10/10) and unit local multipliers. The 3×2pt
benchmark uses integration level 1 and SVD rank 2, with a clustering
cap of 4,000 and a galaxy–shear cap of 225. All 100 pairs of
predictions at matched coordinates were finite and inside the support
cuts. Each row of Table 19 contains 25 draws.

**Table 19.** EMUL2 against CAMB: the distance at the 25 broad and the 25 focused draws of each probe.

| Probe and draws | Median Δχ² | Maximum Δχ² | Draws with Δχ² < 0.2 | Draws with Δχ² < 1 |
| --- | ---: | ---: | ---: | ---: |
| Shear, broad | 0.39 | 12 | 5 | 16 |
| Shear, focused | 0.21 | 1.4 | 12 | 23 |
| 3×2pt, broad | 31 | 1.0 × 10³ | 0 | 0 |
| 3×2pt, focused | 1.2 | 5.4 | 0 | 12 |

With these settings, EMUL2 misses the 3×2pt target even inside the
sampled forecast region. Reweight EMUL2 chains with CAMB before
reporting constraints.

**Cosmic shear**

![Roman KL shear EMUL2 prediction distances from CAMB](figures/emulator_precision.png)

**Figure 13.** EMUL2 against CAMB: the shear prediction distance at the
25 broad and the 25 focused draws.

**Full 3×2pt**

![Roman KL joint EMUL2 prediction distances from CAMB](figures/emulator_precision_3x2pt.png)

**Figure 14.** EMUL2 against CAMB: the 3×2pt prediction distance at the
25 broad and the 25 focused draws.

[Prediction scores and input hashes](figures/emulator_precision.json).

### Benchmarks and the physics guard <a name="emulator_benchmarks"></a>

The shared section "Testing a hybrid emulator" describes the saved
benchmarks, `benchmark.yaml` for [cosmic shear](../fisher_reference/)
and [full 3×2pt](../fisher_reference/3x2pt/), and the physics guard
that checks their CAMB blocks. The pytest version of the comparison,
E5, lives in `test_emul2.py`.

Each CPL probe has 25 broad-prior and 25 focused draws. All 27 shear
or 37 joint cosmology and nuisance parameters vary together. The joint
emulator comparison needs draws inside the training range of the
emulators. The [25 joint focused draws](../fisher_reference/3x2pt/focused_25_emulator.txt)
keep 24 rows of the joint native point set and use the next weighted
Fisher draw inside the range for the remaining row. Both predictions
receive the same coordinates.
[Draw selection](../fisher_reference/3x2pt/focused_25_emulator_provenance.json)
records the excluded row and the model limit.

### Running the comparison <a name="emulator_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the hybrid-emulator comparison", with
`COCOA_PROJECT=roman_kl`. The same section redraws a saved
comparison. Without `--advisory`, this project's driver enforces
$`\Delta\chi^2 < 0.2`$.

### Regenerating the saved reference <a name="fisher_reference_regeneration"></a>

`check_fom_convergence.py --save-fisher-contours` prepares the contour
calibration of one benchmark in a folder below `chains/`; it leaves
`tests/fisher_reference/` unchanged. The shared test units README of
Cosmolike Core, section "Running the hybrid-emulator comparison", part
"Regenerate a saved Fisher calibration", gives the commands, with
`COCOA_PROJECT=roman_kl`.

## FoM convergence <a name="fom-convergence"></a>

**Result: which setting Fisher forecasts use.** Every Fisher forecast
of this project uses the row in bold of the ladder of
Table 21 (the section [FoM changes along the ladder](#fom_ladder_results)).
The ladder is a sequence of increasingly accurate settings, one per
table row, starting from the MCMC settings. Table 20 gives the
settings of the bold row.

**Table 20.** The MCMC settings of the examples and the settings of the Fisher forecasts (the bold row of Table 21).

| Control | Examples (MCMC) | Fisher |
| --- | ---: | ---: |
| CosmoLike `accuracyboost` | 1 | 2 |
| CosmoLike `integration_accuracy` (shear / 3×2pt) | 0 / 1 | 1 / 2 |
| CosmoLike `nonlimber_accuracyboost` (shear / 3×2pt) | 1 / 4 | 1 / 4 |
| CAMB `AccuracyBoost` | 1.05 | 2 |
| CAMB `k_per_logint` | 10 | 50 |
| Non-Limber early exit (`nonlimber_tolerance_gg`, `nonlimber_tolerance_gs`) | 0.002, 0.01 | off (0, 0) |

**How it differs from the examples.** The Fisher setting raises the
CosmoLike and CAMB settings together and turns the non-Limber early
exits off for every derivative (Table 20; the section
[non-Limber early-exit checks](#nonlimber_tolerance)); the shared test
units README of Cosmolike Core, section "Checking a Fisher figure of
merit", explains the targets, the noise model and the selection rule.

The first row of the ladder, the full Fisher baseline, uses the MCMC
settings for CosmoLike and CAMB. Galaxy–shear uses FKEM up to cap 225, and galaxy clustering
uses SVD rank 2 up to cap 4000. All local integration multipliers stay
at 1. The radial boost stays at 1 for shear and 4 for 3×2pt.
[FoM driver](../check_fom_convergence.py) · [Non-Limber checks](#nonlimber_tolerance)

### FoM changes along the ladder <a name="fom_ladder_results"></a>

In Table 21, the CAMB column gives `AccuracyBoost` / `k_per_logint`. The last two
columns give the largest absolute estimated FoM change relative to the
previous row, over the three parameter pairs.

The integration levels are listed as shear / 3×2pt. The local radial
multiplier stays at 1 for shear and 4 for 3×2pt. The joint rows keep
SVD rank 2 and cap 4000 for clustering, FKEM cap 225 for galaxy–shear,
and zero for both early-exit tolerances.

**Table 21.** The ladder of the Fisher settings: the largest absolute estimated FoM change from the previous row, over the three parameter pairs.

| Native global boost | Integration level | CAMB | Shear, largest FoM change | 3×2pt, largest FoM change |
|---:|---:|---:|---:|---:|
| 1 | 0 / 1 | 1.05 / 10 | – | – |
| **2** | **1 / 2** | **2 / 50** | **1.2%** | **2.8%** |
| 3 | 2 / 3 | 3 / 75 | 0.011% | 0.095% |
| 4 | 3 / 4 | 4 / 100 | 0.0025% | 0.0077% |

[Shear estimates
and settings](../fisher_reference/fom_accuracy.tsv) · [3×2pt estimates and
settings](../fisher_reference/3x2pt/fom_accuracy.tsv).

### Running the FoM checks <a name="fom_running"></a>

Run Steps :one:, :three: and :four: of the shared test units README of
Cosmolike Core, section "Running the FoM checks", with
`COCOA_PROJECT=roman_kl`. This project has no
`test_fisher_noise.py`, so its Step :two: does not apply.

The [forecast notebook](../../EXAMPLE_EVALUATE1.ipynb) evaluates the
27-parameter cosmic-shear case, with dark-energy columns in the
physical $`w_0,w_a`$. The 3×2pt command runs the 37-parameter joint
forecast, whose sampled dark-energy coordinates are $`w_0,w_0+w_a`$.

## Appendices about the terms and the run <a name="appendix_run"></a><a name="appendix"></a>

### :interrobang: FAQ: What do the survey terms mean? <a name="terms"></a>

- **Tomographic bins**: the galaxies split into redshift bins, ten
  source bins (whose shears are measured) and ten lens bins (whose
  positions are counted).
- **Probes**: the angular power spectra of the data vector, each in 20
  multipole bands (band powers). $`C_\ell^{ss}`$ (cosmic shear, here
  from kinematic lensing, which measures the shear of a source galaxy
  with its rotation as well as its shape) correlates the shears of
  source galaxies in two source bins;
  $`C_\ell^{gs}`$ (galaxy–shear, or galaxy–galaxy lensing) correlates
  lens galaxy positions with source galaxy shapes; $`C_\ell^{gg}`$
  (galaxy clustering) correlates the positions of lens galaxies.
- **Cosmic shear, 2×2pt, 3×2pt**: the likelihoods. Cosmic shear uses
  $`C_\ell^{ss}`$; 2×2pt uses $`C_\ell^{gs}`$ and $`C_\ell^{gg}`$; 3×2pt uses
  all three.
- **IA parameters**: the NLA amplitude and redshift index are
  `ROMAN_KL_A1_1` and `ROMAN_KL_A1_2`; TATT adds the tidal-torquing
  amplitude `ROMAN_KL_A2_1`, its index `ROMAN_KL_A2_2` and the density
  weighting `ROMAN_KL_BTA_1`.
- **Clustering projection**: galaxy clustering uses the low-rank SVD
  engine, which approximates the galaxy power spectrum by a few
  separable terms (its rank) and projects each term exactly; the
  section [The non-Limber checks](#nonlimber_checks) compares it with
  FKEM.

The shared test units README of Cosmolike Core, FAQ "What do the terms
of the data-vector guides mean?", defines the other terms of this
guide: IA, NLA and TATT; Limber, non-Limber and FKEM; `lmax_nonlimber`
and the early exits; EE2, HMCode2020, FAST-PT, CFASTPT and EMUL2;
$`\Delta\chi^2`$; the MCMC and
postprocessing settings; the fiducial, focused, broad and held points;
w0waCDM and CPL; and the FoM.

### :interrobang: FAQ: How do I run the tests on a cluster? <a name="hpc_mpi_accuracy"></a><a name="memory_estimate"></a>

[run_uofa.sbatch](run_uofa.sbatch) is an example SLURM script for the
University of Arizona (UofA) cluster: one exclusive node with all available memory
for 18 hours. Each socket runs 5 MPI ranks with 9 OpenMP threads each
for the steps that scale (90 cores total). The Fourier cap scan uses its own
6-rank, 15-thread layout.
Its `#SBATCH` lines pin the example UofA partition, qos and account; pass
other values as `sbatch` options when the cluster needs them.

To use a 6-rank, 15-thread fallback on one node, override all four Slurm
flags together. From `Cocoa/`:

```bash
sbatch --ntasks=6 --ntasks-per-node=6 --ntasks-per-socket=3 --cpus-per-task=15 \
  projects/roman_kl/tests/data_vector/run_uofa.sbatch --with-fisher
```

On resume, the saved survey cache and thread checks must match the active
survey thread count. Before applying the selected settings, a changed
count repeats the checks, paired timings and scores. Once applying the
settings has started, resume with the original layout or start a new run.

For a batch job, follow the shared test units README of Cosmolike Core,
FAQ "How do I run the data-vector tests on a cluster?", with
`COCOA_PROJECT=roman_kl`: it covers the memory estimate, the results
and resuming a run. For this project's interactive layout, use the steps
below.

**On an interactive node:**

**Step :one:**: Allocate one node with the same layout.

```bash
salloc --nodes=1 --ntasks=10 --ntasks-per-node=10 --ntasks-per-socket=5 \
  --cpus-per-task=9 --exclusive --mem=0 --time=18:00:00 \
  --exclude=r5u07n1,r5u08n1,r5u19n1,r5u20n1,r5u24n1
```

**Step :two:**: Set ten MPI ranks, 9 OpenMP threads per rank and one
BLAS thread.

```bash
export COCOA_RANKS=10 OMP_NUM_THREADS=9 OMP_DYNAMIC=FALSE \
  OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
  OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1
```

**Step :three:**: Start the run from `Cocoa/`.

```bash
source projects/roman_kl/tests/data_vector/run_end_to_end.sh --with-fisher
```

## Appendices about the stored inputs <a name="appendix_inputs"></a>

### :interrobang: FAQ: What does this project's snapshot hold? <a name="frozen_copy"></a>

The shared test units README of Cosmolike Core, FAQ "What does a
frozen reference contain?", lists the files of a snapshot. The Roman KL
snapshot holds exactly those files; its `nmodels_*.npz` files hold the
[50 prior and 25 focused points](#nmodels_check). Its TATT shear and
joint variants evaluate against `frozen/data/tatt_roman_kl_shear.dataset`
and `frozen/data/tatt_roman_kl_3x2.dataset`. The
Cosmolike Core README, section "Frozen references and the race check",
describes how the snapshot is protected.
