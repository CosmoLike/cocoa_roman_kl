# Data-vector and likelihood tests

[View all saved plots](FIGURES.md).

The tests compare against a saved snapshot of the project, the folder
`frozen/`. In this guide, "frozen" means "stored in that snapshot". The
snapshot and its checksum list `manifest_sha256.json` are in the parent
`tests/` directory. "Native" means the CosmoLike C library, as opposed
to CAMB and the Python wrappers.

The tests check three things:

- the Roman kinematic-lensing likelihood (cosmic shear, galaxy–shear
  and galaxy clustering as Fourier band powers) reads its inputs
  correctly;
- a change of a parameter or a setting updates the prediction;
- the numerical settings are accurate enough for the data vector.

In this guide, "joint 3×2pt" combines cosmic shear, galaxy–shear
and galaxy clustering in one data vector. Joint draws vary the sampled
cosmology and nuisance parameters together, retaining their correlations.

Separate comparisons test the hybrid emulator pipeline against CAMB.
In this pipeline, called EMUL2, neural-network emulators replace CAMB
and CosmoLike still computes the projections.

The tests measure numerical accuracy with the prediction distance:

```math
\Delta\chi^2 = \delta d^{\mathsf T} C^{-1} \delta d .
```

Here $`\delta d`$ is the tested prediction minus the reference
prediction, on the data rows that the scale-cut mask keeps. $`C`$ is
the measurement covariance. A numerical setting passes when
$`\Delta\chi^2 < 0.2`$ at every tested point.

The frozen-reference checks also catch race conditions. A race
condition is a bug in which several evaluations in a row corrupt a
later result. The cause is leftover internal state or OpenMP threads
that write to the same memory.

Some checks are advisory: they report their distances and have no pass
limit. The advisory checks are the accuracy checks of
`test_accuracy.py`, the E1–E4 emulator checks and the E5
hybrid-emulator comparison. Every other check asserts its stated
condition.

The CosmoLike core describes how each shared check works, in
its README, section "The shared data-vector checks".
This guide records what Roman KL runs and what it measured.

The appendix section [FAQ: What do the terms of this guide mean?](#terms) defines the terms this guide uses.

# Table of contents

1. [Running the tests](#run_tests)
    1. [End-to-end run](#end_to_end)
    2. [Numerical selections](#numerical_selections)
    3. [FAQ: How do I run the tests on a cluster?](#hpc_mpi_accuracy)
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
    5. [Plot a saved comparison](#emulator_plot)
    6. [Regenerating the saved reference](#fisher_reference_regeneration)
4. [FoM convergence](#fom-convergence)
    1. [FoM changes along the ladder](#fom_ladder_results)
    2. [What the FoM measures](#fom_definition)
    3. [Why one full Fisher calculation is enough](#fom_noise_model)
    4. [Quick screen](#fom_quick_screen)
    5. [Running the FoM checks](#fom_running)
5. [Appendix](#appendix)
    1. [FAQ: What do the terms of this guide mean?](#terms)
    2. [FAQ: How do I run the tests on a cluster?](#hpc_mpi_accuracy)
    3. [FAQ: What does this project's snapshot hold?](#frozen_copy)
    4. [FAQ: How can maintainers refresh the snapshot?](#refreeze)

## Running the tests <a name="run_tests"></a>

Every output of the tests goes below the project's `chains/` folder,
`projects/roman_kl/chains/`, which the repository does not track. This
guide writes output paths from `chains/` on, for example
`chains/native_integration/`; commands keep the full path, because they
run from `Cocoa/`.

Use Bash in the main `cocoa/Cocoa/` directory with the Cocoa Conda
environment activated.

**Step :one:**: Load Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:**: Set four OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :three:**: Run the data-vector tests.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector
```

With four threads, pytest skips the [eight-thread integration timing
comparison](#native_integration_running). The standalone commands below
use the same setup unless they give another thread count. The pytest
options do the following:

- `-s`: show the diagnostics that a check prints;
- `-v`: print the name and status of each test.

Some checks run in a child process. The parent test checks the exit
status and the assertions. An error message from the C library alone
proves nothing.

**Step :four:** (optional): Run only the unittest classes. The pytest
command above also runs the standalone and parameterized tests.

```bash
python -m unittest discover -s projects/roman_kl/tests/data_vector -v
```

### Run the end-to-end tests <a name="end_to_end"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads per MPI rank, two MPI ranks and
one BLAS thread. `COCOA_RANKS` is the number of MPI processes of the
steps that scale; without it, the run uses `SLURM_NTASKS` in a Slurm
allocation or two ranks outside Slurm.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 COCOA_RANKS=2 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 COCOA_RANKS=2 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Check the scripts and the survey inputs without running
the accuracy scans ([check_end_to_end.sh](check_end_to_end.sh)).

```bash
source projects/roman_kl/tests/data_vector/check_end_to_end.sh
```

**Step :three:**: Run the numerical checks, the frozen regression and the
hybrid-emulator comparison with the [end-to-end script](run_end_to_end.sh).
Run one of these alternatives.

With the saved Fisher inputs, without the FoM screens:

```bash
source projects/roman_kl/tests/data_vector/run_end_to_end.sh
```

With the Fisher summaries recomputed and the FoM convergence checks
(`--with-fisher`):

```bash
source projects/roman_kl/tests/data_vector/run_end_to_end.sh --with-fisher
```
The [covariance tests](../covariance/README.md) have a separate runner.
They hold the data-vector derivatives fixed and vary the covariance.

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

**Which points set the accuracy?** Each probe uses 25 focused points and
25 broad points. The focused draws vary cosmology and nuisance parameters
near the Fisher center. The broad draws range across the prior. The prior
cuts apply to both sets. A 2×2pt diagnostic uses the 3×2pt controls and
its own masked data vector. No separate 2×2pt Fisher calculation is needed.

When a matching Fisher matrix is unavailable, `points.json` identifies the
source of the proposal, any shift of its center and the nuisance parameters
drawn from their priors. Its contours then describe how the points were
chosen. They do not measure the forecast of a different likelihood.

**How are the settings compared?** For a prediction difference $`\delta d`$
and the inverse covariance $`P`$ on the retained rows, the test computes
$`\Delta\chi^2=\delta d^\mathsf{T}P\delta d`$. A focused point passes
when the result is strictly below 0.2. The [numerical runner](run_numerical_accuracy.sh)
keeps the same points across trials and gathers them in their original order.

**Table 1.** What each comparison of the numerical selections changes, and the record that holds its result.

| Question | What changes | Where to read the result |
| --- | --- | --- |
| Which observable is sensitive to integration? | One local multiplier changes at a time. Other blocks must keep their original predictions in the block check. | `blocks.json` and `grid_selection.json` |
| Is Limber accurate enough? | Compare Limber with a low-multipole non-Limber calculation for galaxy clustering and galaxy–shear where present. The cluster cases also test cluster clustering and cluster–galaxy clustering separately. Only galaxy clustering uses the SVD comparison. | `projection_checks.json` |
| Is the target accurate enough? | Compare the reference prediction with a second, more finely sampled prediction at the same physical point. This measures how much the target itself moved. | `distances.json`, `reference_to_finer` |
| Is the MCMC setting accurate enough? | Compare each candidate with the more finely sampled prediction. Report focused and broad errors separately. | `results.json` and `accuracy.png` |
| What does the improvement cost? | Pair the baseline and candidate on the same MPI rank for each timing point. Measure CosmoLike and CAMB separately. | `table1_paired.md` in the run's `tests/data_vector/survey_accuracy/` folder |

The grid test reuses CAMB predictions when only the native calculation
changes. It measures the ordinary and doubled resolutions against ×4 and
×8. The two reference predictions must also agree. The full-setting
comparison checks the combined choices. It measures paired costs after
warm-up on ten changing points per configuration. A higher setting must
improve the focused or broad median by at least 0.1 and cost less than 10%
extra or less than 0.01 s extra in each component to replace a passing base.
Broad errors guide the postprocessing setting used to reweight chains.

For a w₀wₐ MCMC example, the first candidate uses the matching ΛCDM
selection. The separate native postprocessing calculation keeps the CAMB
options fixed. It records the wavenumber range that CosmoLike requests
from CAMB, since changing a native control can extend that range.
The combined postprocessing calculation checks both sets of controls
against the same more finely sampled prediction. See
`native_postprocessing.json` and `combined_postprocessing.json`.

The [N-random-models check](run_nmodels.sh) uses 25 focused and 50 broad
points. The [quadratic-bias comparison](run_bias_study.sh) checks the
clustering approximation separately. The additional quadratic-bias coordinates come from their own uniform priors. The focused region applies to the original survey coordinates.

### How the run works <a name="how-the-run-works"></a>

**Before the run.** [check_end_to_end.sh](check_end_to_end.sh) checks
that the scripts parse and answer `--help`, runs the steps that have a
no-model mode and redraws the committed records. It prints the number
of failed checks.

**Settings.** `COCOA_RANKS`, `OMP_NUM_THREADS`, `COCOA_RUN_NAME` and
`LAST_STAGE`; the header of [run_end_to_end.sh](run_end_to_end.sh)
explains them and the options.

**Resuming a run.** The runner prints the run folder under
`chains/data_vector_tests/`; `--resume RUN_FOLDER` runs its
unfinished steps in order. The worker preflight check runs at every start, since a
resume can sit on a new allocation. To rerun a finished step:

1. Set its `1` to `0` in `progress.txt`, or delete its lines.
2. If the step crashed, delete the output folder it left.
3. Source `run_end_to_end.sh --resume RUN_FOLDER` again (with
   `--with-fisher` when the run uses it).

**When the run stops.**

- A failed setup step (one whose output later steps read, such as the
  run's yaml copies) stops the run.
- A failed test is recorded in `summary.txt`; the run continues.

**What the run writes.** Everything goes into the run folder. The
numerical records sit under its `tests/data_vector/survey_accuracy/<probe>/`;
the paired timing files belong to the run and are never read from
another run.

**Table 2.** The bookkeeping files of a run folder.

| File | What it holds |
| --- | --- |
| `summary.txt` | the commits of each start, then one line per step: stage, name, status, seconds |
| `progress.txt` | `<step> 1` (finished) or `<step> 0` lines; the last line of a step is its state |
| `logs/<step>.log` | the output of each step |

**Notes.** The scripts read the yaml copies and records from the run
folder, never from the repository: `git status` stays clean after the
run. Selections change only the run's yaml copies;
`recommended_settings.tsv` lists the differences from the baseline, and
[publication](publish_run.sh) is a separate developer step after
reviewing a finished run. Never start two runs of the same project at
the same time. The SLURM log file name contains the job ID.

## The tests <a name="the_tests"></a>

The frozen examples cover cosmic shear, galaxy clustering and
galaxy–shear correlations. The ten source bins give 55 shear pairs, and
each pair has 20 band powers, so the shear example has 1,100 entries.
The full example adds 45 galaxy–shear pairs and ten clustering pairs,
for 2,200 entries.

Each standard configuration has four tests: the frozen-reference drift
check and the race-condition check, each with NLA and with TATT
(mechanism: the CosmoLike core README, section "Frozen references and the race check").
NLA (nonlinear alignment) and TATT (tidal alignment and tidal torquing)
are the two intrinsic-alignment models. The TATT variants set the
parameters of Table 3.

**Table 3.** The settings of the TATT variants.

| Setting | Value |
| --- | ---: |
| `IA_model` | 1 |
| `ROMAN_KL_A2_1` | 0.05 |
| `ROMAN_KL_BTA_1` | 0.05 |
| `ROMAN_KL_A2_2` | -1.51541 |

The frozen data and reference values are the inputs of the regression and numerical checks:

```mermaid
flowchart TD
  A["generate_frozen_reference.py"] --> B["frozen/: configurations, data, reference fit chi-squared"]
  B --> C["Regression: frozen fit and repeatability"]
  B --> D["Numerical: accuracy, power-model and emulator comparisons"]
```

Each test file groups related calculations. Table 4 lists the configurations and test numbers.

**Table 4.** The pytest numbers of the regression, FAST-PT and EE2 tests, per configuration.

| file | data | configuration | tests |
|---|---|---|---|
| `test_examples.py` | Roman KL | cosmic shear | 1-4 |
| `test_examples.py` | Roman KL | 3×2pt | 5-8 |
| `test_examples.py` | Roman KL | 2×2pt | 11-14 |
| `test_matter_power.py` | Roman KL | CFASTPT versus FASTPT sweep | 15-17 |
| `test_matter_power.py` | Roman KL | EE2 race condition | 18 |

Table 5 says what each file does.

**Table 5.** What each test file does.

| File | What it does |
| --- | --- |
| [test_examples.py](test_examples.py) | Evaluate the frozen cosmic-shear, 3×2pt and 2×2pt configurations and compare $`\chi^2`$ with the frozen references; repeat the fiducial after other points (race-condition check). |
| [test_accuracy.py](test_accuracy.py) | Compare the default numerical settings with refined settings and score each difference with $`\Delta\chi^2`$; check the accepted range of `integration_accuracy`. |
| [test_matter_power.py](test_matter_power.py) | Compare the C and Python perturbation (FAST-PT) calculations. |
| [test_matter_power.py](test_matter_power.py) | Compare HMCode2020 with EuclidEmulator2 and repeat the EE2 fiducial after other points (race-condition check). |
| [test_matter_power.py](test_matter_power.py) | Compare the baryonic-feedback routes with refined settings and with their frozen predictions. |
| [test_nonlimber.py](test_nonlimber.py) | Split the shear and galaxy–shear spectra at a wavenumber cut and check the retained multipole bands. |
| [test_nonlimber.py](test_nonlimber.py) | Change the angular projection of galaxy–galaxy lensing and measure the prediction difference. |
| [test_nonlimber.py](test_nonlimber.py) | Change the angular projection of galaxy clustering and measure the prediction difference. |
| [test_nonlimber.py](test_nonlimber.py) | Change the non-Limber early-exit tolerance and compare predictions and derivative noise. |
| [test_nonlimber_endpoint.py](test_nonlimber_endpoint.py) | Move the end of the non-Limber radial grid and compare with a fresh process. |
| [test_photoz_conventions.py](test_photoz_conventions.py) | Change the interpolation or the z-column reading of the redshift distributions and measure the prediction difference. |
| [test_nz_cache_roundtrip.py](test_nz_cache_roundtrip.py) | Change how the redshift tables are read and reconstructed; check that restoring the settings restores every value. |
| [test_cache_consistency.py](test_cache_consistency.py) | Walk the sector ladder forward and in reverse and require the same final vector. |
| [test_cache_consistency.py](test_cache_consistency.py) | Change initialized native settings and compare with a fresh process at the same settings. |
| [test_emul2.py](test_emul2.py) | Check the EMUL2 providers of the examples and run the E1–E5 emulator comparisons. |

The checks fall into three groups:

- input and state-update checks catch implementation errors;
- numerical convergence checks test whether a calculation meets the
  $`\Delta\chi^2 < 0.2`$ target;
- comparisons between different physical models, such as HMCode2020
  against EuclidEmulator2, report the differences and do not require
  agreement within the numerical tolerance.


**Step :one:**: Run the twelve frozen regression tests for cosmic shear,
2×2pt and 3×2pt.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_examples.py
```

The output shows two comparisons for each test:

- the frozen fit χ² and the fit χ² of this run at the same parameters,
  with an allowed drift $`\lvert\Delta\chi^2\rvert < 0.2`$;
- the fit χ² of the fiducial evaluated on its own and after nine other
  points, with an allowed drift $`\lvert\Delta\chi^2\rvert < 10^{-4}`$.

A failure of the second comparison means that the result depends on the
order of the evaluations.

### CAMB settings of the checks <a name="camb_baseline"></a>

These checks use the CAMB settings of the examples
(`EXAMPLE_EVALUATE1.yaml` for cosmic shear, `EXAMPLE_EVALUATE2.yaml`
for 3×2pt), listed in Table 6 as the MCMC settings:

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

**Table 6.** The CAMB settings of the examples (the MCMC settings).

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

CFASTPT is the C implementation of FAST-PT. FAST-PT is the code that
computes the one-loop perturbation-theory tables of TATT and of
nonlinear galaxy bias. FASTPT is the Python implementation.
The shared checks (the CosmoLike core README, section "The CFASTPT vs FAST-PT sweep")
describe the sweep, the zero-baseline construction and the `--high`
and `--mask` options.

Test 15 runs the sweep on cosmic shear, test 16 on the 3×2pt likelihood
and test 17 on the 2×2pt likelihood. In test 16, the frozen
configuration fixes the one-loop bias amplitudes (`ROMAN_KL_B2_*`) at zero.
The sweep therefore scores only the intrinsic-alignment tables, on the larger
data vector. In test 17, the sweep scores the TATT tables through
galaxy–galaxy lensing alone.

#### Accuracy of the FAST-PT grids <a name="fastpt_minimum"></a>

The saved comparison keeps the projection settings fixed and varies
the TATT parameters over 30 points shared by both implementations. Each
entry of Table 7 is the largest prediction distance from CFASTPT
over those points, with the frozen mask, at the MCMC CAMB and CosmoLike
settings. The refined calculation doubles the two grid boosts of the
Python FAST-PT calculation from 1 to 2: `accuracyboost`, the density of
its output table, and `internal_accuracyboost`, the density of its
convolution grid.

**Table 7.** Largest distance from CFASTPT over the 30 TATT points, at the MCMC CAMB and CosmoLike settings, with the default and the refined FAST-PT grids.

| Probe | Default FAST-PT grids, max Δχ² | Refined FAST-PT grids, max Δχ² |
| --- | ---: | ---: |
| Cosmic shear | 0.19 | 0.18 |
| 3×2pt | 0.18 | 0.17 |
| 2×2pt | 1.2×10⁻⁵ | 1.1×10⁻⁵ |

[Saved 30-point distances at both CAMB and CosmoLike settings](figures/fastpt_grid_comparison.json)

![CFASTPT versus the default and refined FAST-PT grids at 30 TATT points, under the MCMC and raised numerical settings](figures/fastpt_grid_comparison.png)

Table 7 lists the largest distance at the MCMC settings; the
figure shows both the MCMC and the raised numerical settings. Every
recorded distance is below the 0.2 accuracy threshold. The
default cosmic-shear maximum is close to it at 0.194. Raising CAMB
and CosmoLike settings lowers that maximum to 0.077, and refining the
FAST-PT grid lowers it further to 0.051. Values printed as zero are
shown at $`5\times10^{-7}`$ in the figure.

**Step :one:**: Compare the two implementations at the default CAMB and CosmoLike settings.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_matter_power.py \
  -k "TestCfastptVsFastptSweep"
```

**Step :two:**: Repeat the comparison with the higher accuracy settings.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_matter_power.py \
  -k "TestCfastptVsFastptSweep" --high=1
```

**Step :three:**: Redraw the saved comparison.

```bash
python external_modules/code/cosmolike_core/shared_test_units/plot_fastpt_sweep.py \
  projects/roman_kl/tests/data_vector/figures/fastpt_grid_comparison.json \
  projects/roman_kl/tests/data_vector/figures/fastpt_grid_comparison.png
```

### HMCode2020 and EuclidEmulator2 <a name="halofit_ee2"></a>

**Mechanism.** Test NL1 predicts cosmic shear and test NL2 predicts the
full 3×2pt data vector, at the same ten cosmologies. At each point,
three calculations of the nonlinear matter power (Table 8)
use the same linear CAMB power, intrinsic alignments, redshift
distributions and scale cuts.

**Table 8.** The three nonlinear prescriptions of the comparison.

| Nonlinear prescription | Matter power used in the prediction |
| --- | --- |
| EuclidEmulator2 (EE2) | Linear CAMB power times EE2's gravity-only boost at $`z<10`$. At $`z\geq10`$ the reference uses gravity-only HMCode2020. |
| HMCode2020 | CAMB with `halofit_version: mead2020` at every redshift. |
| HMCode2020 with feedback | CAMB with `halofit_version: mead2020_feedback` and $`\log_{10}(T_{\rm AGN}/{\rm K})=7.7`$. |

For either HMCode prediction, define $`\delta m=m_{\rm HMCode}-m_{\rm EE2}`$.
The distance $`\Delta\chi^2=\delta m^T C^{-1}\delta m`$ uses the survey
precision (the inverse covariance) for the selected mask. The feedback
comparison includes two effects: the change of gravity-only
prescription and the response to feedback.

These are differences between physical models. The checks require
finite, nonnegative distances. They also check that turning feedback on
changes the predicted data vector. The median and range in
Table 9 run over the ten cosmologies, with the frozen survey mask.

**Table 9.** Distance of each HMCode2020 prediction from the EE2 prediction over the ten cosmologies, with the frozen survey mask: median and range.

| Probe | Gravity-only HMCode2020 Δχ², median (range) | HMCode2020 with feedback Δχ², median (range) |
| --- | ---: | ---: |
| Cosmic shear | 2×10² (3.3–510) | 2.8×10³ (6.6×10²–4.4×10³) |
| 3×2pt | 8×10² (96–3300) | 8.2×10³ (2.8×10³–1.6×10⁴) |

![Distances from the EuclidEmulator2 prediction across ten cosmologies](figures/hmcode2020_vs_ee2.png)

[Cosmic shear values](figures/nonlinear_example1.txt) ·
[3×2pt values](figures/nonlinear_example2.txt)

**Step :one:**: From the activated `Cocoa/` directory, run both probes with
the frozen survey mask.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_matter_power.py \
  -k TestHalofitVsEE2
```

The two files in `chains/nonlinear_comparison/frozen/`
store $`\Omega_m`$, $`n_s`$, $`10^9 A_s`$ and both distances for each
cosmology. The option `--mask=ones` repeats the check with every
data-vector element and writes a separate pair of tables under `ones/`.

**Step :two:**: Redraw the prediction distances from the two saved tables.

```bash
python projects/roman_kl/tests/data_vector/test_matter_power.py \
  --redraw projects/roman_kl/tests/data_vector/figures
```

### The EE2 modification tests <a name="ee2_tests"></a>

Mechanism: the CosmoLike core README, section "The EE2 modification
tests". EE2 multiplies the linear matter power by a nonlinear boost.
Cocoa runs a modified EuclidEmulator2 build. The original code:

- rebuilt the emulator at every call;
- ran its interpolation loops serially;
- could not hold the 111 redshifts the likelihood requests in its fixed
  101-redshift buffer;
- leaked memory.

The Cocoa build constructs the emulator once, caches its data,
evaluates in parallel with no shared mutable interpolation state, and
interpolates bilinearly instead of bicubically. The change of
interpolation is why the test measures the agreement in the final shear
prediction. The README of the modified build,
`external_modules/code/euclidemu2/README.md`, section "Cocoa
modifications to EuclidEmulator2", has the details. The modified build
keeps its C++ implementation in `src/emulator.cxx` and its Python
interface in `src/euclidemu2.pyx`, under `external_modules/code/euclidemu2/`.

**Step :one:**: Run the repeatability check.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_matter_power.py::TestEE2Race
```

The check evaluates the fiducial on its own and again after nine other
evaluations. The two fit χ² values agree to eight printed decimals. The
matched comparison below prints the ten shear prediction distances to
the original EE2 build and their maximum (measured
$`\Delta\chi^2 = 1.1\times10^{-4}`$, limit 0.2).

Cocoa returned identical boost arrays at 1, 4 and 8 OpenMP threads.
On the likelihood's grid of 111 redshifts by 1,500 wavenumbers, the largest difference from the original boost was 0.58%. In
the figure, the color gives the shear prediction distance Δχ², computed
after the projection with the survey covariance.

![Ten shear comparisons against the original EE2 across matter density and primordial amplitude](figures/ee2_modifications/ee2_modifications.png)

**Step :two:**: Repeat the matched comparison in a new directory.

```bash
python projects/roman_kl/tests/data_vector/test_matter_power.py \
  --ee2-benchmark /tmp/roman_kl_ee2
```

**Step :three:**: Redraw without evaluating cosmologies, from the saved
vectors and timing record of Step :two:.

```bash
python projects/roman_kl/tests/data_vector/test_matter_power.py --redraw-ee2 /tmp/roman_kl_ee2
```

[Measured grids and revisions](figures/ee2_modifications/ee2_timing.json) ·
[Shear vectors and precision](figures/ee2_modifications/ee2_predictions.npz)

### Frozen emulator checks (`test_emul2.py`, E1–E4) <a name="advisory_checks"></a>

At the frozen NLA fiducials, E1 (cosmic shear) and E3 (3×2pt) compare
the EMUL2 likelihood score, the fit χ², with its frozen value. E2 and E4
evaluate the same point on its own and again after nine other
evaluations, with the configured OpenMP threads. They compare the two
scores.

**Step :one:**: From the activated `Cocoa/` directory, run the four
checks.

```bash
python -m pytest -s -v \
  projects/roman_kl/tests/data_vector/test_emul2.py::TestEmul2Advisory
```

**Read a frozen-score result.** The shear check printed:

```text
  chi2 (this run)     = 0.127495
  frozen reference    = 0.127495
  |delta chi2|        = 0.000000   (limit: < 0.2)
  -> OK
```

The absolute drift of the score must be below 0.2. If the check
fails, inspect these items before you replace any reference:

- the frozen input;
- the [reference score](../frozen/reference_chi2.json);
- the installed emulator weights;
- the likelihood settings.

**Read a repeatability result.** For the same shear model:

```text
  fresh-model chi2    = 0.12749476
  10th of 10 in a row = 0.12749476
  |delta chi2|        = 0.00000000   (consistent)
```

The two scores must agree within $`10^{-4}`$. If they do not, rerun the
reported pytest node (the `file::class::method` name of the test) with
the same thread settings. Then inspect the cached state that the
parameter changes in between leave behind. This check compares scores
at one thread setting. [E5](#hybrid-emulator-accuracy-test) answers a
different question: it compares the **EMUL2 and CAMB prediction
vectors** at the same cosmology and nuisance parameters, with the full
survey precision.

**Check the configured providers.** The providers are the Cobaya theory
blocks that supply each quantity. Run the six EMUL2 Evaluate and MCMC
configurations, before and after requesting $`\sigma_8`$.

**Step :two:**: Run the provider checks.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_emul2.py -k test_emul2_runtime_providers
```

### Scale-cut diagnostics (`test_nonlimber.py`) <a name="scale_cut_diagnostics"></a>

**Which matter-power scales contribute to shear and galaxy–shear?**
Roman KL measures Fourier band powers. The UV-fraction cut splits each
shear or galaxy–shear spectrum at $`k_{\rm max}/D(z)`$ into a
low-wavenumber part (IR) and a high-wavenumber part (UV). Here
$`D(z)`$ is the linear growth factor normalized at zero redshift. The
cut projects both parts into multipole bands.

For each redshift pair, the cut keeps consecutive bands from low
multipoles up, until the UV fraction reaches 5%. The fraction is
$`|C_{\rm UV}|/(|C_{\rm IR}|+|C_{\rm UV}|)`$. These diagnostics
describe the sensitivity of a measurement. Running them removes no
survey bins.

**Step :one:**: Run the four Fourier checks.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_nonlimber.py::TestSsGsScaleCut
```

- `test_shear`, `test_ggl_limber` and `test_ggl_fkem` check three
  things:
  - the low- and high-wavenumber spectra add up to the unfiltered
    spectrum;
  - a tighter cut keeps a subset of the bands of a looser cut;
  - the original data vector returns bit for bit.
- `test_shear_limber_reference` compares the low-wavenumber shear signal
  with an independent Limber integral.

**Step :two:**: Evaluate the three projected grids of cuts and save the
figure, with array files next to it.

```bash
python projects/roman_kl/tests/data_vector/test_nonlimber.py \
  --plot-scale-cuts /tmp/roman_kl_fourier_cuts
```

**Step :three:**: Redraw from the published arrays without evaluating a
model.

```bash
python projects/roman_kl/tests/data_vector/test_nonlimber.py \
  --redraw-scale-cuts projects/roman_kl/tests/data_vector/figures/fourier_scale_cuts
```

![Highest retained Fourier band across shear and galaxy–shear redshift pairs at each scale cut](figures/fourier_scale_cuts/fourier_scale_cuts.png)

Each step of the curve gives the highest kept band center among the 20
Fourier bands. Zero means that no band is kept. The line marks the
median over redshift pairs, and the shading spans their full range. The
last cut, at $`50\,h\,\mathrm{Mpc}^{-1}`$, is tested separately and
saved in the arrays. Both plotting commands also write a PDF. [Shear grid](figures/fourier_scale_cuts/fourier_ss.npz) ·
[Galaxy–shear Limber grid](figures/fourier_scale_cuts/fourier_gs_limber.npz) ·
[Galaxy–shear FKEM grid](figures/fourier_scale_cuts/fourier_gs_fkem.npz).


### Native integration accuracy (`test_accuracy.py`) <a name="native_integration_accuracy"></a>

**Mechanism** (the CosmoLike core README, section "Accuracy checks").
**How the three checks build on one another**

1. Choose the MCMC settings of the line-of-sight integration on the
   focused draws of cosmology and nuisance parameters.
2. Carry those settings into the [fiducial accuracy checks](#accuracy_checks),
   which change the CAMB and native grids one control at a time and then
   all together.
3. [Test the accepted settings at 75 saved points](#nmodels_check), which
   measures the combined error away from the fiducial.

Focused draws are random points inside the region allowed by the Fisher
forecast; broad draws cover the whole prior.

At each point, the check raises only the number of integration nodes.
It keeps CAMB, the input power, the physical parameters and the survey
precision fixed. The focused points set the accuracy needed for MCMC.
The points in the tails of the prior guide the settings for
postprocessing, which reweights a finished chain with another
likelihood setting.

To change a setting, update the likelihood class, the example
overrides that apply and the matching saved test configuration. The diagnostic does not copy a refined setting into the
MCMC YAMLs.

`integration_accuracy` sets the global integration level. Each
$`C_\ell`$ is a weighted sum of its integrand at fixed Gauss–Legendre
nodes in comoving distance. Raising the level increases the number of
nodes in every radial integral. Table 10 gives the node counts at
level 0.

**Table 10.** The number of integration nodes of each observable at
`integration_accuracy: 0`.

| Observable | Nodes at level 0 |
| --- | ---: |
| Cosmic shear | 96 |
| Galaxy–galaxy lensing | 64 |
| Galaxy clustering | 128 |

On top of the global level, three keys multiply the node count of a
single observable (Table 11).

**Table 11.** The integration keys of the native check, with their MCMC and reference values.

| Observable | Key | MCMC setting | Reference |
| --- | --- | ---: | ---: |
| **All integrations** | `integration_accuracy` | **0 / 1** | **7** |
| Cosmic shear $`C_\ell^{ss}`$ | `integration_accuracy_ss` | 1 | 2 |
| Galaxy–galaxy lensing $`C_\ell^{gs}`$ | `integration_accuracy_gs` | 1 | 2 |
| Galaxy clustering $`C_\ell^{gg}`$ | `integration_accuracy_gg` | 1 | 2 |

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

A local multiplier raises the node count for shear, galaxy–shear or
clustering and leaves the other integrals at their MCMC settings. The
measured distances at the demanding points identify candidates for
postprocessing (reweighting a finished chain with another likelihood
setting). A failure in the broad prior alone does not show that the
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

In the upper panel, each marker is the **largest error among the ten
selected broad-prior stress points**. The error is relative to level 7
with local multipliers of 2. A marker above the dashed $`\Delta\chi^2=0.2`$ line
means that at least one point fails, not that every point fails. These
stress points are separate from the focused MCMC checks.

**Conclusion.** Ten of the 17 candidates pass all six likelihoods at
all ten stress points. With the 5% timing tie rule, the cheapest passing
setting is level 2 with unit local multipliers. Its largest distance is
Δχ² = 0.169, and its summed native time is 60.8% below that of the
level-7 (2, 2, 2) reference.

The gray band marks the **native integration settings selected for
postprocessing**, level 2 with unit local multipliers. These settings
pass the ten tested points in all six likelihoods, with CAMB and the
other likelihood settings fixed. They pass against both the level-7
(2, 2, 2) and the finer (4, 4, 4) references.

The tested points do not cover the full prior. At the separate broad
point, L2 alone fails ($`\Delta\chi^2=0.925`$). The
[all-settings cost diagnostic](#accuracy_cost) shows that raising the
other controls makes it pass. The MCMC settings pass at every focused
point, so this tail result does not require raising them.

<img src="figures/native_integration_candidates.png" width="900" alt="Roman KL: 17 native settings, worst broad-prior errors, and runtime relative to level 7 with local multipliers of 2">

The lower panel shows the change, in percent, of the mean CosmoLike
evaluation time relative to the level-7 (2, 2, 2) reference of the same
likelihood. Zero means equal time; negative values mean a shorter
evaluation time.

[Six-family maxima and timings](figures/native_integration_selection.txt) ·
[Joint TATT values at each cosmology](figures/native_integration_3x2pt_tatt.txt).

> [!Warning]
> The reference and finer-reference integration settings need far more
> memory than the MCMC settings:
>
> - On a cluster node, run the steps that compute these references with
>   fewer MPI ranks and more OpenMP threads per rank, and request the
>   node's whole memory. A job that Slurm stops with `OUT_OF_MEMORY`
>   needs fewer ranks per node and a longer time limit.
> - On a laptop, run these steps with one or two ranks.
>
> The largest table is the galaxy–galaxy lensing table
> (`C_gs_tomo_limber_work` in `cosmolike/cosmo2D.c`). Each MPI rank holds
> 10 × (lens bins) × (multipoles) × (nodes) double-precision numbers in
> it. At integration level 7 each radial panel holds 8,192
> Gauss–Legendre nodes, times the observable's multiplier, and a lens
> bin can use two panels.
>
> With multiplier 4 that is 5.2 MB per lens bin and multipole. The
> appendix section [Before you submit: check the memory](#memory_estimate)
> prints the estimate for this project's ten lens bins and multipoles.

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
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_accuracy.py::TestNativeIntegrationAccuracy
```

The check writes one table per likelihood, `native_integration_selection.txt`
and `native_integration_candidates.png` to `chains/native_integration`.

**Step :four:**: Redraw the broad-prior figure from a saved selection table.

```bash
python projects/roman_kl/tests/data_vector/test_accuracy.py --redraw-native projects/roman_kl/tests/data_vector/figures
```

### Accuracy checks (`test_accuracy.py`) <a name="accuracy_checks"></a>

These checks start from the MCMC integration settings selected in the
[native check](#native_integration_accuracy). They read the frozen
configuration, report differences and do not change the project
settings.

At the frozen fiducial, let $`m_0`$ be the prediction at the MCMC
settings and $`m_1`$ the prediction after a change of numerical
settings. Each check reports the prediction distance
$`(m_1-m_0)^T C^{-1}(m_1-m_0)`$, with the same masked survey precision
and the same nuisance parameters in both evaluations. There are two
kinds of check:

- the single-setting scan raises one setting at a time, for 3×2pt with
  NLA, and reuses the same baseline prediction;
- the combined checks raise all settings together, for cosmic shear,
  2×2pt and 3×2pt, each with NLA and with TATT.

The combined checks use the values of Table 12. The CosmoLike
core README, section "Accuracy checks", explains each setting.

<a name="accuracy_raised_settings"></a>

**Table 12.** The raised values of the combined accuracy checks.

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

Table 13 gives the prediction distances at the fiducial when all
settings are refined together, with the survey precision of the rows
kept by the mask.

**Table 13.** Distance of the prediction with every setting raised from the MCMC prediction, at the fiducial.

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

**Step :one:**: Run the fiducial checks.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_accuracy.py::TestAccuracyAdvisory -k 'not nmodels'
```

**Step :two:**: Check that the native setup accepts valid integration
levels and rejects values outside its range.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_accuracy.py::TestAccuracyBoundaries
```

A rejected case passes only when its process exits with the expected message.

#### All-settings cost diagnostic <a name="accuracy_cost"></a>

The diagnostic examines one broad point. Seed 140 selects a broad
draw with $`\Delta\chi^2=0.93`$ in the
[combined numerical-accuracy check](#nmodels_results). Inspect the
selected settings before timing.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set five OpenMP threads and one BLAS thread. The
measured runs (Steps :three: and :four:) time the configurations and
refuse another count; on a machine with fewer than five cores, set
`OMP_NUM_THREADS` and `COCOA_TEST_OMP_THREADS` to the number of cores.

- Linux

      export OMP_NUM_THREADS=5 COCOA_TEST_OMP_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=5 COCOA_TEST_OMP_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Check the parameter point and controls without building models.

```bash
python projects/roman_kl/tests/data_vector/test_accuracy.py diagnose --seed 140 --native-selection projects/roman_kl/tests/data_vector/figures/native_integration_selection.txt --dry-run
```

**Step :three:**: Measure the grid of settings against the high-controls
vector with local multipliers ×1, and time one changing point after a
warm-up. The high controls are the values of the
[raised settings table](#accuracy_raised_settings). Use a new
directory.

```bash
python projects/roman_kl/tests/data_vector/test_accuracy.py diagnose \
  --seed 140 --native-selection projects/roman_kl/tests/data_vector/figures/native_integration_selection.txt \
  --output projects/roman_kl/chains/accuracy_diagnostic/base
```

**Step :four:**: Score the saved vectors again against the high-controls
reference with local multipliers ×4. Check that reference independently
against ×8. Measure the setting selected by the native scan with the
other controls raised. This reproduces the published record without
rerunning the first control grid.

```bash
python projects/roman_kl/tests/data_vector/test_accuracy.py diagnose \
  --seed 140 --refine-from projects/roman_kl/chains/accuracy_diagnostic/base \
  --native-selection projects/roman_kl/tests/data_vector/figures/native_integration_selection.txt \
  --output projects/roman_kl/chains/accuracy_diagnostic/refined
```

**Step :five:**: Redraw the measured figure from saved scores and timings.

```bash
python projects/roman_kl/tests/data_vector/test_accuracy.py diagnose --replot projects/roman_kl/chains/accuracy_diagnostic/refined
```

<img src="figures/accuracy_diagnostic/accuracy_cost.png" width="900" alt="Roman KL seed 140: prediction distances against high-controls level 10 local ×4, independently checked against ×8, and relative full and CosmoLike costs for 30 measured configurations">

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

In the figure, red crosses fail the 0.2 limit against at least one of
the two references, and blue circles pass. The gray reference has zero
distance by definition. The two time panels have different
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
These steps use the threads of Step :one: above.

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

**Step :four:**: Run the measurements: repeat Step :three: with
`--output projects/roman_kl/chains/accuracy_diagnostic/cpl_base` in place of `--dry-run`.

For another dark-energy model in the code, supply its own
YAML and both sets of coordinates. Check that its refined reference
has converged. The frozen ΛCDM scores and the emulator training range
apply only to the physics and parameters they were made for.

</details>

### The N-random-models check <a name="nmodels_check"></a>

**Mechanism** (the CosmoLike core README, section "The N-random-models check").
The N-random-models check compares the MCMC prediction with a refined
prediction at many saved random points in parameter space, not only at
the fiducial.

**Carry the fiducial settings into the 75-point check.** The fiducial
checks read the [frozen 3×2pt configuration](../frozen/frozen_config_example2.py)
(`example2`). They only report distances; they never write the
settings of the next check.

1. Put the accepted MCMC settings for CosmoLike in the [3×2pt class
   YAML](../../likelihood/combo_3x2pt.yaml). Check the [Evaluate
   YAML](../../EXAMPLE_EVALUATE2.yaml) for likelihood overrides, and set
   its CAMB settings to the accepted values: the
   [native integration settings](#native_integration_accuracy) and the
   [MCMC CAMB settings](#camb_baseline). A deliberate change of these
   settings also requires
   [refreshing the affected fiducial snapshot](#refreeze).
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

The combined comparison measures the total numerical error at many
points. It cannot tell which setting caused a discrepancy.

The 75 input points are 50 broad draws and 25 joint Fisher draws
inside the 95% region of the 35-parameter ΛCDM model. The native
integration and emulator checks use their own sets of points.
[Original 50 inputs](../nmodels_points_example2.npz) ·
[25 focused inputs](../nmodels_focused_example2.npz)

#### Running the N-random-models check <a name="nmodels_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The check
measures no times.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Compare predictions at the MCMC settings with the saved vectors.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_accuracy.py -k nmodels
```

**Refresh the saved vectors** (on purpose only). These steps use the
threads set at the start of this section; record the accepted settings.
The commands evaluate the saved input points. They do not draw new
points or change the saved input files. If you replace the broad
reference or the saved scores, the focused input file must also record
the hashes of the new files.

**Step :one:**: Recompute and save the refined predictions.

```bash
python projects/roman_kl/tests/generate_frozen_reference.py --nmodels example2
```

**Step :two:**: If you replace the broad archive, regenerate its MCMC
scores before you record the new hashes in the focused input file.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_accuracy.py::TestAccuracyAdvisory::test_ax99_nmodels
```

**Step :three:**: Refresh the refined predictions for the 25 focused inputs.

```bash
python projects/roman_kl/tests/generate_frozen_reference.py --nmodels-focused example2
```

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
python projects/roman_kl/tests/generate_frozen_reference.py --replay-focused-draws example2
```

These 75 draws test the joint ΛCDM example. The hybrid-emulator CPL
comparison varies both dark-energy parameters.

#### The N-random-models figure <a name="nmodels_figure"></a>

In the figure, circles mark broad draws and triangles mark focused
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
python projects/roman_kl/tests/generate_frozen_reference.py --plot-nmodels example2 --output /tmp/roman_kl_nmodels75.png
```

#### Measured N-random-models results <a name="nmodels_results"></a>

All 25 focused draws pass the $`\Delta\chi^2<0.2`$ target, and 36 of
the 50 broad draws pass. The broad median is 0.12 and the maximum 4.9.
The focused median is 0.026 and the maximum 0.033. These distances
measure the combined change of the CAMB sampling, the CosmoLike grids
and the integration.

![Combined numerical accuracy at 50 broad and 25 joint Fisher-focused cosmologies](figures/accuracy_nmodels75_example2_seed137.png)

Read the [75 distances](figures/accuracy_nmodels75_example2_seed137.txt),
and use the [single-setting diagnostic](#accuracy_checks) to inspect a
broad draw.

### Baryonic feedback checks <a name="baryon_checks"></a>

Mechanism (the CosmoLike core README, section "Baryonic feedback: accuracy and drift"):
the accuracy checks (BF) report the $`\Delta\chi^2`$ between the MCMC
and refined settings with each feedback model turned on. The drift
tests (BD) compare the prediction of each feedback model with its frozen
value.

**Step :one:**: Compare the accuracy settings for each feedback model.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_matter_power.py \
  -k TestBaryonAccuracyAdvisory
```

**Step :two:**: Check the frozen feedback predictions.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_matter_power.py \
  -k "TestBaryonDrift"
```

An accuracy report measures the change under refinement. A drift
failure means that a feedback model gives a prediction different from
its frozen value.

### The photo-z convention checks (`test_photoz_conventions.py`) <a name="photoz_conventions"></a>

Mechanism (the CosmoLike core README, section "Photo-z convention checks"):
the test changes one convention for reading the source and lens
redshift distributions and compares the prediction with the default
using $`\Delta\chi^2`$. The cosmology and nuisance parameters stay
fixed. Restoring the default must recover the original vector bit for
bit in the same process.

**Table 14.** The photo-z conventions of the check: the default and each alternative tested.

| Setting | Roman KL default | Alternative tested |
| --- | --- | --- |
| `photoz_interpolation_type` | `0`, cubic spline | `1`, linear |
| `photoz_interpolation_type` | `0`, cubic spline | `2`, monotone Steffen |
| `photoz_zmid_convention` | `0`, left bin edges (`Z_LOW`) | `1`, sample points (`Z_MID`) |

By default, the code reads the z column of the n(z) files as left bin
edges. It therefore places each tabulated value at the center of its bin. The
sample-point alternative places each value at the listed redshift, half
a bin width lower.

The check evaluates the frozen cosmic-shear fiducial under the default,
each alternative and the default again (Table 15).

**Table 15.** Distance of each photo-z convention from the default at the frozen cosmic-shear fiducial.

| Convention | Result |
| --- | --- |
| default | $`\chi^2 = 6.76\times10^{-11}`$, the [frozen reference](../frozen/reference_chi2.json) |
| linear | $`\Delta\chi^2 = 1.9\times10^{-5}`$ |
| Steffen | $`\Delta\chi^2 = 1.39\times10^{-6}`$ |
| Z_MID | $`\Delta\chi^2 = 2.16`$ |

[Saved measured values](figures/photoz_conventions_example1.json)

Both interpolation changes are far below the statistical precision of
the survey. The half-bin shift of the z-column reading is the only
convention change that matters at this precision.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. This check
measures no times, so the thread count does not change its result.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Run the convention and restoration assertions.

```bash
python -m pytest -s -v \
  projects/roman_kl/tests/data_vector/test_photoz_conventions.py::TestPhotozConventions::test_photoz_conventions
```

**Step :three:** (optional): Regenerate both figures in a new output
directory, which keeps the published images intact.

```bash
python projects/roman_kl/tests/data_vector/generate_photoz_convention_figure.py \
  --output-dir /tmp/roman_kl_photoz
```

The command builds four NLA cosmic-shear models at the same frozen
fiducial: the default cubic spline with left bin edges, the sample-point
(`Z_MID`) reading, linear interpolation and Steffen interpolation. Each
panel compares one pair of source bins with the default prediction.

The command writes
`/tmp/roman_kl_photoz/photoz_zmid_dcl.png` and
`/tmp/roman_kl_photoz/photoz_interp_dcl.png`. Without `--output-dir`, it
overwrites the two PNGs next to the script in `tests/data_vector/`.
The command does not save the prediction vectors. Each figure run
therefore evaluates the models again.

The fractional change divides by the default band power. Near a zero
crossing of the band power, a large ratio can come from a small absolute
difference.

![Roman KL shear band-power change when redshifts are assigned at the cell midpoint](photoz_zmid_dcl.png)

![Roman KL shear band-power changes for alternative redshift interpolation schemes](photoz_interp_dcl.png)

#### Redshift-table state (`test_nz_cache_roundtrip.py`) <a name="nz_cache_roundtrip"></a>

**Step :one:**: Run the synthetic histogram checks without CAMB.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_nz_cache_roundtrip.py
```

Each test name gives the reading convention, reconstruction or
interpolation under test. Changing a choice must update both the
sampled curves and their bin means. Restoring it must recover the
original values bit for bit. Each pass line names the restored
convention or interpolation.

### The non-Limber checks <a name="nonlimber_checks"></a>

Mechanism (the CosmoLike core README, section "Non-Limber checks"):
the test keeps the cosmology, nuisance parameters and CAMB spectra
fixed. It changes one projection and measures $`\Delta\chi^2`$ on the
data rows that the mask keeps, with the full covariance. Only the
selected probe may change, and restoring the default must recover the
original prediction bit for bit.

The Limber approximation replaces the exact line-of-sight projection of
the three-dimensional power spectrum with the power at the single
wavenumber $`k=(\ell+1/2)/\chi`$, where $`\chi`$ is the comoving
distance. It is accurate at high multipoles $`\ell`$ and for broad
redshift kernels.

For either switch, `1` uses Limber at every multipole. `0` uses the
non-Limber calculation below the multipole cap `lmax_nonlimber`. There,
CosmoLike projects the linear power with spherical Bessel functions. It
adds the remaining nonlinear correction in Limber. This is the FKEM
method.

**Table 16.** The projection settings of the non-Limber checks and their values in this project.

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

Galaxy clustering uses the low-rank SVD projection. The rank is the
number of separable terms of $`\sqrt{P_g(k,z)}`$ per lens bin, and the
clustering cap selects the multipoles where those terms are projected.
All 20 measured band centers lie below 4000. Galaxy–shear keeps FKEM up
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

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. These checks
measure no times, so the thread count does not change their results.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Run the projection comparisons.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_nonlimber.py -k 'TestNonLimberGG or TestNonLimberGGL or TestNonLimberLowrankGG'
```

**Why cover all clustering bands?** The cap comparison uses the same
25 broad prior draws and 25 focused 35-parameter ΛCDM draws in every
calculation. The focused forecast used FKEM cap 225, radial boost 4 and
integration level 1, with both early exits off. The 25 broad draws vary
every sampled cosmological and nuisance parameter. All ten quadratic
galaxy biases are fixed at zero. The diamond is the fiducial, separate
from both groups.

![Clustering projection at six caps, fixed quadratic bias](figures/nonlimber_clustering_caps.png)

The left panel compares FKEM with SVD rank 16 at the same cap. The
middle and right panels compare each engine with its own prediction at
cap 2000. Against cap 2000, cap 600 gives maxima of 0.025 (FKEM) and
0.022 (SVD) at the focused draws. Both pass at 5/25 broad draws, with
maxima of 20 and 16. At cap 1500, the broad counts are 22/25 and 19/25.
The galaxy–shear prediction stays at cap 225. Three measured bands lie
above multipole 2000, so that cap is a finite reference.


**Step :one:**: Reevaluate the archived coordinates with the six clustering caps.

```bash
python projects/roman_kl/tests/data_vector/nonlimber_settings_scan.py --clustering-caps --archived-points projects/roman_kl/tests/data_vector/figures/nonlimber_clustering_caps.npz --output /tmp/roman_kl_clustering_caps.npz
```

**Step :two:**: Redraw the six-cap comparison from saved scores.

```bash
python projects/roman_kl/tests/data_vector/nonlimber_settings_scan.py --redraw-engine-caps projects/roman_kl/tests/data_vector/figures/nonlimber_clustering_caps.npz --output /tmp/roman_kl_clustering_caps.png
```

The [four-cap comparison](figures/nonlimber_engine_caps.png) changes the
clustering and galaxy–shear caps together. Its
[saved vectors and scores](figures/nonlimber_engine_caps.npz) contain
the contributions of both diagonal blocks and their signed covariance
cross term.

**Step :three:**: Reproduce that matched-cap comparison at the same archived points.

```bash
python projects/roman_kl/tests/data_vector/nonlimber_settings_scan.py --engine-caps --archived-points projects/roman_kl/tests/data_vector/figures/nonlimber_engine_caps.npz --output /tmp/roman_kl_engine_caps.npz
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
comparisons. CAMB runs once per point. The full retained 3×2pt precision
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
python projects/roman_kl/tests/data_vector/nonlimber_settings_scan.py --fourier-cap-scan --dry-run --output /tmp/roman_kl_fourier_caps
```

**Step :three:**: Run the scan. The end-to-end run also runs this step,
among its selections; its 90-core allocation uses six MPI ranks with 15
threads each.

```bash
mpirun -n 6 --bind-to none python -m mpi4py projects/roman_kl/tests/data_vector/nonlimber_settings_scan.py --fourier-cap-scan --mpi --output /tmp/roman_kl_fourier_caps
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

**Table 17.** Distance of each clustering setting from SVD rank 16 at radial boost 16, at the focused and broad draws (in parentheses: the draws below 0.2).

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
python projects/roman_kl/tests/data_vector/nonlimber_settings_scan.py --radial-ranks --archived-points projects/roman_kl/tests/data_vector/figures/nonlimber_reference_summary.npz --output /tmp/roman_kl_reference.npz
```

**Step :two:**: Redraw the four-panel summary from its saved archive.

```bash
python projects/roman_kl/tests/data_vector/nonlimber_settings_scan.py --redraw-engine-caps projects/roman_kl/tests/data_vector/figures/nonlimber_reference_summary.npz --output /tmp/roman_kl_reference.png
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

For SVD at cap 4000 and rank 2, changing the radial boost from 4 to 16
gives a maximum distance of 0.0016 over the focused draws. Three broad
draws exceed 0.2, and the largest distance is 0.87. Starting from boost
8 instead puts all 50 below 0.0029 relative to boost 16. The three
settings do different things: quadratic bias changes the galaxy
physics, the rank sets the number of separable terms, and the radial
boost sets the resolution of the integration.

**Step :one:**: Copy the measured points and the Fisher contours into a new
working directory.

```bash
cp -R projects/roman_kl/tests/data_vector/figures/nonlimber_bias /tmp/roman_kl_free_bias
```

**Step :two:**: Compare FKEM and SVD at clustering cap 4000 with the same
galaxy–shear prediction at 225.

```bash
python projects/roman_kl/tests/data_vector/test_nonlimber.py --bias-study all-gg --output /tmp/roman_kl_free_bias
```

**Step :three:**: Redraw the saved FKEM–SVD comparison.

```bash
python projects/roman_kl/tests/data_vector/test_nonlimber.py --bias-study redraw-all-gg --output /tmp/roman_kl_free_bias
```

**Step :four:**: Redraw the saved matched-cap 600 and 1000 comparisons.

```bash
python projects/roman_kl/tests/data_vector/test_nonlimber.py --bias-study redraw-comparison --output /tmp/roman_kl_free_bias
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

**Step :one:**: From the Cocoa directory, reweight the saved chain. Run
the one of these alternatives that matches the chain.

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

**Step :one:**: Write the file `post_radial.yaml` in the Cocoa directory.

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

**Step :two:**: Run it.

```bash
cobaya-run post_radial.yaml
```

### The sector-ladder cache check <a name="cache_ladder"></a>

Mechanism (the CosmoLike core README, section "The sector-ladder cache check"):
CosmoLike keeps the tables computed for each group of parameters (a
"sector"). It rebuilds a table only when its group changes. The test
walks a "sector ladder" in one process. A sector ladder is a sequence of
parameter changes with three steps in each sector (cosmology, intrinsic
alignment, source photo-z shifts, lens photo-z shifts and shear
calibration). Each step must change the prediction.

A second model walks the ladder in reverse order and must reach the
same final vector bit for bit. After a step that changes every sector
at once, a return to the final point must reproduce the stored vector
and $`\chi^2`$.

Each shear-calibration step changes the multiplicative shear
calibrations $`m_i`$ of the source bins $`i`$. The step must multiply each
entry of the prediction by the ratio of its new to its old calibration
factor, with a relative error of at most $`10^{-12}`$. The factor of an
entry depends on its probe:

- cosmic shear ($`C_\ell^{ss}`$ of source bins $`i`$ and $`j`$): $`(1+m_i)(1+m_j)`$;
- galaxy–shear ($`C_\ell^{gs}`$ with source bin $`j`$): $`(1+m_j)`$;
- galaxy clustering ($`C_\ell^{gg}`$): no factor, so these entries stay the same.

Setting the parameters to the values they already have must keep the
vector the same bit for bit.

**Table 18.** The two 3×2pt models of the sector ladder.

| 3×2pt model | Configuration |
| --- | --- |
| NLA | the frozen 3×2pt configuration (`EXAMPLE_EVALUATE2.yaml`) |
| TATT | the frozen 3×2pt configuration with the TATT point |

The TATT ladder starts from nonzero tidal amplitudes. Its steps
therefore also test the FAST-PT tables, which NLA does not use.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. This check
measures no times, so the thread count does not change its result.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Run the cache checks. Run one of these alternatives.

NLA and TATT:

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_cache_consistency.py \
  -k "TestCacheConsistency"
```

NLA only:

```bash
python -m pytest -s -v \
  projects/roman_kl/tests/data_vector/test_cache_consistency.py::TestCacheConsistency::test_cache_consistency_nla
```

### Setting sequences <a name="setting_sequences"></a>

Mechanism (the CosmoLike core README, section "Setting sequences"):
the test changes settings in an initialized likelihood, as a notebook
does between evaluations. It compares the prediction bit for bit with
a new process that saw only the final settings. Some changes would
break the loaded data layout. For those, the test checks that the
native code refuses the change with a message that names the required
reinitialization.

The sequences start from the cosmic-shear example (ten source bins)
and the 3×2pt example (ten lens bins), with NLA and with TATT. They
change the number of redshift bins, the intrinsic alignment, the galaxy
bias, the choice of linear or nonlinear power and the `antilles-2`
baryonic-feedback scenario. They also rebuild the 2×2pt model and check
that a second model in the same process starts from its own settings.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. This check
measures no times, so the thread count does not change its result.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Run the setting sequences.

```bash
python -m pytest -s -v projects/roman_kl/tests/data_vector/test_cache_consistency.py \
  -k "TestSettingSequences"
```

Each `change` line gives the operation and its arguments. For a
supported change, the line with the number of entries and
`in-process == fresh` compares the vector with that of a separate
process at the same setting. A rejected change passes only when the
child process exits with an error and prints the required message. The
summary prints that message.


**Step :three:** (optional): List the exact pytest node IDs that can be
selected, without evaluating a model.

```bash
python -m pytest --collect-only -q -o addopts='' \
  projects/roman_kl/tests/data_vector/test_cache_consistency.py
```

The empty `addopts` turns off the default verbose options of the
project for this listing. To run one test, copy a printed
`file::class::method` after `pytest -s -v`, with the project path of
Step :two:.

### The non-Limber early-exit tolerance checks <a name="nonlimber_tolerance"></a>

Fourier band powers are evaluated at fixed band centers and do not use
the early exit of the real-space projects. That exit compares the
non-Limber result with Limber after each block of multipoles and
switches to Limber once they agree within a tolerance. Changing only
the configured clustering and galaxy–shear tolerances (0.002 and 0.01)
must leave the predictions the same bit for bit. This checks the state
of the code.

The full-covariance $`\Delta\chi^2`$ at the focused points measures the
accuracy of the chosen non-Limber cap. Runtime choices use the saved
paired timings of the [cap comparison](#nonlimber_checks).
The broad-prior tails guide postprocessing. The derivative tests turn
both exits off. The separate Limber-switch checks in that section score
a different change of the projection.

The MCMC setting, rank 2 with cap 4000, passes at all 25 focused
points against the refined comparison (maximum 0.0054). On the saved
timed workload, its full evaluation (CAMB and CosmoLike) takes 0.069%
longer than at cap 600.
[Saved timing record](figures/nonlimber_bias/rank2_limit_timing_summary.json)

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

**Mechanism.** [The driver](../compare_emulator_camb.py) compares a pure
EMUL2 prediction with a CAMB prediction at 25 broad and 25 focused
points per probe. Each point sets the cosmology and the nuisance
parameters together. Both predictions use the same $`H_0`$, HMCode2020
prescription, mask and survey precision. EMUL2 computes its own
distances, matter power, sound horizon and $`\sigma_8`$. Differences
come from the emulated physics, the wavenumber range and the
extrapolation beyond it.

<!-- hybrid-emulator figure -->

### Analysis and emulator bounds <a name="emulator_training_range"></a>

Each comparison keeps only points that satisfy the sampled priors, the
analysis limits below and the emulator support cuts (the parameter
range in which the emulators were trained). Saved points and plots
keep the ranges recorded when they were made.

**Table 19.** The analysis limits of the EMUL2 against CAMB comparison.

| Parameter | Range |
| --- | --- |
| Total matter density | 0.2 < Ωm < 0.475 |
| Scalar spectral index | 0.89 ≤ nₛ ≤ 1.04, within the example prior |
| Primordial amplitude | 1 < 10⁹ Aₛ ≤ 3.5 |
| Hubble constant | H₀ < 85 km/s/Mpc |
| Present dark-energy equation of state in CPL | w₀ > −2 |
| Early-time dark-energy equation of state | w₀ + wₐ < −0.4 |
| Physical baryon density | Ωb (H₀ / 100)² < 0.035 |

The EMUL2 comparisons also apply the support limits of the background
emulator, $`w_0\geq-1.35,\; w_0+w_a\leq-0.7`$, and the CAMB
$`\sigma_8`$ window $`[0.6,1.0]`$ of the matter-power comparison. The
native forecast uses the analysis priors. The focused table of the
emulator comparison keeps the rows that pass the extra support cuts. It
also records the rows that replace the others, drawn from the same weighted
samples.
[EMUL2 configuration](../../EXAMPLE_EMUL2_EVALUATE3.yaml)

### Saved comparison figures <a name="emulator_figures"></a>

In the figures, open symbols show broad draws and filled symbols show
focused draws. Solid and dashed curves show the 68% and 95% Fisher
regions, with the nuisance parameters marginalized.

Both benchmarks use one massive neutrino with total mass 0.06 eV, the
MCMC CAMB settings (1.05/10/10) and unit local multipliers. The 3×2pt
benchmark uses integration level 1 and SVD rank 2, with a clustering
cap of 4,000 and a galaxy–shear cap of 225. All 100 pairs of
predictions at matched coordinates were finite and inside the support
cuts. Each row of Table 20 contains 25 draws.

**Table 20.** EMUL2 against CAMB: the distance at the 25 broad and the 25 focused draws of each probe.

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

**Full 3×2pt**

![Roman KL joint EMUL2 prediction distances from CAMB](figures/emulator_precision_3x2pt.png)

[Prediction scores and input hashes](figures/emulator_precision.json).

### Benchmarks and the physics guard <a name="emulator_benchmarks"></a>

E5 is the pytest version of this comparison, in `test_emul2.py`. It
reads the saved `benchmark.yaml` for [cosmic shear](../fisher_reference/)
or [full 3×2pt](../fisher_reference/3x2pt/). The benchmark fixes the
likelihood, the data selection, the sampled parameters, the fiducial
and the MCMC numerical settings.

**Physics guard.** Each benchmark contains the CAMB block of its
example: plain `mead2020` with `nnu: 3.046` and
`standard_neutrino_neff: 3.046`. Before building any model, E5, the
[FoM screen](#fom-convergence) and the
[regeneration](#fisher_reference_regeneration) refuse a benchmark whose
CAMB block is different. E5 also refuses a saved reference, or a
focused table taken from one, if its recorded physics is different or
missing. The error message names the file, each difference and the
regeneration command.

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

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).
By default, the comparison uses the installed emulator weights. To test
other weights, set `EMULATOR_CODE_DIR` and `EMULATOR_DATA_DIR`. That
checkout must contain `emulmps/w0wa_mead2020/emulator_mead2020.keras`
and its `metadata.joblib`.

**Step :one:**: Set four OpenMP threads and one BLAS thread. The
comparison measures no times; set the count per MPI rank.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Run the comparison. Run one of these alternatives.

- Pytest

      python -m pytest -s -v projects/roman_kl/tests/data_vector/test_emul2.py -k e5

- Serial

      python projects/roman_kl/tests/compare_emulator_camb.py --advisory \
        --output projects/roman_kl/chains/emulator_check/shear

- Linux MPI

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py \
        projects/roman_kl/tests/compare_emulator_camb.py --mpi --advisory

- macOS (arm) MPI

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/roman_kl/tests/compare_emulator_camb.py --mpi --advisory

- `--probe 3x2pt`: run the full 3×2pt comparison. In the serial
  command, also change the output directory from `emulator_check/shear`
  to `emulator_check/3x2pt`.
- `--advisory`: remove it to enforce the threshold $`\Delta\chi^2 < 0.2`$.
- `--limit`: set another threshold.
- `--models` and `--seed`: draw a custom set of points.

The plot shows the saved 68% and 95% bounded Fisher contours, with the
nuisance parameters marginalized. The saved reference records the
Fisher matrix, priors, fiducial and data selection.

- `--fisher-reference`: select another saved reference directory.
- `--no-fisher`: show only the comparison points.

### Plot a saved comparison <a name="emulator_plot"></a>

**Step :one:**: Redraw the serial run of the section
[Running the comparison](#emulator_running) from its saved points,
distances and contours.

```bash
python projects/roman_kl/tests/compare_emulator_camb.py --plot-only projects/roman_kl/chains/emulator_check/shear
```

### Regenerating the saved reference <a name="fisher_reference_regeneration"></a>

`check_fom_convergence.py --save-fisher-contours` prepares the contour
calibration of one benchmark. It runs the [quick FoM screen](#fom-convergence)
and draws bounded Fisher samples. The points of the native comparison
and the rows of the emulator comparison are recorded separately.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The
calibration measures no times; set the count per MPI rank.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Compute a candidate reference for one probe. The
commands show cosmic shear; for 3×2pt, write `--probe 3x2pt` and end
the output folder with `3x2pt` instead of `shear`.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/roman_kl/tests/check_fom_convergence.py --mpi \
        --probe shear --save-fisher-contours \
        --output projects/roman_kl/chains/fisher_reference_candidate/shear

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/roman_kl/tests/check_fom_convergence.py --mpi \
        --probe shear --save-fisher-contours \
        --output projects/roman_kl/chains/fisher_reference_candidate/shear

The run writes the candidate to `reference/` inside the output folder.
It does not change `tests/fisher_reference/`.

**Step :three:**: Before installing the contour files, check the candidate
calibration against the physics, data selection and priors of the
probe. Keep the saved joint comparison points and their provenance
records as they are.

## FoM convergence <a name="fom-convergence"></a>

**Result: which setting Fisher forecasts use.** Every Fisher forecast
of this project uses the row in bold of the ladder of
Table 22 (the section [FoM changes along the ladder](#fom_ladder_results)).
The ladder is a sequence of increasingly accurate settings, one per
table row, starting from the MCMC settings. Table 21 gives the
settings of the bold row.

**Table 21.** The MCMC settings of the examples and the settings of the Fisher forecasts (the bold row of Table 22).

| Control | Examples (MCMC) | Fisher |
| --- | ---: | ---: |
| CosmoLike `accuracyboost` | 1 | 2 |
| CosmoLike `integration_accuracy` (shear / 3×2pt) | 0 / 1 | 1 / 2 |
| CosmoLike `nonlimber_accuracyboost` (shear / 3×2pt) | 1 / 4 | 1 / 4 |
| CAMB `AccuracyBoost` | 1.05 | 2 |
| CAMB `k_per_logint` | 10 | 50 |
| Non-Limber early exit (`nonlimber_tolerance_gg`, `nonlimber_tolerance_gs`) | 0.002, 0.01 | off (0, 0) |

**How it differs from the examples.** The Fisher setting raises the
CosmoLike and CAMB settings together (CAMB `AccuracyBoost` 1.05 → 2 and
`k_per_logint` 10 → 50). It also turns the non-Limber early exit off
for every derivative: a switch multipole that moves with the parameters
puts steps into the finite-difference derivatives
([non-Limber early-exit checks](#nonlimber_tolerance)).

The first row of the ladder, the full Fisher baseline, uses the MCMC
settings for CosmoLike and CAMB. Every derivative turns both early
exits off. Galaxy–shear uses FKEM up to cap 225, and galaxy clustering
uses SVD rank 2 up to cap 4000. All local integration multipliers stay
at 1. The radial boost stays at 1 for shear and 4 for 3×2pt.
[FoM driver](../check_fom_convergence.py) · [Non-Limber checks](#nonlimber_tolerance)

### FoM changes along the ladder <a name="fom_ladder_results"></a>

Each probe checks three parameter pairs separately, with a 1%
tolerance: $`(w_0,w_a)`$ and $`(A_s,\Omega_{\rm m})`$ with dark energy
free, and $`(A_s,\Omega_{\rm m})`$ with dark energy fixed to ΛCDM. The
ΛCDM case removes the dark-energy rows and columns before inverting the
Fisher matrix.

In Table 22, the CAMB column gives `AccuracyBoost` / `k_per_logint`. The last two
columns give the largest absolute estimated FoM change relative to the
previous row, over the three parameter pairs.

The integration levels are listed as shear / 3×2pt. The local radial
multiplier stays at 1 for shear and 4 for 3×2pt. The joint rows keep
SVD rank 2 and cap 4000 for clustering, FKEM cap 225 for galaxy–shear,
and zero for both early-exit tolerances.

**Table 22.** The ladder of the Fisher settings: the largest absolute estimated FoM change from the previous row, over the three parameter pairs.

| Native global boost | Integration level | CAMB | Shear, largest FoM change | 3×2pt, largest FoM change |
|---:|---:|---:|---:|---:|
| 1 | 0 / 1 | 1.05 / 10 | — | — |
| **2** | **1 / 2** | **2 / 50** | **1.2%** | **2.8%** |
| 3 | 2 / 3 | 3 / 75 | 0.011% | 0.095% |
| 4 | 3 / 4 | 4 / 100 | 0.0025% | 0.0077% |

The bold row gives the selected derivative settings. Each of the next
two rows changes every estimated FoM by less than 1%. [Shear estimates
and settings](../fisher_reference/fom_accuracy.tsv) · [3×2pt estimates and
settings](../fisher_reference/3x2pt/fom_accuracy.tsv).

### What the FoM measures <a name="fom_definition"></a>

The figure of merit (FoM) measures how tightly the forecast constrains
a chosen pair of parameters while the nuisance parameters
vary. It is the inverse area scale
$`1/\sqrt{\det S_{\mathrm{pair}}}`$. Here $`S_{\mathrm{pair}}`$ is the
$`2\times2`$ block of the inverse Fisher matrix $`S = F^{-1}`$ for that
pair, with nuisance parameters marginalized in the Gaussian
approximation. Each run reports the three targets of Table 23
from the same Fisher matrix.

**Table 23.** The three FoM targets.

| Target | Pair | Other dark-energy parameters |
| --- | --- | --- |
| CPL | $`(w_0, w_a)`$ | none |
| amplitude, CPL | $`(10^9 A_s, \Omega_m)`$ | $`w_0, w_a`$ marginalized |
| amplitude, ΛCDM | $`(10^9 A_s, \Omega_m)`$ | $`w_0=-1`$, $`w_a=0`$ fixed |

The sampled pair $`(w_0, w_0+w_a)`$ has the same ellipse area as
$`(w_0, w_a)`$. The ΛCDM target fixes the dark-energy pair at the
fiducial, so it needs a fiducial with $`w_0=-1`$, $`w_a=0`$. The
standard forecast runs at the Evaluate fiducial and removes the
dark-energy rows and columns before inverting the Fisher matrix.

Gaussian priors add their curvature to the Fisher matrix. Prior
bounds limit where the stencil points can go.

**Mechanism.** The test computes every derivative at the baseline
settings with a five-point stencil: the predicted data vectors
$`d_{-2}, d_{-1}, d_0, d_{+1}, d_{+2}`$ at the parameter values
$`\theta_0 + n\,\epsilon`$, $`n = -2, \dots, 2`$, with $`\theta_0`$ the
fiducial value and $`\epsilon`$ the step. The derivative is

```math
\frac{\partial d}{\partial\theta} \simeq \frac{d_{-2} - 8\,d_{-1} + 8\,d_{+1} - d_{+2}}{12\,\epsilon} .
```

To estimate the numerical noise, the test takes the fourth difference
of the same five predictions,

```math
\Delta^4 d = d_{+2} - 4\,d_{+1} + 6\,d_0 - 4\,d_{-1} + d_{-2} .
```

For a smooth prediction the fourth difference scales as $`\epsilon^4`$,
so halving the step divides it by $`2^4 = 16`$; at a small step, what
remains is mostly numerical noise. If each prediction carries
independent noise of the same size $`\sigma`$, the fourth difference
carries $`\sqrt{1^2+4^2+6^2+4^2+1^2} = \sqrt{70}`$ times that noise. The
test therefore estimates the noise of one prediction as

```math
\sigma = \sqrt{\frac{(\Delta^4 d)^{\mathsf T}\,C^{-1}\,\Delta^4 d}{70}} ,
```

with $`C`$ the data covariance. The noise of the derivative follows as
$`a = \tfrac{130}{144}\,(\sigma/\epsilon)^2`$, where $`130/144`$ is the sum
of the squared stencil weights $`(1, -8, 8, -1)/12`$.

By default, the step is 2.5% of the fiducial value when that value is
nonzero, and one tenth of the proposal width when it is zero. All steps
fit inside the priors.

### Why one full Fisher calculation is enough <a name="fom_noise_model"></a>

Numerical noise in a data-vector derivative can look like extra
information and make a forecast too tight. Let $`D`$ contain the derivatives of the
predicted data vector with respect to all cosmological and nuisance
parameters. With data covariance $`C`$ and Gaussian-prior precision $`P`$,
the baseline calculation gives $`F_0=D^{\mathrm{T}}C^{-1}D+P`$,
$`S=F_0^{-1}`$ and $`\mathrm{FoM}=[\det S_{ww}]^{-1/2}`$. Here $`w`$
labels the two parameters of the target pair (for the CPL target,
$`w_0`$ and $`w_a`$). Taking its 2×2 block from the **full inverse**
$`S`$ includes the marginalization over the other parameters.

The noise model assigns an average diagonal Fisher contribution
$`a_j=\langle e_j^{\mathrm{T}}C^{-1}e_j\rangle`$ to derivative $`j`$. Here
$`j`$ runs over all sampled parameters, $`e_j`$ is the numerical error of
the derivative with respect to parameter $`j`$, and
$`\langle\cdot\rangle`$ is the average over noise realizations (the
section [What the FoM measures](#fom_definition) gives the estimate
from the fourth difference).

To first order the FoM then changes by
$`\delta\ln\mathrm{FoM}\simeq\frac{1}{2}\sum_j R_j^2\,a_j\,\sigma_j^2`$,
with $`\sigma_j^2=S_{jj}`$ the marginalized variance of parameter $`j`$ and
$`R_j^2=S_{j,w}S_{ww}^{-1}S_{w,j}/\sigma_j^2`$ the fraction of that variance
shared with the target pair. The factor $`\frac{1}{2}`$ comes from the
square root in the FoM.

Noise therefore matters most in the derivatives with large weights
$`R_j^2\sigma_j^2`$. The test refines only those selected
derivatives at each higher setting.

The estimate assumes that the derivative errors have zero mean and are
uncorrelated. At each setting $`q`$, it adds the noise estimates of the
selected columns, weighted by the inverse covariance, to the diagonal
of the full baseline Fisher matrix:

```math
F_q \simeq F_0 + \mathrm{diag}(a_q), \qquad S_q = F_q^{-1}.
```

Here $`\mathrm{diag}(a_q)`$ is the diagonal matrix that holds the noise
estimate $`a_j`$ at setting $`q`$ for each selected column $`j`$ and zero
for the other columns.

The reported ratio evaluates
$`\mathrm{FoM}[F_0+\mathrm{diag}(a_q)]/\mathrm{FoM}[F_0+\mathrm{diag}(a_0)]`$
directly. The numerator uses the noise estimates at the refined
settings; the denominator uses the same columns at the baseline
settings. Only the baseline needs all derivatives. A small change of
the ratio shows convergence within this noise model. It does not
constrain smooth shifts or errors in the columns that the test did not
refine.

### Quick screen <a name="fom_quick_screen"></a>

The quick screen runs the default short global ladder for both probes.
The radial boost stays fixed. The three targets use the same full
baseline Fisher matrix. The cosmic-shear calculation can use exact
columns for the multiplicative shear calibration. The joint calculation
also varies the galaxy biases and uses its own Fisher matrix.

### Running the FoM checks <a name="fom_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread per rank. The
FoM checks measure no times.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Reproduce the shear forecast at the Evaluate fiducial.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/roman_kl/tests/check_fom_convergence.py --mpi \
        --probe shear --output projects/roman_kl/chains/fom_ladder/shear

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/roman_kl/tests/check_fom_convergence.py --mpi \
        --probe shear --output projects/roman_kl/chains/fom_ladder/shear

**Step :three:**: Reproduce the 3×2pt forecast with the same short global ladder.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/roman_kl/tests/check_fom_convergence.py --mpi \
        --probe 3x2pt \
        --output projects/roman_kl/chains/fom_ladder/3x2pt

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/roman_kl/tests/check_fom_convergence.py --mpi \
        --probe 3x2pt \
        --output projects/roman_kl/chains/fom_ladder/3x2pt

Each run writes its derivative settings, selected columns and
estimates to `fisher/fom_accuracy.tsv` and to the settings files next
to it.

The [forecast notebook](../../EXAMPLE_EVALUATE1.ipynb) evaluates the
27-parameter cosmic-shear case, with dark-energy columns in the
physical $`w_0,w_a`$. The 3×2pt command runs the 37-parameter joint
forecast, whose sampled dark-energy coordinates are $`w_0,w_0+w_a`$.

## Appendix <a name="appendix"></a>

## :interrobang: FAQ: What do the terms of this guide mean? <a name="terms"></a>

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
- **IA, NLA, TATT**: intrinsic alignments (IA) are the alignments of
  galaxy shapes by the tidal field, which add to the lensing signal. NLA
  (nonlinear alignment) models them with an amplitude (`ROMAN_KL_A1_1`)
  and a redshift power-law index (`ROMAN_KL_A1_2`). TATT (tidal alignment
  and tidal torquing) adds a tidal-torquing amplitude (`ROMAN_KL_A2_1`),
  its index (`ROMAN_KL_A2_2`) and a density weighting (`ROMAN_KL_BTA_1`).
- **Limber, non-Limber, FKEM**: the Limber approximation projects the
  three-dimensional power spectrum with one wavenumber per distance; a
  non-Limber projection keeps the integral over wavenumber, with
  spherical Bessel functions. FKEM is the non-Limber method of Fang,
  Krause, Eifler and MacCrann ([arXiv:1911.11947](https://arxiv.org/abs/1911.11947)).
  The low-rank SVD engine, the galaxy-clustering projection of this
  project, approximates the galaxy power spectrum by a few separable
  terms (its rank) and projects each term exactly. The section
  [The non-Limber checks](#nonlimber_checks) explains both.
- **HMCode2020, EE2**: HMCode2020 is CAMB's model of the nonlinear matter
  power spectrum (`halofit_version: mead2020`); EE2, EuclidEmulator2, is
  an emulator of the gravity-only nonlinear matter power spectrum.
- **FAST-PT, CFASTPT**: the perturbation-theory calculation of the TATT
  and one-loop galaxy-bias terms; FAST-PT (FASTPT) is the Python
  implementation and CFASTPT the C one.
- **Focused and broad points**: focused points are joint draws of the
  cosmological and nuisance parameters inside the region allowed by the
  Fisher forecast; broad points are draws across the prior (the section
  [What the numerical selections measure](#numerical_selections)).
- **MCMC and postprocessing settings**: the MCMC settings are the
  numerical settings a chain (Markov chain Monte Carlo) runs with. The
  postprocessing settings are stricter settings applied after the
  chain, when its samples are evaluated again and reweighted (importance
  sampling).
- **w0waCDM, CPL**: ΛCDM with a dark-energy equation of state that
  changes with the scale factor $`a`$, $`w(a) = w_0 + w_a(1 - a)`$, the
  Chevallier–Polarski–Linder (CPL) form. ΛCDM is $`w_0 = -1`$, $`w_a = 0`$.
- **FoM**: the figure of merit of a Fisher forecast, the inverse area of
  the forecast ellipse of a parameter pair (the section
  [What the FoM measures](#fom_definition)).

## :interrobang: FAQ: How do I run the tests on a cluster? <a name="hpc_mpi_accuracy"></a>

[run_uofa.sbatch](run_uofa.sbatch) is an example SLURM script for the
University of Arizona (UofA) cluster: one exclusive node with all available memory
for 24 hours. Each socket runs 3 MPI ranks with 15 OpenMP threads each.
Its `#SBATCH` lines pin the maintainers' partition, qos and
account; pass other values as `sbatch` options when the cluster
needs them.

<a name="memory_estimate"></a>**Before you submit: check the memory.** The finest settings of the
tests allocate large tables in every MPI rank (the warning in
[Refinement for postprocessing](#native_integration_results)).
`estimate_memory.py` (in CosmoLike's `shared_test_units/`) reads the project's test settings, without building a model or starting
MPI, and prints the largest table estimate per rank and the total for
each rank count you give, against the memory of the machine.

**Step :one:**: Print the memory estimate of each rank count.

```bash
python external_modules/code/cosmolike_core/shared_test_units/estimate_memory.py projects/roman_kl --ranks 1 4 10 18 --memory-gib 450
```

`--memory-gib 450` is the memory of one node of the UofA example. Inside
a Slurm job the script reads the job's memory itself; on a laptop, omit
the option and it reads the memory available at start. A rank count
marked `OVER BUDGET` does not fit: use fewer MPI ranks, more OpenMP
threads per rank and a longer time limit. The estimate covers the
largest projection tables only, so leave room for CAMB, Python and the
other stages. On a laptop, even one rank may not fit the finest
settings: run those steps on a cluster.

**With a batch job:**

**Step :one:**: Check the scripts and saved inputs. From the main
`Cocoa/` directory with Cocoa activated (`source start_cocoa.sh`):

```bash
source projects/roman_kl/tests/data_vector/check_end_to_end.sh
```

**Step :two:**: Submit one job. Run one of these alternatives.

With the saved Fisher inputs:

```bash
sbatch projects/roman_kl/tests/data_vector/run_uofa.sbatch
```

With the Fisher summaries recomputed and the FoM screens
(`--with-fisher`):

```bash
sbatch projects/roman_kl/tests/data_vector/run_uofa.sbatch --with-fisher
```

**On an interactive node:**

**Step :one:**: Allocate one node with the same layout.

```bash
salloc --nodes=1 --ntasks=6 --ntasks-per-node=6 --ntasks-per-socket=3 \
  --cpus-per-task=15 --exclusive --mem=0 --time=24:00:00
```

**Step :two:**: Set six MPI ranks, 15 OpenMP threads per rank and one
BLAS thread.

```bash
export COCOA_RANKS=6 OMP_NUM_THREADS=15 OMP_DYNAMIC=FALSE \
  OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
  OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

**Step :three:**: Start the run from `Cocoa/`.

```bash
source projects/roman_kl/tests/data_vector/run_end_to_end.sh --with-fisher
```

**What you get.** Results go to
`chains/data_vector_tests/<job id>/`; the section
[How the run works](#how-the-run-works) explains the run folder,
`summary.txt` and resuming.

### Moving a run to a laptop

The run folder holds every record and figure, so a laptop can read the
results without the cluster.

**Step :one:**: On the cluster, from the activated `Cocoa/` folder,
pack the run folder (replace `JOB_ID` with the ID that `sbatch` prints).

```bash
tar -C projects/roman_kl/chains/data_vector_tests -cJf roman_kl_run_JOB_ID.tar.xz JOB_ID
```

**Step :two:**: Print the checksum of the archive.

```bash
sha256sum roman_kl_run_JOB_ID.tar.xz
```

**Step :three:**: On the laptop, from the activated `Cocoa/` folder, copy
the archive (`HOST` is the cluster login and `PATH_TO_COCOA` its
`Cocoa/` folder).

```bash
rsync -avP HOST:PATH_TO_COCOA/roman_kl_run_JOB_ID.tar.xz .
```

**Step :four:**: Check that the checksum matches the one printed in
Step :two:.

```bash
shasum -a 256 roman_kl_run_JOB_ID.tar.xz
```

**Step :five:**: Unpack it.

```bash
mkdir -p projects/roman_kl/chains/data_vector_tests
```

```bash
tar -C projects/roman_kl/chains/data_vector_tests -xJf roman_kl_run_JOB_ID.tar.xz
```

The run is then at `chains/data_vector_tests/JOB_ID/`.
Git does not track `chains/`.


## :interrobang: FAQ: What does this project's snapshot hold? <a name="frozen_copy"></a>

The shared checks (the CosmoLike core README, section "Frozen references and the race check")
describe how the snapshot is protected. Each `frozen_config_*.py`
stores a fully resolved Cobaya configuration and its evaluation
point. The YAML copies let users compare the snapshot with the live
examples.

**Table 24.** Saved files of the snapshot.

| Saved files under `frozen/` | Purpose |
| --- | --- |
| `frozen_config_example1.py`, `frozen_config_example2.py`, `frozen_config_example2_2x2pt.py` | Cosmic shear, 3×2pt and 2×2pt regressions |
| `frozen_config_emul2_example1.py`, `frozen_config_emul2_example2.py` | Hybrid-emulator shear and 3×2pt regressions |
| `data/` | Observed vectors, covariance, redshift distributions, masks and generated TATT and feedback vectors |
| `reference_chi2.json` | Reference fit χ² by model and variant |
| `nmodels_example2.npz`, `nmodels_focused_example2.npz` | Refined vectors and precision for [50 prior and 25 focused points](#nmodels_check) |
| `EXAMPLE_EVALUATE{1,2}.yaml`, `EXAMPLE_EMUL2_EVALUATE{1,2}.yaml` | Copies of the four example YAMLs |

The TATT shear and joint variants use the synthetic vectors in
`frozen/data/tatt_roman_kl_shear.dataset` and
`frozen/data/tatt_roman_kl_3x2.dataset`, respectively.
Why the TATT vector is generated (the CosmoLike core README, section "Frozen references and the race check").

## :interrobang: FAQ: How can maintainers refresh the snapshot? <a name="refreeze"></a>

A deliberate change of the data vectors, n(z), covariance, examples or
likelihood defaults requires a new snapshot. The file
`frozen/reference_chi2.json` also records when the references were
generated.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Rebuild the snapshot.

    python ./projects/roman_kl/tests/generate_frozen_reference.py --overwrite

The command deletes `frozen/` and rebuilds it from the project files.
It prints one reference $`\chi^2`$ per configuration and variant (eight
values) and rewrites the manifest. It does not write the baryonic-feedback
vectors of `test_matter_power.py`. It keeps the stored vectors of the
[N-random-models check](#nmodels_check). Regenerate the [two reference
archives](#nmodels_running) when their refined settings or input coordinates change. E5 reads its benchmark and joint point tables
from the separate `tests/fisher_reference/` directories.

**Step :two:**: Write the baryonic-feedback vectors.

    python ./projects/roman_kl/tests/generate_frozen_reference.py --baryons

The command evaluates each feedback model once, writes its vector and
dataset file under `frozen/data/`, and updates the checksums in the
manifest. Review the printed $`\chi^2`$ values of both steps before
you commit them. They become the references of the tests.

