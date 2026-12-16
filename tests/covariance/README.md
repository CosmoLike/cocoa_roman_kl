# Covariance tests

## Table of contents

1. [Overview of the tests](#the_tests)
2. [Running the tests](#running)
3. [How much does the covariance change the forecast?](#convergence)
4. [Fourier covariance cap scan](#fourier_covariance_caps)
5. [Which errors can the component tests catch?](#checks)
6. [Reading a run and resuming it](#records)
7. [Appendix · Running on a cluster](#cluster)

## Overview of the tests <a name="the_tests"></a>

A predicted data vector tells us the mean signal in each bin. The covariance
tells us how much the measurements fluctuate together. A small error in a
correlation between two bins can matter if their difference is measured
precisely. The [data-vector tests](../data_vector/README.md) measure errors
in the mean. This suite asks how errors in the covariance affect the
constraints on cosmological parameters.


**Start with the [three profiles](#convergence).** The run compares MCMC,
Midpoint and Postprocessing, then repeats Postprocessing twice with finer
halo integrals. All five covariances use one set of derivatives and the
same simulated noise. The original Postprocessing covariance supplies the
noise and the 96-node baseline for the halo check.
The results are advisory. No accuracy threshold selects a setting, and
the runner leaves the covariance used for inference unchanged.

## Running the tests <a name="running"></a>

From the activated `Cocoa/` directory, first follow the
[build instructions](../../README.md#computing_covariances). The explicit runner
requires a build with the covariance SVD bindings. Recompile after
updating the shared core. Standalone pytest skips the optional sector
when the project was compiled without it.

**Check the installation and inputs without computing a full covariance.**

```bash
source projects/roman_kl/tests/covariance/check_end_to_end.sh
```


**Budget for the full run.** The input check skips the full derivative
calculation and all five matrices. The full run computes the derivatives
once. MPI ranks then build complete matrices concurrently. Times in
this run describe the cost under that allocation. Measure production
performance separately on a quiet machine, one profile at a time.

**Run the component tests and the complete accuracy comparison.** Set the
MPI rank and OpenMP thread counts for the machine. For example, on ten cores
use the following settings.

```bash
export COCOA_RANKS=2 OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE
```

```bash
source projects/roman_kl/tests/covariance/run_end_to_end.sh
```

The runner uses one BLAS thread per process and enables the slower halo
checks. For a standalone run, add `COCOA_HALO_SLOW=1` to the pytest
command to include those checks.

**Run just the component tests and the small numerical checks.**

```bash
python -m pytest projects/roman_kl/tests/covariance
```

## How much does the covariance change the forecast? <a name="convergence"></a>

### Hold the data-vector derivatives fixed

The [accuracy driver](check_accuracy.py) computes the full 3×2pt derivative
matrix once. Each column gives the change of the mean data vector for a
small change in one cosmological or nuisance parameter. The run keeps the
columns, parameter names, scale-cut indices, finite-difference steps and
Gaussian prior widths in `derivatives/fisher.npz`.

The 37 columns use the [data-vector Fisher ladder](../check_fom_convergence.py)
at **Highest**. CosmoLike uses `accuracyboost=3`, `integration_accuracy=2`
and `nonlimber_accuracyboost=32`. Both non-Limber early exits are off.
CAMB uses `AccuracyBoost=3` and `k_per_logint=75`. The [3×2pt Evaluate model](../../EXAMPLE_EVALUATE3.yaml) has a neutrino mass of
0.06 eV and varies both dark-energy coordinates around ΛCDM. The run uses
the full five-point derivative calculation for all columns. It does not
substitute the subset used to estimate stability in the data-vector test.

The derivative and covariance calculations keep their respective fiducials fixed. The derivatives measure the
response of the survey observables at the data-vector benchmark. The
[production covariance](../../covariance/README.md) uses its own fiducial,
massless neutrinos and zero intrinsic alignment. The same derivative matrix
and the same covariance physics enter each row. Use the **relative FoM
changes** to judge numerical accuracy. The absolute FoMs combine two
fiducials and should not be quoted as a survey forecast.


### Which numerical settings change?

The [profile reader](accuracy_profiles.py) starts with the resolved
[3×2pt MCMC configuration](../baseline_yamls/mcmc/EXAMPLE_MCMC3.yaml).
It verifies the selected combined case in the
[data-vector accuracy record](../data_vector/figures/accuracy_diagnostic/diagnostic.json):
`native L2(1,1,1) + raised other controls`. The record prints the numerical controls that actually ran.
The unraised `native L2(1,1,1)` case is not the Postprocessing endpoint. Midpoint
averages the two endpoints; its data-vector accuracy has not been measured.
These are advisory covariance trials. The selected diagnostic uses one
fiducial, so its Postprocessing label does not certify a broad-prior
postprocessing setting. No production YAML is changed.

**Table 1.** The three inputs share the production survey, noise and
[base integration settings](../../covariance/default.yaml). The Gaussian
Limber rule is common to every galaxy and shear pair. The covariance's
Fourier bands, signal cutoff and non-Limber correction stay fixed.

| Setting | MCMC | Midpoint | Postprocessing |
| --- | ---: | ---: | ---: |
| Shared core table factor `core_accuracyboost` | 1 | 2 | 3 |
| Gaussian radial level `integration_accuracy_limber` | 1 | 2 | 3 |
| Gaussian nodes per radial panel | 128 | 256 | 512 |
| Halo level `integration_accuracy_halo`, inherited | 0 | 0 | 0 |
| Signal cutoff `ell_max` | 100,000 | 100,000 | 100,000 |
| Fourier measurement bands | 20 | 20 | 20 |
| Covariance last corrected multipole `nonlimber_lmax` | 4,000 | 4,000 | 4,000 |
| Covariance FFTLog distance factor | 2 | 2 | 2 |
| FFTLog distance samples | 8,193 | 8,193 | 8,193 |
| CAMB `AccuracyBoost` | 1.05 | 1.525 | 2 |
| CAMB `k_per_logint` | 10 | 30 | 50 |
| CAMB input `kmax` in inverse Mpc | 10 | 30 | 50 |
| Likelihood `kmax_boltzmann` in inverse Mpc | 7.5 | 23.75 | 40 |
| Effective CAMB range in inverse Mpc | 10 | 47.5 | 120 |

The covariance uses a **single radial rule for all galaxy and shear
pairs**. With common positive weights and nonnegative power, the baseline
Limber field matrix is a sum of weighted outer products. This keeps every
linear combination of fields at nonnegative variance. The covariance
cannot import the data-vector's separate shear, galaxy–shear and
clustering quadrature multipliers. The `native L2(1,1,1)` integration
setting stays in the measured record; it is not a covariance control.
The native power-redshift refinement stays at 1 in all three profiles.

The global covariance `accuracy_boost` stays at 1. Increasing it would also
change the survey mask cutoff, power interpolation and response step. The
non-Gaussian grid retains its production log-multipole spacing and signal
cutoff. The Gaussian covariance keeps the production non-Limber cutoff and
its own FFTLog grid. The likelihood's FKEM and clustering grids use
separate cutoffs and radial bases, so its `nonlimber_accuracyboost=4` is
not transferred to the covariance. The covariance applies its correction
without the likelihood's early exits.

The CAMB request uses the larger of the input `kmax` and the product of
`kmax_boltzmann` and the data-vector table boost. At Midpoint this gives
`max(30, 23.75 × 2) = 47.5`. Each run checks the transfer range,
sampling, lensing scale, neutrino content and nonlinear prescription read
back from CAMB. The effective range is applied once.

### How much does the halo quadrature matter?

The three profiles in Table 1 all use 96 halo nodes. Agreement between
them alone tells us little about the error from integrating over halo
mass. Two more calculations repeat Postprocessing with only
`integration_accuracy_halo` changed.

**Table 2.** The halo check reuses the Postprocessing matrix from Table 1
and adds two finer integration rules.

| Matrix | Halo level | Nodes per radial, mass and tree panel | Tree panels |
| --- | ---: | ---: | ---: |
| `postprocessing` | 0 | 96 | 20 |
| `halo_128` | 1 | 128 | 21 |
| `halo_256` | 2 | 256 | 22 |

This control refines the radial projections for SSC and cNG, the halo
mass integrals and the tree-level angular integral together. Gaussian
Limber integration stays at 512 nodes per panel. The band operators
keep their 96-node rule. CAMB, the non-Limber grid and all survey
inputs stay fixed. The Gaussian matrices must agree entry by entry.

Read the 96-to-256 change for the effect of refining the production halo
rule, and the 128-to-256 change for whether further refinement still moves
the forecast. The 96-to-128 comparison helps identify nonmonotonic
changes. The test reports all three differences without choosing a level.

### Check the covariance before solving

The total is the sum of the Gaussian term (G), super-sample covariance
(SSC) and connected non-Gaussian term (cNG). G describes fluctuations from
pairwise field correlations and noise. SSC accounts for fluctuations of the
background density over the footprint. cNG accounts for correlations of
four fields that cannot be reduced to products of pairs.

The Fourier matrix has 2,200 rows: 20 bands over 55 source pairs,
45 galaxy–shear pairs and 10 galaxy-clustering bins. Its integer bands
cover multipoles 20–4000. The likelihood evaluates logarithmic band centers;
the covariance averages over the integer multipoles in each band. The
[3×2pt mask](../frozen/data/ones.mask) retains 2,200 rows. The test checks
centers, rounded band edges and pair identities before selecting both
axes of every covariance component. The survey has 55 excluded galaxy–shear pairs.

Each component must be finite and symmetric. Their sum must reproduce the
total. The full total and the submatrix retained after scale cuts must admit
a Cholesky factorization after scaling to unit diagonal. A negative mode in
cNG alone can be physical. A nonpositive mode in the total stops the test.
No mode is clipped and no diagonal term is added to make the solve succeed.

### Read the FoM comparison

For the retained covariance $`C`$, the fixed derivative matrix $`J`$ and
the Gaussian prior precision $`P`$, the calculation solves $`CX=J`$ and
forms

$$
F = J^\mathsf{T} X + P, \qquad
\mathrm{FoM}(a,b) = \frac{1}{\sqrt{\det[(F^{-1})_{a,b}]}} .
$$

The two-parameter submatrix is taken **after** marginalizing over the other
parameters. Inverting only the two target rows and columns would hold the
other parameters fixed. The calculation reports the dark-energy pair
$`(w_0,w_a)`$ and the amplitude–matter pair $`(10^9 A_s,\Omega_m)`$ with
dark energy free and fixed. For the fixed ΛCDM case, remove the two
dark-energy rows and columns from $`F`$ before solving for parameter errors.


For each pair of profiles A and B the signed percentage change is
$`100(\mathrm{FoM}_B/\mathrm{FoM}_A-1)`$. A positive change means a
smaller forecast ellipse with B. The same area can describe very
different ellipse shapes. The JSON record also gives each marginalized
error and the two variance ratios along the principal directions of
change. A ratio of one means unchanged variance in that direction.

### Would the same data pass a goodness-of-fit check?

The run draws 10,000 Gaussian residuals from the retained Postprocessing
covariance with seed 137. Each profile scores exactly the same residuals.
For a residual $`r`$ and candidate covariance $`C`$, the statistic is

```math
\chi^2 = r^{\mathsf T} C^{-1} r .
```

The cosmology is known and held fixed. No parameter was fitted to the
residuals, so the reference chi-square distribution has 2,200 degrees of
freedom. The probability to exceed (PTE) is the fraction of that reference
distribution above the observed statistic. Under the generating covariance
the PTE is uniform. A covariance that understates scatter tends to give
larger chi-square values and smaller PTEs.

The report counts how often the PTE falls below 0.05 or 0.01 and how
often the same observation changes sides between two profiles. These
fractions describe the mocks. They do not determine whether the code passes.

To look for cancellation, replace just G, SSC or cNG in Postprocessing by
the corresponding term from MCMC or Midpoint. For each halo refinement,
replace SSC and cNG separately. The Gaussian term is already identical.
Each comparison reuses the saved arrays, derivatives and noise. If a
mixed total is indefinite, the record explains why that diagnostic is
unavailable. All five computed totals must still pass the matrix checks.

## Fourier covariance cap scan <a name="fourier_covariance_caps"></a>

The [end-to-end runner](run_end_to_end.sh) runs `fourier_caps` after saving
the MCMC matrix and before the five-matrix comparison. It keeps the MCMC
CAMB inputs, one common Gaussian Limber radial rule, fixed derivatives and
priors. It reuses the saved MCMC super-sample (SSC) and connected
non-Gaussian (cNG) components. Only the Gaussian non-Limber field spectra
change. The scan computes one all-pairs spectrum through the last measured
integer multipole for each engine, then applies caps 800, 1200, …, 4800
and the requested reference 5000. It includes the native FKEM cap 4000.

The [nonlinear SVD tests](test_covariance_svd.py) check the galaxy auto
and cross spectra against a direct spherical-Bessel integral and verify
that galaxy–shear and shear–shear values stay unchanged.

The engines are full FKEM, SVD rank 2 for every galaxy-clustering (gg)
auto- and cross-pair, and SVD rank 16 for the same pairs. Galaxy–shear
(gs) stays FKEM in all three. Each cap gives its own marginalized FoM,
parameter errors and correlation diagnostics with the **same** derivatives.
The report compares each engine with its own cap-5000 row and with SVD16
at cap 5000. Differences between engines include the finite-rank
approximation and the model of unequal-time power. A flat cap sequence
alone does not establish rank accuracy.
The [data-vector cap scan](../data_vector/README.md#fourier_cap_scan) tests
mean predictions separately.

The 20 Fourier bands end at integer multipole **4000**, inclusive. A cap
at or above 4000 has the same measured Gaussian spectrum here; equality
from 4000 through 5000 is a coverage check. The scan checks the saved
MCMC FKEM Gaussian matrix against its replay, tests field-spectrum
symmetry and positive observed field eigenvalues, and requires each
retained total covariance to pass the FoM solve. It records the smallest
signal and observed field eigenvalues, including any negative signal
mode. These checks do not certify the physical SSC/cNG approximation.
The SVD scan is restricted to linear galaxy bias, zero lens magnification,
zero RSD, zero intrinsic alignment and massless neutrinos.

Read `fourier_covariance_scan.json` for controls, per-cap metrics, eigenvalue
checks and signed FoM and correlation changes. `fourier_covariance_scan.tsv`
lists the three engines and their requested and effective caps. The step
log is `logs/fourier_caps.log`. The full runner uses 10 MPI ranks × 9
threads for derivatives and two ranks × 45 threads for matrices and this
scan in the [UofA example](run_uofa.sbatch). To continue an interrupted
run, use the [`--resume` command](#records).

## Which errors can the component tests catch? <a name="checks"></a>

**Table 3.** The smaller cases make it possible to check a physical
identity, change a single option or compute an independent answer.

| If the result looks wrong | What the test compares | Test file |
| --- | --- | --- |
| Changing a Gaussian setting shifts the halo terms | Separate Limber and halo refinements, including low multipoles and thread agreement | [Shared radial rules](test_gaussian_limber.py) |
| A factor of two or a noise term appears twice | Gaussian field pairings, shape and count noise, integer multipole weights and white-noise limits | [Primitives](test_covariance_primitives.py) |
| A broad angular bin changes at high multipoles | Full-sky bin averages against polynomial identities and an independent antiderivative | [Projection operators](test_covariance_operators.py) |
| Changing the mask changes the noise unexpectedly | Full-sky and circular footprints, pair area and mask resolution | [Mask](test_covariance_mask.py) |
| The lowest multipoles disagree | FFTLog transforms against analytic integrals, then all-pairs non-Limber spectra against direct spherical-Bessel sums | [FFTLog](test_covariance_fftlog.py), [non-Limber](test_covariance_nonlimber.py) |
| Switching the alignment model changes an unrelated term | The TATT limit at zero tidal torquing, B-mode signs, and invariance of SSC and cNG under Gaussian-only changes | [Intrinsic alignment](test_covariance_ia.py) |
| A low-mass cutoff moves the prediction | Independently summed halo integrals and the low-mass extrapolation of the mass-weighted bias integral against a deeper finite integral | [Halo model](test_covariance_halo.py), [Wynn extrapolation](test_wynn_cosmologies.py) |
| A connected term has the wrong sign or units | Perturbative diagrams, exchanges of the two pairs and high-precision angular integrals | [Perturbation theory](test_covariance_perturbation.py) |
| Off-diagonal correlations disappear | Footprint harmonics, background-density responses, mean subtraction and correlated redshift slices | [Super-sample covariance](test_covariance_ssc.py) |
| Moving between real and Fourier space changes the row order | Dense sums, band rebinning on both axes, packed input and scale cuts applied to the same rows of each component | [Survey assembly](test_covariance_survey.py) |
| Repeating a call changes the answer | Ownership of input and returned arrays, nested interpolation nodes and results across thread counts | [Compiled wrappers](test_covariance_wrappers.py) |
| A command-line setting seems to be ignored | Explicit YAML overrides, independent grid controls, rejection of unsupported inputs and production versus notebook calculations | [Command line](test_command_line.py), [notebook tools](test_notebook_tools.py) |
| An apparently stable FoM hides a bad calculation | Permuted labels, wrong totals, indefinite covariances, incorrect marginalization and a change visible only after joint refinement | [FoM checks](test_fom_accuracy.py) |

The production and notebook comparison uses a small subset of observables.
Several kernel tests use artificial two-bin surveys defined in
[survey_inputs.py](survey_inputs.py) and [halo_inputs.py](halo_inputs.py).
Those calculations isolate individual terms. Table 1 uses the full survey
and its likelihood mask.

## Reading a run and resuming it <a name="records"></a>

The runner prints the folder under `projects/roman_kl/chains/covariance_tests/`.
It keeps the current calculation separate from the covariance installed in
the likelihood.

**Table 4.** Each run keeps its inputs, matrices and comparison reports together.

| Record inside the run | What to look for |
| --- | --- |
| `summary.txt` | Project and core commits, status and elapsed seconds of each step. Status 0 means success. |
| `logs/<step>.log` | Complete output, including the failing test and assertion. |
| `plan.json` | The derivative setting, input hashes and resolved grids for all five matrices. |
| `derivatives/inputs.json` | The parameter center, native controls, retained rows and derivative archive digest. |
| `matrices/` | G, SSC, cNG, total, coordinates and controls for each trial. |
| `convergence.tsv` and `convergence.md` | FoMs, mean chi-square, PTE fractions and separate setup and construction times. |
| `convergence.json` | Signed shifts and variance ratios for six pairs, paired noise tests and ten component replacements. |
| `fourier_covariance_scan.json` and `.tsv` | Advisory Gaussian cap and gg-engine comparison with the MCMC SSC/cNG and fixed derivatives. |

Use the printed run folder in place of `RUN_FOLDER`. A completed derivative
step is reused after verifying the input hashes, including the dataset and
mask. A changed plan requires a fresh run. The runner checks the contents
of each saved matrix before reusing it.

```bash
source projects/roman_kl/tests/covariance/run_end_to_end.sh --resume RUN_FOLDER
```

## Appendix · Running on a cluster <a name="cluster"></a>

The [UofA example](run_uofa.sbatch) uses one node. The 10 MPI ranks each
use nine threads for derivatives. A second preflight checks the matrix
layout of one rank per socket with 45 threads each. Rank 0 builds
`halo_256`. Rank 1 builds `halo_128`, Postprocessing, Midpoint and MCMC.
Submit the job in two steps, starting with the quick checks of
[Running the tests](#running). They need the covariance build and
compute no covariance, so a long job never stops on a mistake that
they catch.

**Step one:** Start a short interactive job on a compute node. Use the
partition and account lines of the [UofA example](run_uofa.sbatch).

```bash
salloc --nodes=1 --ntasks=1 --cpus-per-task=4 --time=00:30:00
```

**Step two:** In that job, from the activated `Cocoa/` directory, run
the quick checks and submit. `&&` submits the job only when every check
passes.

```bash
source projects/roman_kl/tests/covariance/check_end_to_end.sh &&
sbatch projects/roman_kl/tests/covariance/run_uofa.sbatch
```
