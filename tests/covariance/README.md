# Covariance tests

## Table of contents

1. [Overview of the tests](#the_tests)
2. [Running the tests](#running)
3. [How much does the covariance change the forecast?](#convergence)
4. [Fourier covariance cap scan](#fourier_covariance_caps)
5. [Which errors can the component tests catch?](#checks)
6. [Reading a run and resuming it](#records)

## Overview of the tests <a name="the_tests"></a>

The shared test units README of Cosmolike Core, section "Covariance
tests", explains what these tests share with the other projects: the
covariance terms G, SSC and cNG, the commands, the fixed-derivative
forecast, the matrix checks, the goodness-of-fit comparison and the
records of a run. This guide calls it the shared section, names its parts
by their titles, and gives the Roman kinematic-lensing survey facts, results and the
Fourier cap scan.

The [data-vector tests](../data_vector/README.md) measure errors in the
mean prediction. These tests measure how numerical errors in the Fourier
3×2pt covariance change the constraints on cosmological parameters. The
run compares three numerical profiles of the covariance (MCMC, Midpoint
and Postprocessing) and two finer halo integrals added to Postprocessing,
with one set of derivatives and the same simulated noise. The results are
advisory: no threshold selects a setting, and the covariance used for
inference stays unchanged.

## Running the tests <a name="running"></a>

First compile the project with covariance support
([build instructions](../../README.md#computing_covariances)). The full
run requires a build with the covariance SVD bindings; recompile after
updating the shared core. Run the commands of the shared test units
README of Cosmolike Core, section "Running the covariance tests", with
`COCOA_PROJECT=roman_kl`.

The runs write into the project's `projects/roman_kl/chains/` folder; the
paths below start at `chains/`. On a cluster, follow the shared section's
FAQ "How do I run the covariance tests on a cluster?" with the same key.
This project's [UofA example](run_uofa.sbatch) asks for one node for
five hours: ten MPI ranks with nine threads each, five per socket,
compute the derivatives, and two ranks with 45 threads each build the
matrices and run the [cap scan](#fourier_covariance_caps).

## How much does the covariance change the forecast? <a name="convergence"></a>

### Hold the data-vector derivatives fixed

The [accuracy driver](check_accuracy.py) computes the full 3×2pt
derivative matrix once, in 37 columns, at the **Highest** setting of
the [data-vector Fisher ladder](../check_fom_convergence.py), with both
non-Limber early exits off:

    accuracyboost: 3
    integration_accuracy: 2
    nonlimber_accuracyboost: 32
    CAMB AccuracyBoost: 3
    CAMB k_per_logint: 75

The [3×2pt Evaluate model](../../EXAMPLE_EVALUATE3.yaml) has a neutrino
mass of 0.06 eV and varies both dark-energy coordinates around ΛCDM. The
[production covariance](../../covariance/README.md) uses its own
fiducial, with massless neutrinos and zero intrinsic alignment. The
shared section, "Holding the data-vector derivatives fixed", explains why
only the relative FoM changes measure numerical accuracy.

### Which numerical settings change?

The [profile reader](accuracy_profiles.py) starts with the resolved
[3×2pt MCMC configuration](../baseline_yamls/mcmc/EXAMPLE_MCMC3.yaml).
It verifies the selected combined case in the
[data-vector accuracy record](../data_vector/figures/accuracy_diagnostic/diagnostic.json):
`native L2(1,1,1) + raised other controls`. The record prints the numerical
controls that actually ran. The unraised `native L2(1,1,1)` case is not the
Postprocessing endpoint. Midpoint averages the two endpoints; its
data-vector accuracy has not been measured. The selected diagnostic uses
one fiducial, so its Postprocessing label does not certify a broad-prior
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

**How to read Table 1.** Accuracy increases from left to right. The last
five rows set the CAMB calculation and the rows above them the CosmoLike
one; the shared section, "The three profiles and the halo refinements",
says what each control does. One Gaussian radial rule serves every galaxy
and shear pair, so the likelihood's separate shear, galaxy–shear and
clustering multipliers, and its `native L2(1,1,1)` integration setting, are
not covariance controls. The native power-redshift refinement stays at
1 in all three profiles.

The non-Gaussian grid keeps its production log-multipole spacing and
signal cutoff, and the Gaussian covariance keeps the production
non-Limber cutoff and its own FFTLog grid. The likelihood's FKEM and
clustering grids use separate cutoffs and radial bases, so its
`nonlimber_accuracyboost=4` is not transferred to the covariance. At
Midpoint, CAMB computes the power spectrum to `max(30, 23.75 × 2) = 47.5` inverse Mpc:
the larger of the input `kmax` and `kmax_boltzmann` times the table
boost.

### How much does the halo quadrature matter?

The three profiles of Table 1 all use 96 halo nodes. Two more covariances
repeat Postprocessing with only `integration_accuracy_halo` raised. The
shared section, "The three profiles and the halo refinements", lists what
this control refines and how to read each pair.

**Table 2.** The halo check reuses the Postprocessing matrix from Table 1
and adds two finer integration rules.

| Matrix | Halo level | Nodes per radial, mass and tree panel | Tree panels |
| --- | ---: | ---: | ---: |
| `postprocessing` | 0 | 96 | 20 |
| `halo_128` | 1 | 128 | 21 |
| `halo_256` | 2 | 256 | 22 |

### Check the covariance before solving

The Fourier matrix has 2,200 rows: 20 bands over 55 source pairs,
45 galaxy–shear pairs and 10 galaxy-clustering bins. Its integer bands
cover multipoles 20–4000. The likelihood evaluates logarithmic band centers;
the covariance averages over the integer multipoles in each band. The
[3×2pt mask](../frozen/data/ones.mask) retains 2,200 rows. The test checks
centers, rounded band edges and pair identities before selecting both
axes of every covariance component. The survey has 55 excluded galaxy–shear pairs.

The shared section, "Checking the covariance before solving", lists the
matrix checks; a nonpositive mode in the total stops the test.

### Read the FoM comparison

The run reports the signed changes of the three FoMs that the shared
section, "Reading the FoM comparison", defines: $`(w_0,w_a)`$, and
$`(10^9A_s,\Omega_m)`$ with dark energy free and in ΛCDM. A run writes
them for the six pairs of covariances, with the largest change of a
marginalized error, to `convergence.md` and `convergence.json` in its
folder.

### Would the same data pass a goodness-of-fit check?

Every covariance scores the same Gaussian mocks, drawn from
Postprocessing. The reference $`\chi^2`$ distribution has 2,200 degrees
of freedom, one per retained row. The shared section, "The
goodness-of-fit comparison", defines the statistic, the probability to
exceed (PTE) and the component replacements, which look for changes of
G, SSC and cNG that cancel in the total.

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

In the run folder, read `fourier_covariance_scan.json` for controls,
per-cap metrics, eigenvalue checks and signed FoM and correlation
changes. `fourier_covariance_scan.tsv` lists the three engines and their
requested and effective caps. The step log is `logs/fourier_caps.log`.

## Which errors can the component tests catch? <a name="checks"></a>

The component tests check single covariance terms on small test surveys.
The shared section, "Which errors can the component tests catch?", pairs
each test file of this folder with the error it catches. This project
adds the [nonlinear SVD tests](test_covariance_svd.py) of the
[cap scan](#fourier_covariance_caps), and the
[forecast test](test_forecast.py) runs the project forecast check of the
Cosmolike Core README with the project's covariance adapter.

## Reading a run and resuming it <a name="records"></a>

Each run keeps its records in `chains/covariance_tests/<run>`; the FoM
and goodness-of-fit results are in `convergence.md` and
`convergence.json` there, and the cap scan writes the files named in
the [cap scan](#fourier_covariance_caps). Run the commands of the shared
test units README of Cosmolike Core, section "Reading a run and resuming
it", with `COCOA_PROJECT=roman_kl`.
