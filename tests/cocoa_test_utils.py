"""Project data of the roman_kl tests, bound to the shared Cocoa test machinery.

The machinery lives in external_modules/code/cosmolike_core/shared_test_units/:
frozen-state verification, the chi2 pipeline, the worker subprocesses
(each test quantity is computed in a fresh Python process, because the
compiled cosmolike interface keeps the data-vector dimensions in C
global variables), the race and baryon checks, the CFASTPT-vs-FASTPT
and Halofit-vs-EE2 comparisons and the terminal reports. Its module
docstring explains each of them.

This file is the project "shim", a thin module that adapts the shared
code to one project. It holds what belongs to roman_kl alone: the
EXAMPLES table (the non-emulated configurations, their EMUL2 emulator
versions, and the synthetic NLA dataset each of them evaluates), the
TATT point, the accuracy knobs, the CFASTPT-vs-FASTPT comparison
settings, and two report printers used only by test_emul2.py. It builds
one shared_test_units.CocoaTestHarness from that data and gives the
harness methods module-level names, which the test modules, conftest.py,
the worker subprocesses and generate_frozen_reference.py import from
here.

The frozen state: everything a test evaluates lives under tests/frozen/
(complete cobaya configurations, data files, reference chi2 values),
pinned byte for byte by the SHA-256 digests in
tests/manifest_sha256.json and verified before any model is built.
Refreshing it is a deliberate maintainer step:
generate_frozen_reference.py --overwrite.

roman_kl specifics: the data vectors hold Fourier-space spectra C_l in
20 bands from l = 20 to 4000. example1 is cosmic shear; example2 is the
3x2pt analysis, whose galaxy-galaxy lensing keeps only the 45
lens-source pairs with the source bin behind the lens bin (the first
pair, [0, 0], is excluded). Both frozen configurations fix the
intrinsic-alignment amplitude A1 to 0 (see TATT_POINT).
"""

import os
import sys

# ---- tests/ paths -----------------------------------------------------------

# Everything the tests read or write lives relative to this folder, so
# the tests work no matter which directory pytest is launched from
# (__file__ is this module's own path; dirname strips the file name).
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))

# ---- the shared machinery ---------------------------------------------------

# The import is path-based (tests/ is three levels below Cocoa/, which
# holds external_modules/code/cosmolike_core) so it works before
# start_cocoa.sh's python-path setup runs; insert(0, ...) puts the folder
# first on Python's module search path.
_CORE_DIR = os.path.abspath(
    os.path.join(
        TESTS_DIR,
        "..",
        "..",
        "..",
        "external_modules",
        "code",
        "cosmolike_core",
    ),
)
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)
import shared_test_units as _cct
from shared_test_units import baseline_yamls as _cct_baseline
# Resolve the run's copy without creating folders when a check only
# reads inputs. The writers create directories when they save files.
_RUN_TESTS = _cct_baseline.run_tests_dir() or TESTS_DIR
FROZEN_DIR = os.path.join(_RUN_TESTS, "frozen")
MANIFEST_FILE = os.path.join(_RUN_TESTS, "manifest_sha256.json")
REFERENCE_FILE = os.path.join(FROZEN_DIR, "reference_chi2.json")
# shared_test_units.suites holds the factories that build whole shared
# test classes bound to this module; the project's test files assign
# their return values to the module-level names pytest collects
from shared_test_units import suites as _cct_suites
# shared_test_units.freeze is the shared machinery behind the
# maintainer tool generate_frozen_reference.py
from shared_test_units import freeze as _cct_freeze

# ---- the project data ------------------------------------------------------

# The TATT (Tidal Alignment and Tidal Torquing, an intrinsic-alignment
# model with second-order tidal terms) tests replace these values in the
# frozen point. With the power-law redshift evolution of the frozen
# configurations (IA_redshift_evolution 3), A2_1 is the tidal-torquing
# amplitude A2, A2_2 its redshift exponent, and BTA_1 the density
# weighting b_TA. Both frozen configurations fix A1 = 0: their NLA tests
# carry no intrinsic alignment at all, and under TATT only the A2 terms
# carry signal, because every b_TA term is multiplied by A1.
TATT_POINT = {
    "ROMAN_KL_A2_1": 0.05,
    "ROMAN_KL_BTA_1": 0.05,
    "ROMAN_KL_A2_2": -1.51541,
}

# Which example generated each TATT data vector. The TATT variants
# evaluate against data vectors generated with TATT at the fiducial
# point. Reason: against an NLA-based vector the TATT chi2 sits away from
# its minimum, where it responds linearly (not quadratically) to tiny
# numerical changes, and harmless rounding-level shifts would then eat
# much of the 0.2 chi2 band the reference tests allow. The two examples
# use different data sets, so each gets its own generated vector; the
# 2x2pt configuration shares example2's. No code reads this table
# (SYNTHETIC_VECTORS below drives the generator); it records the pairing.
TATT_GENERATORS = {
    "tatt_roman_kl_shear.dataset": "example1",
    "tatt_roman_kl_3x2.dataset": "example2",
}

# A chi2 reference must sit at its minimum, where it responds
# quadratically to tiny numerical changes; any offset between a shipped
# modelvector and the current code makes the chi2 respond linearly, and
# every chi2 comparison (reference or accuracy alike) comes out
# inflated. The NLA variants therefore evaluate against synthetic data
# vectors generated with the default (NLA) model at the fiducial during
# the freeze, one per data set, like the TATT vectors. Each entry maps
# a dataset file the generator writes to (the example that generates
# it, True for the TATT model).
SYNTHETIC_VECTORS = {
    "synthetic_roman_kl_shear.dataset": ("example1", False),
    "synthetic_roman_kl_3x2.dataset": ("example2", False),
    "tatt_roman_kl_shear.dataset": ("example1", True),
    "tatt_roman_kl_3x2.dataset": ("example2", True),
}

# High-accuracy settings for the accuracy advisory checks
# (test_accuracy.py). This is a Fourier-space project: there is no
# lmax likelihood option (the ell range lives in the dataset), so
# unlike the real-space projects the block carries no lmax key.
HIGH_ACCURACY_LIKELIHOOD = {
    # boost 3 is the highest value that stays healthy in every project
    # scanned (desy1xplanck breaks down above it), so the all-knobs
    # check compares the default against 3; the one-at-a-time scan
    # keeps 5 as a deliberate stress knob
    "accuracyboost": 3.0,       # default 1.0
    "internal_accuracyboost": 2.0, # default 1.0 (denser convolution grid)
    "integration_accuracy": 10,  # default 0
    "kmax_boltzmann": 40.0,     # default 7.5
}

# The one-at-a-time scan of test_accuracy.py: each entry is (label,
# likelihood overrides, camb extra_args overrides), evaluated alone on
# the example2 NLA configuration before the all-knobs checks, so a
# large all-knobs delta can be attributed to the knob causing it. The
# accuracyboost=5 entry is a stress knob: it goes beyond what measuring
# the default numerics needs and exposes tables whose size a large boost
# overflows (desy1xplanck breaks down above boost 3).
# Investigation order when several knobs move the chi2: raise the
# cosmolike accuracyboost first (cheap), then camb k_per_logint, and
# only then camb AccuracyBoost (expensive at run time): an apparent
# CAMB sensitivity can come from unresolved cosmolike-side resolution,
# so the cheap knobs are settled before the expensive one is blamed.
# kmax_boltzmann and camb kmax are one physical cutoff seen from the two
# sides, so the scan moves them together.
ACCURACY_KNOBS = [
    (
        "accuracyboost -> 3",
        {"accuracyboost": 3.0},
        {},
    ),
    (
        "accuracyboost -> 5 (stress)",
        {"accuracyboost": 5.0},
        {},
    ),
    (
        "internal_accuracyboost 1->2",
        {"internal_accuracyboost": 2.0},
        {},
    ),
    (
        "integration_accuracy -> 10",
        {"integration_accuracy": 10},
        {},
    ),
    (
        "kmax_boltzmann -> 40 + camb kmax -> 50",
        {"kmax_boltzmann": 40.0},
        {"kmax": 50.0},
    ),
    (
        "camb AccuracyBoost -> 2",
        {},
        {"AccuracyBoost": 2.0},
    ),
    (
        "camb k_per_logint -> 50",
        {},
        {"k_per_logint": 50},
    ),
]

# The N-random-models check (test_ax99_nmodels in data_vector/
# test_accuracy.py) compares default and high-accuracy predictions at 50
# points drawn from a prior. NMODELS_CURRENT_PRIOR = True draws them from
# the current evaluation yaml of the listed example (its "provenance"
# below, the 3x2pt NLA analysis EXAMPLE_EVALUATE2.yaml), with every sampled
# prior and joint prior cut of that yaml. NMODELS_EXAMPLES pairs the
# EXAMPLES key with the label printed on the report and the figure. No
# NMODELS_LIMIT is set, so the check reports its deltas without a bound.
NMODELS_CURRENT_PRIOR = True
NMODELS_EXAMPLES = (("example2", "Roman kinematic lensing - 3×2pt"),)
# The fixed table retains 31 prior-valid rows and replaces the other 19
# using seeds 187 through 205. It is independent of the reference vectors,
# so regenerating those vectors does not redraw the tested parameters.
NMODELS_POINT_TABLES = {
    "example2": (
        "nmodels_points_example2.npz",
        "427b4b7fdb346ce11a9872a07ae391189ccae3991e46d0cf7acb6480406cbddc",
    ),
}
# At fixed dark energy, vary all 35 sampled coordinates inside the joint
# 95% Fisher ellipsoid and the analysis priors. Each of these 25 draws
# must satisfy the prediction-distance test against its refined vector.
NMODELS_FOCUSED_POINT_TABLES = {
    "example2": (
        "nmodels_focused_example2.npz",
        "5647febeb3585e7608aab5cc55be6048c4e2483e0a3b67c7092d06b9948ff9ff",
    ),
}
# These pinned rows use the archived joint 95% draw procedure.
NMODELS_ARCHIVED_FOCUSED = True
# Only the standalone cost diagnostic takes its timing row from this
# archived, file-pinned joint 95% bank.
ACCURACY_DIAGNOSTIC_ARCHIVED_TIMING = True

NATIVE_SCAN_CAMB = {
    "AccuracyBoost": 1.05,
    "k_per_logint": 10,
    "kmax": 10.0,
}


# Keys of each EXAMPLES entry:
#   "frozen_module"     = the configuration's file in tests/frozen/;
#   "provenance"        = the current evaluation YAML for the random-model
#                         test. frozen/ retains a snapshot for reference.
#   "likelihood"        = the cobaya likelihood component name, needed to
#                         reach that block inside the loaded configuration;
#   "source_likelihood" = (2x2pt only) the likelihood name in the
#                         provenance yaml; freeze_example renames that
#                         block to the "likelihood" name;
#   "tatt_dataset"      = the dataset file of the TATT variant;
#   "nla_dataset"       = the synthetic NLA dataset file the NLA variant
#                         evaluates (see SYNTHETIC_VECTORS).
# The EMUL2 entries carry three more:
#   "emulator"          = an EMUL2 configuration: machine-learning
#                         emulators (the emulrdrag, emulbaosn, and emulmps
#                         theory blocks) replace the Boltzmann code.
#                         Their accuracy checks (E1, E3) are advisory,
#                         with no bound on the difference; their race
#                         checks (E2, E4) must still be repeatable (see
#                         test_emul2.py). They have no TATT variant;
#   "exact_example"     = the non-emulated configuration this entry is
#                         the emulated version of; its "nla_dataset" is
#                         reused, so the emulated chi2 and the
#                         non-emulated reference are computed against
#                         the same synthetic NLA vector (against
#                         different data their difference would mix
#                         data mismatch with emulator error);
#   "exact_reference"   = the non-emulated reference chi2 key the
#                         emulator's agreement is judged against.
EXAMPLES = {
    "example1": {
        "frozen_module": "frozen_config_example1.py",
        "provenance": "EXAMPLE_EVALUATE1.yaml",
        "likelihood": "roman_kl.cosmic_shear",
        "tatt_dataset": "tatt_roman_kl_shear.dataset",
        "nla_dataset": "synthetic_roman_kl_shear.dataset",
    },
    "example2": {
        "frozen_module": "frozen_config_example2.py",
        "provenance": "EXAMPLE_EVALUATE2.yaml",
        "likelihood": "roman_kl.combo_3x2pt",
        "nmodels_focused_fisher": "fisher_reference/3x2pt/lcdm_accuracy_contours.json",
        "nmodels_broad_scores": "data_vector/figures/accuracy_nmodels_example2_seed137.txt",
        "tatt_dataset": "tatt_roman_kl_3x2.dataset",
        "nla_dataset": "synthetic_roman_kl_3x2.dataset",
    },
    "example2_2x2pt": {
        "frozen_module": "frozen_config_example2_2x2pt.py",
        "provenance": "EXAMPLE_EVALUATE2.yaml",
        "source_likelihood": "roman_kl.combo_3x2pt",
        "likelihood": "roman_kl.combo_2x2pt",
        "tatt_dataset": "tatt_roman_kl_3x2.dataset",
        "nla_dataset": "synthetic_roman_kl_3x2.dataset",
    },
    "emul2_example1": {
        "frozen_module": "frozen_config_emul2_example1.py",
        "provenance": "EXAMPLE_EMUL2_EVALUATE1.yaml",
        "likelihood": "roman_kl.cosmic_shear",
        "emulator": True,
        "exact_example": "example1",
        "exact_reference": "example1_nla",
        "nla_dataset": "synthetic_roman_kl_shear.dataset",
    },
    "emul2_example2": {
        "frozen_module": "frozen_config_emul2_example2.py",
        "provenance": "EXAMPLE_EMUL2_EVALUATE2.yaml",
        "likelihood": "roman_kl.combo_3x2pt",
        "emulator": True,
        "exact_example": "example2",
        "exact_reference": "example2_nla",
        "nla_dataset": "synthetic_roman_kl_3x2.dataset",
    },
}

# Pass limit on the covariance-weighted difference of the two
# implementations at FASTPT_LOW_SETTINGS: at each point both blocks
# print their theory data vector, and the tested number is
# delta^T C^-1 delta, the chi2 of the implementation difference
# (zero when the vectors agree). 0.2 is the comfort band of the other
# chi2 checks. This project's sweep measured max delta chi2 = 0.188561
# at the default settings, with a residual floor near 0.175 that a
# denser FAST-PT table does not move (0.175 at eight times the density):
# the one project where a difference beyond table density is visible,
# and it stays inside the band.
FASTPT_COMPARISON_TOLERANCE = 0.2

# The python FAST-PT side has numerical settings of its own, read by
# the fastpt theory block from its extra_args block
# (external_modules/code/PyFAST-PT/fastpt.py, symlinked into cobaya
# as theories/fastpt). The block computes on two grids: accuracyboost
# multiplies the density of the output table cosmolike reads with
# linear interpolation (the accuracy driver), and
# internal_accuracyboost the density of the internal grid the FFTLog
# convolutions run on; a cubic spline in log k upsamples the terms
# from one grid onto the other. Both boosts default to 1.0, the
# converged configuration, so low is the default; it is written out
# here so the test keeps evaluating this exact configuration even if
# the defaults move. High doubles both boosts, so the advisory column
# shows the residual grid response of low. kmax_boltzmann [1/Mpc] is the
# k_max the block requests from CAMB and extrap_kmax [1/Mpc] the end of
# its log-extrapolation of P(k); both repeat the likelihood's defaults.
FASTPT_LOW_SETTINGS = {
    "accuracyboost": 1.0,
    "internal_accuracyboost": 1.0,
    "kmax_boltzmann": 7.5,
    "extrap_kmax": 250.0,
}

FASTPT_HIGH_SETTINGS = {
    "accuracyboost": 2.0,
    "internal_accuracyboost": 2.0,
    "kmax_boltzmann": 7.5,
    "extrap_kmax": 250.0,
}

# ---- project-independent constants ------------------------------------------

# These are identical in every project and live in the core module.
REQUIRED_OMP_THREADS = _cct.REQUIRED_OMP_THREADS
CHI2_TOLERANCE = _cct.CHI2_TOLERANCE
RACE_TOLERANCE = _cct.RACE_TOLERANCE
RACE_PERTURBATIONS = _cct.RACE_PERTURBATIONS
HIGH_ACCURACY_CAMB_EXTRA_ARGS = _cct.HIGH_ACCURACY_CAMB_EXTRA_ARGS
BARYON_METHODS = _cct.BARYON_METHODS
BARYON_POINT_OVERRIDES = _cct.BARYON_POINT_OVERRIDES

# The 30 CFASTPT-vs-FASTPT comparison points under this project's
# sampled-parameter prefix; the values are identical in every project.
FASTPT_COMPARISON_POINTS = _cct.fastpt_comparison_points("ROMAN_KL")

# The 10 Halofit-vs-EE2 comparison cosmologies (test_matter_power.py);
# cosmology-level names, identical in every project.
NONLINEAR_COMPARISON_POINTS = _cct.NONLINEAR_COMPARISON_POINTS

# ---- the harness -----------------------------------------------------------

# One harness instance binds the shared machinery to this project's
# data. The assignments below give its methods module-level names
# (verify_frozen = _H.verify_frozen, so u.verify_frozen() runs the method
# on _H). Some names are looked up by their spelling from other processes
# or files and must keep it: _worker (the worker subprocesses),
# _fastpt_comparison_block and _nonlinear_comparison_block (the child
# programs of the comparison sweeps), _cct and _H (conftest.py).
_H = _cct.CocoaTestHarness(
    worker_file=__file__,
    interface_module="cosmolike_roman_kl_interface",
    examples=EXAMPLES,
    tatt_point=TATT_POINT,
    accuracy_knobs=ACCURACY_KNOBS,
    high_accuracy_likelihood=HIGH_ACCURACY_LIKELIHOOD,
    fastpt_low_settings=FASTPT_LOW_SETTINGS,
    fastpt_high_settings=FASTPT_HIGH_SETTINGS,
    fastpt_points=FASTPT_COMPARISON_POINTS,
    fastpt_masks=("frozen", "ones"),
)

# ---- module functions re-exported from the core (no project state) ----------
require_cocoa_environment = _cct.require_cocoa_environment
assert_omp_threads = _cct.assert_omp_threads
sha256_of = _cct.sha256_of
make_model = _cct.make_model
evaluate_chi2 = _cct.evaluate_chi2
_evaluate_cached = _cct._evaluate_cached
_load_datavector = _cct._load_datavector
_baryon_method = _cct._baryon_method
_baryon_dataset = _cct._baryon_dataset
report_chi2_test = _cct.report_chi2_test
report_race_test = _cct.report_race_test
report_accuracy = _cct.report_accuracy
report_knob = _cct.report_knob
report_fastpt_comparison = _cct.report_fastpt_comparison
report_nonlinear_comparison = _cct.report_nonlinear_comparison
report_emul2_advisory = _cct.report_emul2_advisory
report_emul2_race = _cct.report_emul2_race

# ---- bound methods of the harness (the machinery, project-bound) ------------
compute_manifest = _H.compute_manifest
verify_frozen = _H.verify_frozen
load_reference = _H.load_reference
_frozen_module = _H._frozen_module
load_frozen_info = _H.load_frozen_info
load_frozen_point = _H.load_frozen_point
build_point = _H.build_point
_single_model_chi2_impl = _H._single_model_chi2_impl
_ten_in_a_row_impl = _H._ten_in_a_row_impl
_baryon_accuracy_delta_impl = _H._baryon_accuracy_delta_impl
_baryon_drift_chi2_impl = _H._baryon_drift_chi2_impl
single_model_chi2 = _H.single_model_chi2
ten_in_a_row_chi2 = _H.ten_in_a_row_chi2
baryon_accuracy_delta = _H.baryon_accuracy_delta
baryon_drift_chi2 = _H.baryon_drift_chi2
_worker = _H._worker
# the setting-sequence worker (setting_sequence_suite spawns it)
_sequence_worker = _H._sequence_worker
_run_isolated = _H._run_isolated
_fastpt_comparison_info = _H._fastpt_comparison_info
_fastpt_comparison_block = _H._fastpt_comparison_block
_run_fastpt_comparison_worker = _H._run_fastpt_comparison_worker
cfastpt_vs_fastpt_chi2s = _H.cfastpt_vs_fastpt_chi2s
_nonlinear_comparison_block = _H._nonlinear_comparison_block
halofit_vs_ee2_dchi2s = _H.halofit_vs_ee2_dchi2s

# ---- shared test-class factories (bound by the test files) ------------------
example_suite = _cct_suites.example_suite
accuracy_suite = _cct_suites.accuracy_suite
fastpt_reference_suite = _cct_suites.fastpt_reference_suite
fastpt_sweep_suite = _cct_suites.fastpt_sweep_suite
ee2_suite = _cct_suites.ee2_suite
nonlinear_suite = _cct_suites.nonlinear_suite
photoz_conventions_suite = _cct_suites.photoz_conventions_suite
nonlimber_suite = _cct_suites.nonlimber_suite
lowrank_gg_suite = _cct_suites.lowrank_gg_suite
fourier_ss_gs_scale_cut_suite = _cct_suites.fourier_ss_gs_scale_cut_suite
cache_ladder_suite = _cct_suites.cache_ladder_suite
setting_sequence_suite = _cct_suites.setting_sequence_suite
common_sequences = _cct_suites.common_sequences
nonlimber_tolerance_suite = _cct_suites.nonlimber_tolerance_suite
baryon_accuracy_suite = _cct_suites.baryon_accuracy_suite
baryon_drift_suite = _cct_suites.baryon_drift_suite
freeze_main = _cct_freeze.freeze_main
