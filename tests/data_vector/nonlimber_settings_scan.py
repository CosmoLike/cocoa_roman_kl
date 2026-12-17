"""Compare non-Limber galaxy spectra at common Roman KL cosmologies.

The default run compares FKEM multipole caps on the named 50-row bank.
With --focused it evaluates the 25 conditional Fisher draws instead.
Roman KL measures Fourier band powers and its Fourier computations do
not take the real-space early exit. The default scan writes distances,
timings and the finite-reference ranking beside its text record.

Three diagnostic modes use the fiducial and two groups of 25 draws,
one broad and one Fisher-focused, with all 35 sampled coordinates free.
--engine-caps changes both galaxy clustering and galaxy–shear caps.
--clustering-caps changes only clustering, keeping galaxy–shear at 225.
--radial-ranks compares FKEM at two clustering caps and SVD at the MCMC,
postprocessing and refined settings; galaxy–shear uses 225 throughout.
Rank is the number of SVD terms per lens bin. The clustering cap sets
which multipoles use non-Limber projection. The comparison includes the
full survey covariance and records signed cross terms between probes.

Each point gets one CAMB evaluation. The native setters then rebuild
the projection for each setting. Returning to the likelihood settings
must recover the full Cobaya vector bit for bit. The first point per
process warms up each setting; timed evaluations exclude CAMB and model
construction. A measured distance compares two finite predictions.

Use --output to select the record, --mpi to distribute points, and
--archived-points to reproduce a published point bank after recalibration.
--redraw-engine-caps reads only a saved archive and writes its figure.

--fourier-cap-scan is a separate study: the matched 3x2pt mean at caps up
to 5000 at the fiducial, 25 broad and 25 focused points
(shared_test_units/fourier_cap_scan.py); stage 2 of run_end_to_end.sh
runs it.

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python projects/roman_kl/tests/data_vector/nonlimber_settings_scan.py
    mpirun -n 5 --bind-to none python -m mpi4py \\
        projects/roman_kl/tests/data_vector/nonlimber_settings_scan.py \\
        --radial-ranks --mpi
    python projects/roman_kl/tests/data_vector/nonlimber_settings_scan.py \\
        --fourier-cap-scan --dry-run

The records: the default scan writes nonlimber_settings_scan.txt in
tests/data_vector/ (with --focused, nonlimber_settings_scan_focused.txt)
and an .npz of the same stem; a cap study writes
chains/nonlimber_<study>.npz and .png; the Fourier cap scan writes into
chains/fourier_cap_scan/.

What a failure means. The default scan exits with status 1 when the
class yaml does not ship the chosen values. --radial-ranks exits with 1
when the MCMC or reweighting setting (SVD rank 2 at radial boost 4 or 8)
has a focused draw at delta chi2 >= 0.2 against the finest setting; the
other comparisons and every broad draw are advisory.
"""

import os

# OpenMP and OpenBLAS read these when the compiled libraries load, so they
# are set before numpy, Cobaya or cosmolike is imported. The likelihood
# reads OMP_NUM_THREADS at import too, so the Cobaya evaluations and the
# timed data-vector calls run with the same OpenMP team. BLAS stays at one
# thread so it never competes with cosmolike's OpenMP threads.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
# Cobaya's own MPI stays off: with --mpi this script splits the points
# itself, and each process builds its own model.
os.environ["COBAYA_NOMPI"] = "1"

import argparse
from ctypes import CDLL
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

# The tests folder is not a package; put it on the import path so the
# project's harness (tests/cocoa_test_utils.py) imports from any folder.
TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TESTS_DIR)
sys.path.insert(0, os.path.join(os.path.dirname(TESTS_DIR), "interface"))
import cocoa_test_utils as u

import numpy as np
from shared_test_units.freeze import _CAMB_FREEZE_PINS
from shared_test_units.baseline_yamls import tests_path
from shared_test_units.nonlimber_bias import native_projection_controls
from shared_test_units.suites import (
    nmodels_current_info,
    nmodels_draw,
)
# _interface imports the project's compiled interface; _masked_vector_fn
# returns the function that reads the masked theory vector the likelihood
# scores (the Fourier and gg-cross layouts included); _native_space says
# whether that vector is in real or Fourier space. They are the functions
# the N-random-models check uses.
from shared_test_units.projection_suites import (
    _check_native_threads,
    _interface,
    _masked_vector_fn,
    _native_space,
)

# ---- the scan ---------------------------------------------------------------

# 0.2 is the chi2 band of the reference tests and of the MCMC accuracy rule:
# a setting passes when every point lies strictly below this limit.
DELTA_CHI2_LIMIT = 0.2

# The Roman KL galaxy spectra are Fourier band powers. Early exit is
# inactive in this projection, so only the multipole cap changes.
LMAX_NONLIMBER_CAPS = (225, 400)
REFERENCE_CAP = 400
REFERENCE_PAIR = (0.0, 0.0)
TOLERANCE_PAIRS = (REFERENCE_PAIR,)

# Two settings tie in time when the mean of their per-point time difference
# is within two standard errors of that mean: a difference the paired
# measurements cannot tell from zero at about 95% confidence.
TIE_STANDARD_ERRORS = 2.0

# The physics every configuration this run reads must have (golden rule 13
# of the Cocoa maintenance rules): HMCode2020 nonlinear power and N_eff =
# 3.046 (CAMB's own default is 3.044).
REQUIRED_CAMB_PHYSICS = {
    "halofit_version": "mead2020",
    "nnu": 3.046,
    "standard_neutrino_neff": 3.046,
    "AccuracyBoost": 1.05,
    "k_per_logint": 10,
    "kmax": 10,
}

# The likelihood keys the selection compares with the class yaml.
SHIPPED_KEYS = (
    "lmax_nonlimber",
    "nonlimber_tolerance_gs",
    "nonlimber_tolerance_gg",
)

# The likelihood settings printed in the record, read back from the
# initialized likelihood (the values the example runs with).
RECORDED_LIKELIHOOD_KEYS = (
    "accuracyboost",
    "integration_accuracy",
    "integration_accuracy_ss",
    "integration_accuracy_gs",
    "integration_accuracy_gg",
    "nonlimber_zmax",
    "nonlimber_accuracyboost",
    "adopt_limber_gg",
    "adopt_limber_gs",
    "nonlimber_lowrank_gg",
    "lmax_nonlimber",
    "nonlimber_tolerance_gs",
    "nonlimber_tolerance_gg",
)

# The record, next to this script; rewritten by every complete run.
RECORD_FILE = os.path.join(
    TESTS_DIR,
    "data_vector",
    "nonlimber_settings_scan.txt",
)


def sha256_of_file(path):
    """Return the SHA-256 digest of a file, so the record names its points.

    Arguments:
      path = the file to fingerprint.

    Returns:
      the hexadecimal digest string.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        # read in 1 MB pieces; an empty piece means the end of the file
        piece = f.read(1 << 20)
        while 0 < len(piece):
            digest.update(piece)
            piece = f.read(1 << 20)
    return digest.hexdigest()


def project_relative(path):
    """Return a path relative to the project folder, for the record.

    The record must not carry the user's local folders.

    Arguments:
      path = an absolute path inside the project.

    Returns:
      the path relative to projects/roman_kl/.
    """
    project_dir = os.path.dirname(TESTS_DIR)
    return os.path.relpath(path, project_dir)


# ---- the project bindings ----------------------------------------------------
#
# The functions of this block are the only place the script meets the
# project's test harness; everything after them is the same in every project.


def prepare_environment():
    """Check the Cocoa environment and move to ROOTDIR.

    The yaml paths (the data sets, CAMB's folder) are relative to ROOTDIR,
    the Cocoa/ folder start_cocoa.sh exports.

    Returns:
      nothing; the working directory becomes ROOTDIR.

    Raises:
      RuntimeError when ROOTDIR is not exported.
    """
    u.require_cocoa_environment()


def build_model(info):
    """Build the Cobaya model of the N-models example.

    Arguments:
      info = the Cobaya input dictionary of load_scan_inputs.

    Returns:
      the Cobaya model, usable in a with-statement that closes it.
    """
    return u.make_model(info)


def evaluate_point(
    model,  # the Cobaya model
    point,  # {sampled name: value}
):
    """Run the full evaluation (CAMB, then the likelihood) at one point.

    Arguments:
      model = the Cobaya model.
      point = {sampled name: value}.

    Returns:
      the chi2; cosmolike now holds the point's cosmology and nuisance
      parameters.

    Raises:
      AssertionError when the chi2 is not finite.
    """
    return u.evaluate_chi2(model, point)


def vector_reader(model):
    """Return what the scan needs to read and score the data vector.

    Arguments:
      model = the Cobaya model (unused here; the harness functions read the compiled
              interface directly).

    Returns:
      (ci, read_vector, precision, space): the compiled interface; a
      zero-argument function returning the masked theory vector (masked
      entries 0) of the state loaded in cosmolike; the (n, n) masked
      inverse covariance; "real" or "fourier".
    """
    ci = _interface(u)
    read_vector = _masked_vector_fn(u, ci)
    precision = np.array(ci.get_inv_cov_masked(), dtype="float64")
    space = _native_space(u, ci)
    return ci, read_vector, precision, space


def load_scan_inputs(focused=False):
    """Load the joint example and its 50 broad or 25 Fisher-focused stored points.

    The configuration is the one the N-random-models check builds its
    ordinary model from: the example yaml as its samplers run it
    (NMODELS_CURRENT_PRIOR projects) or the frozen example configuration.
    The points are the values of the checksum-verified N-models input table;
    the archive's "held" flags mark the points drawn with Omega_m, A_s and
    the lens biases at the fiducial (all False when the project has none).

    focused = read the checksum-pinned conditional Fisher table when True.

    Returns:
      dict with
        "sample_group"   = "broad" or "focused";
        "example"        = the EXAMPLES key of the N-models check;
        "info"           = the Cobaya input dictionary;
        "likelihood"     = the likelihood name, e.g. "roman_kl.combo_3x2pt";
        "configuration"  = the configuration file, relative to the project;
        "archive"        = the archive path, relative to the project;
        "archive_sha256" = the archive's SHA-256 digest;
        "points"         = sampled values of all rows, in source-table order;
        "held"           = boolean hold flag for each row.

    Raises:
      FileNotFoundError when the archive is missing;
      ValueError when the archive's arrays have inconsistent shapes.
    """
    # NMODELS_EXAMPLES holds (example key, display label) pairs; the
    # N-models check of every project scans one example
    example = u.NMODELS_EXAMPLES[0][0]
    likelihood_name = u.EXAMPLES[example]["likelihood"]
    current_prior = getattr(
        u,
        "NMODELS_CURRENT_PRIOR",
        False,
    )
    if current_prior:
        # the example yaml with every Cobaya default filled in; the second
        # return value (the evaluate point) is not needed here
        info, center = nmodels_current_info(
            u=u,
            example=example,
            high_accuracy=False,
        )
        configuration = u.EXAMPLES[example]["provenance"]
    else:
        # the frozen configuration is checked against the SHA-256 manifest
        # of tests/frozen/ before it is used
        u.verify_frozen()
        info = u.load_frozen_info(
            example,
            tatt=False,
            high_accuracy=False,
        )
        configuration = os.path.join(
            "tests",
            "frozen",
            u.EXAMPLES[example]["frozen_module"],
        )
    if focused:
        from shared_test_units.fourier_cap_scan import archived_focused_points

        focused_tables = getattr(u, "NMODELS_FOCUSED_POINT_TABLES", {})
        if example not in focused_tables:
            raise ValueError(f"No checksum-pinned focused point table for {example}.")
        table_name, digest = focused_tables[example]
        points, actual_digest = archived_focused_points(
            u=u,
            example=example,
            info=info,
            center=center,
        )
        if actual_digest != digest:
            raise ValueError("The focused point pin changed during loading.")
        held = [False] * len(points)
        sample_group = "focused"
        expected_count = 25
    else:
        table_name, digest = u.NMODELS_POINT_TABLES[example]
        points, held = nmodels_draw(u=u, example=example)
        sample_group = "broad"
        expected_count = 50
    archive = Path(tests_path(u, table_name))
    if sha256_of_file(archive) != digest:
        raise ValueError(f"Changed {sample_group} point table: {archive}")
    with np.load(archive, allow_pickle=False) as bank:
        names = bank["names"].tolist()
        rows = bank["values"]
        if (expected_count, 35) != rows.shape or 35 != len(set(names)):
            raise ValueError(
                f"{archive}: expected {expected_count} rows of 35 coordinates."
            )
        for point, row in zip(points, rows, strict=True):
            if list(point) != names:
                raise ValueError(f"Point columns differ from the saved order in {archive}")
            np.testing.assert_array_equal(list(point.values()), row)
    return {
        "sample_group": sample_group,
        "example": example,
        "info": info,
        "likelihood": likelihood_name,
        "configuration": configuration,
        "archive": project_relative(archive),
        "archive_sha256": digest,
        "points": points,
        "held": np.asarray(held, dtype=bool),
    }


def check_camb_physics(
    info,  # the Cobaya input dictionary the model is built from
    configuration,  # its file name, for the error message
):
    """Refuse a configuration off the current physics standard.

    Golden rule 13: every configuration a long run reads is checked before
    the run starts. The CAMB block must state HMCode2020 and N_eff = 3.046
    explicitly; a missing key is an error, never replaced by CAMB's default.

    Arguments:
      info          = the Cobaya input dictionary the model is built from.
      configuration = its file name, for the error message.

    Returns:
      dict {key: value} of the checked CAMB settings, for the record.

    Raises:
      ValueError naming the key, its value and the required value.
    """
    extra_args = info["theory"]["camb"]["extra_args"]
    needed = set(_CAMB_FREEZE_PINS) | REQUIRED_CAMB_PHYSICS.keys() | {
        "num_massive_neutrinos",
        "dark_energy_model",
        "accurate_massive_neutrino_transfers",
        "lens_potential_accuracy",
    }
    missing = sorted(needed - extra_args.keys())
    if missing:
        raise ValueError(f"{configuration}: missing explicit CAMB controls {missing}")
    for key in REQUIRED_CAMB_PHYSICS:
        required = REQUIRED_CAMB_PHYSICS[key]
        if key not in extra_args:
            raise ValueError(
                f"{configuration}: the CAMB extra_args do not state {key}; "
                f"the run requires {key}: {required} written explicitly",
            )
        if extra_args[key] != required:
            raise ValueError(
                f"{configuration}: CAMB {key} = {extra_args[key]!r}, the run "
                f"requires {required!r}; move the configuration to the "
                "current physics before scanning",
            )
    return dict(extra_args)


def read_shipped_values(likelihood_name):
    """Read the cap and the tolerances the likelihood class yaml ships.

    Arguments:
      likelihood_name = the Cobaya likelihood name, e.g. "roman_kl.combo_3x2pt"; its class
                        yaml is likelihood/combo_3x2pt.yaml.

    Returns:
      (values, path): {key: value} for SHIPPED_KEYS, and the yaml path
      relative to the project.

    Raises:
      KeyError naming a key the class yaml does not declare.
    """
    from cobaya.yaml import yaml_load_file

    # "roman_kl.combo_3x2pt" -> "combo_3x2pt": the text after the last dot
    module_name = likelihood_name.split(".")[-1]
    path = os.path.join(
        os.path.dirname(TESTS_DIR),
        "likelihood",
        module_name + ".yaml",
    )
    declared = yaml_load_file(path)
    values = {}
    for key in SHIPPED_KEYS:
        if key not in declared:
            raise KeyError(
                f"{path} does not declare {key}; every class yaml states "
                "every CosmoLike option its likelihood reads",
            )
        values[key] = declared[key]
    return values, project_relative(path)


def build_settings(space):
    """List the scanned settings, the reference included.

    Arguments:
      space = "real" or "fourier", the space of the scored data vector. Fourier-space
              vectors never take the early exit, so there the only tolerance pair is the
              reference pair.

    Returns:
      (settings, reference_index): a list of dictionaries {"cap", "gs_tol",
      "gg_tol"} in construction-cost order (cap ascending, then the
      TOLERANCE_PAIRS order), and the position of the reference.
    """
    if "fourier" == space:
        pairs = (REFERENCE_PAIR,)
    else:
        pairs = TOLERANCE_PAIRS
    settings = []
    reference_index = None
    for cap in LMAX_NONLIMBER_CAPS:
        for pair in pairs:
            if REFERENCE_CAP == cap and REFERENCE_PAIR == pair:
                reference_index = len(settings)
            settings.append(
                {
                    "cap": cap,
                    "gs_tol": pair[0],
                    "gg_tol": pair[1],
                },
            )
    return settings, reference_index


def apply_setting(
    ci,  # the project's compiled interface
    setting,  # {"cap", "gs_tol", "gg_tol"}
):
    """Send one cap and one tolerance pair to cosmolike.

    The cap goes last on purpose: init_lmax_nonlimber draws a new table
    nonce (Ntable.random), so every cosmolike table rebuilds at the next
    data-vector request, whatever changed. That makes each timed call a
    full rebuild, as at a new MCMC step, and makes the timings of different
    settings comparable.

    Arguments:
      ci      = the project's compiled interface.
      setting = {"cap": lmax_nonlimber, "gs_tol": gamma_t tolerance, "gg_tol": w(theta)
                tolerance}.

    Returns:
      nothing; cosmolike's global settings change.
    """
    if "lowrank" in setting:
        ci.init_nonlimber_accuracy_boost(nonlimber_boost=setting["radial"])
        ci.init_lowrank_nonlimber_gg(
            flag=setting["lowrank"],
            nrank=setting["rank"],
            lmax=setting["gg_cap"],
        )
    ci.init_nonlimber_tolerance(
        gg_tol=setting["gg_tol"],
        gs_tol=setting["gs_tol"],
    )
    ci.init_lmax_nonlimber(lmax=setting["cap"])
    if "lowrank" in setting:
        expected = (setting["cap"], setting["gg_cap"], setting["lowrank"], setting["rank"])
        if native_projection_controls(ci) != expected:
            raise ValueError(f"Native FKEM/SVD settings differ from {expected}.")


def scan_point(
    model,  # the Cobaya model of the example
    ci,  # the project's compiled interface
    read_vector,  # zero-argument function returning the masked theory vector
    precision,  # (n, n) masked inverse covariance
    point,  # {sampled name: value}
    settings,  # the list of build_settings
    reference_index,  # position of the reference in settings
    production,  # the likelihood's own setting, {"cap", "gs_tol", "gg_tol"}
    rotation,  # position of the first timed setting
    threads,  # OpenMP threads of the timed calls
    warm_up,  # True runs one untimed pass over the settings first
):
    """Evaluate one point once with Cobaya, then every setting without CAMB.

    Arguments:
      model           = the Cobaya model of the example.
      ci              = the project's compiled interface.
      read_vector     = zero-argument function returning the masked theory vector of the
                        cosmology loaded in cosmolike.
      precision       = (n, n) masked inverse covariance.
      point           = {sampled name: value}.

      settings        = the list of build_settings.
      reference_index = position of the reference in settings.
      production      = the likelihood's own setting.

      rotation        = position of the first timed setting; rotating it from point to point
                        spreads any order effect over all settings.
      threads         = OpenMP threads of the timed calls.
      warm_up         = True runs one untimed pass over the settings first.

    Returns:
      (deltas, seconds, predictions): the distances, evaluation times [s],
      and masked vectors in the order of the scanned settings.

    Raises:
      AssertionError when a vector is not finite or has the wrong length,
      or when the likelihood's settings, restored after the scan, do not
      give back the Cobaya vector bit for bit.
    """
    n_settings = len(settings)
    # the full evaluation (CAMB, then the likelihood) at the likelihood's
    # own settings; it also loads the cosmology the scan reuses
    apply_setting(
        ci=ci,
        setting=production,
    )
    evaluate_point(
        model=model,
        point=point,
    )
    cobaya_vector = np.array(read_vector(), dtype="float64")
    if cobaya_vector.shape != (len(precision),):
        raise AssertionError(
            f"the masked vector has {cobaya_vector.shape} entries, the "
            f"masked inverse covariance {len(precision)} rows",
        )
    gg_only = [setting for setting in settings if setting.get("gg_only")]
    if gg_only:
        # Reuse the galaxy–shear cap 225 prefix at this radial resolution.
        # The clustering-only state reads the 200 galaxy auto band powers.
        if len({s["radial"] for s in gg_only}) != 1:
            raise ValueError("A common non-clustering prefix requires one radial grid.")
        prefix_setting = dict(production, cap=225, gg_cap=225, radial=gg_only[0]["radial"],
                              lowrank=0, rank=5, gg_tol=0., gs_tol=0.)
        apply_setting(ci=ci, setting=prefix_setting)
        ci.set_omp_threads(n=threads)
        survey_225 = np.asarray(read_vector()).copy()
        ell = np.asarray(ci.get_binning_fourier_space())
        autos = np.asarray(ci.C_gg_tomo(l=ell)).diagonal(axis1=1, axis2=2)
        np.testing.assert_array_equal(autos.T.reshape(-1), survey_225[2000:])

    def read_setting(setting):
        """Return the masked vector of the setting just applied.

        A clustering-only setting (gg_only) reads the clustering auto
        spectra C_gg_tomo at the 20 band centers and joins them to the
        shear and galaxy-shear entries of the cap-225 vector, survey_225.
        """
        if not setting.get("gg_only"):
            return read_vector()
        cube = np.asarray(ci.C_gg_tomo(l=ell))
        if (20, 10, 10) != cube.shape:
            raise ValueError(f"Unexpected clustering spectra layout {cube.shape}.")
        # diagonal(axis1=1, axis2=2) keeps the auto spectra, shape (20
        # bands, 10 bins); .T.reshape(-1) orders them bin by bin, the order
        # of the data vector
        autos = cube.diagonal(axis1=1, axis2=2)
        return np.concatenate((survey_225[:2000], autos.T.reshape(-1)))

    if warm_up:
        for index in range(n_settings):
            apply_setting(
                ci=ci,
                setting=settings[index],
            )
            read_setting(settings[index])
    vectors = [None] * n_settings
    seconds = np.zeros(n_settings)
    for step in range(n_settings):
        index = (rotation + step) % n_settings
        apply_setting(
            ci=ci,
            setting=settings[index],
        )
        # some libraries reset the process-wide OpenMP team; every timed
        # call starts from the same thread count
        ci.set_omp_threads(n=threads)
        start = time.perf_counter()
        vector = read_setting(settings[index])
        seconds[index] = time.perf_counter() - start
        if "lowrank" in settings[index]:
            _check_native_threads(ci=ci, expected=threads)
        vector = np.array(vector, dtype="float64")
        if not np.isfinite(vector).all():
            raise AssertionError(
                f"setting {settings[index]}: the data vector has non-finite "
                f"entries at {point}",
            )
        vectors[index] = vector
    # back to the likelihood's settings: the vector must be the one of the
    # Cobaya evaluation, bit for bit, or the setter path does not reproduce
    # the likelihood (and the next point would start from a wrong state)
    apply_setting(
        ci=ci,
        setting=production,
    )
    returned = np.array(read_vector(), dtype="float64")
    if not np.array_equal(returned, cobaya_vector):
        largest = float(np.max(np.abs(returned - cobaya_vector)))
        raise AssertionError(
            "after the scan, the likelihood's own settings "
            f"{production} gave another vector than the Cobaya evaluation "
            f"(largest difference {largest:.3e}) at {point}: the compiled "
            "setters do not reproduce the likelihood, so the scan is not valid",
        )
    reference = vectors[reference_index]
    deltas = np.zeros(n_settings)
    for index in range(n_settings):
        difference = vectors[index] - reference
        deltas[index] = float(difference @ precision @ difference)
    return deltas, seconds, np.stack(vectors)


def group_statistics(
    deltas,  # (n_points,) delta chi2 of one setting
    selected,  # (n_points,) boolean, the points of the group
):
    """Return the largest, the median and the count at or above the limit.

    Arguments:
      deltas   = (n_points,) delta chi2 of one setting.
      selected = (n_points,) boolean, the points of the group.

    Returns:
      (largest, median, failed, count); largest and median are None for an
      empty group.
    """
    values = deltas[selected]
    count = len(values)
    if 0 == count:
        return None, None, 0, 0
    failed = int(np.sum(DELTA_CHI2_LIMIT <= values))
    return float(np.max(values)), float(np.median(values)), failed, count


def choose_setting(
    settings,  # the list of build_settings
    deltas,  # (n_points, n_settings) delta chi2
    seconds,  # (n_points, n_settings) time per evaluation [s]
):
    """Apply the selection rule of the module docstring.

    Arguments:
      settings = the list of build_settings, in construction-cost order.
      deltas   = (n_points, n_settings) delta chi2 against the reference.
      seconds  = (n_points, n_settings) time per evaluation [s].

    Returns:
      (chosen, passing, tied, fastest): the chosen index, the list of
      passing indices, the list of indices tied with the fastest, and the
      index of the fastest passing setting.
    """
    n_points = deltas.shape[0]
    passing = []
    for index in range(len(settings)):
        if DELTA_CHI2_LIMIT > float(np.max(deltas[:, index])):
            passing.append(index)
    # the reference has delta chi2 = 0 at every point, so passing is never
    # empty
    fastest = passing[0]
    for index in passing:
        if np.mean(seconds[:, index]) < np.mean(seconds[:, fastest]):
            fastest = index
    tied = []
    for index in passing:
        # paired difference: the same points in the same process, so the
        # point-to-point spread of the evaluation time cancels
        difference = seconds[:, index] - seconds[:, fastest]
        mean_difference = float(np.mean(difference))
        standard_error = float(np.std(difference, ddof=1)) / np.sqrt(n_points)
        if mean_difference <= TIE_STANDARD_ERRORS * standard_error:
            tied.append(index)
    # settings are in construction-cost order (cap ascending, then the
    # tolerance pairs from the largest), so the lowest tied index is the
    # cheapest by construction; tied always holds the fastest itself
    chosen = tied[0]
    for index in tied:
        if index < chosen:
            chosen = index
    return chosen, passing, tied, fastest


def compared_keys(
    space,  # "real" or "fourier"
    likelihood_values,  # the recorded likelihood settings
):
    """Return the shipped keys whose value reaches the data vector.

    Arguments:
      space             = "real" or "fourier".
      likelihood_values = the recorded likelihood settings; their adopt_limber_gg and
                          adopt_limber_gs say which tolerance is in use.

    Returns:
      (keys, notes): the SHIPPED_KEYS the check compares, and one sentence
      per key it does not compare, saying why.
    """
    keys = ["lmax_nonlimber"]
    notes = []
    if "fourier" == space:
        notes.append(
            "the tolerances are not compared: the Fourier-space data vector "
            "never takes the early exit")
        return keys, notes
    if 0 == int(likelihood_values["adopt_limber_gs"]):
        keys.append("nonlimber_tolerance_gs")
    else:
        notes.append(
            "nonlimber_tolerance_gs is not compared: gamma_t is Limber "
            "(adopt_limber_gs 1), so it does not reach the data vector")
    if 0 == int(likelihood_values["adopt_limber_gg"]):
        keys.append("nonlimber_tolerance_gg")
    else:
        notes.append(
            "nonlimber_tolerance_gg is not compared: w(theta) is Limber "
            "(adopt_limber_gg 1), so it does not reach the data vector")
    return keys, notes


def format_number(value):
    """Format a statistic for the table; None prints as "-".

    Arguments:
      value = a float or None.

    Returns:
      the formatted text.
    """
    if value is None:
        return "-"
    return f"{value:.3g}"


def write_record(
    output,  # path of the text record
    header,  # list of header lines (settings of the run)
    settings,  # the list of build_settings
    in_use,  # list of (gg, gs) tolerances in use per setting, or None
    deltas,  # (n_points, n_settings) delta chi2
    seconds,  # (n_points, n_settings) time per evaluation [s]
    held,  # (n_points,) boolean held flags
    selection,  # the return value of choose_setting
    reference_index,  # position of the reference in settings
    footer,  # list of lines after the table (choice and verdict)
):
    """Print the table and write it to the selected output path.

    Arguments:
      settings        = the list of build_settings.
      in_use          = list of (gg, gs) tolerances in use per setting (they differ from the
                        settings above accuracyboost 1), or None in Fourier space.
      deltas          = (n_points, n_settings) delta chi2.
      seconds         = (n_points, n_settings) time per evaluation [s].
      held            = (n_points,) boolean held flags.
      selection       = the return value of choose_setting.
      reference_index = position of the reference in settings.

      header          = list of header lines (settings of the run).
      footer          = list of lines after the table.

    Returns:
      nothing. The output text file contains the table and verdict.
    """
    (
        chosen,
        passing,
        tied,
        fastest,
    ) = selection
    n_points = deltas.shape[0]
    drawn = np.logical_not(held)
    everything = np.ones(n_points, dtype=bool)
    lines = []
    for line in header:
        lines.append("# " + line)
    lines.append("")
    lines.append(
        "| cap | tol gs | tol gg | tol in use gg/gs "
        "| held: max / median / >= 0.2 "
        "| drawn: max / median / >= 0.2 "
        "| all: max | time [ms] | passes | note |",
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for index in range(len(settings)):
        setting = settings[index]
        column = deltas[:, index]
        held_stats = group_statistics(
            deltas=column,
            selected=held,
        )
        drawn_stats = group_statistics(
            deltas=column,
            selected=drawn,
        )
        all_stats = group_statistics(
            deltas=column,
            selected=everything,
        )
        if 0 == held_stats[3]:
            held_text = "no held points"
        else:
            held_text = (f"{format_number(held_stats[0])} / "
                         f"{format_number(held_stats[1])} / "
                         f"{held_stats[2]} of {held_stats[3]}")
        drawn_text = (f"{format_number(drawn_stats[0])} / "
                      f"{format_number(drawn_stats[1])} / "
                      f"{drawn_stats[2]} of {drawn_stats[3]}")
        milliseconds = 1000.0 * seconds[:, index]
        error = float(np.std(milliseconds, ddof=1)) / np.sqrt(n_points)
        time_text = f"{np.mean(milliseconds):.1f} +- {error:.1f}"
        if in_use is None:
            in_use_text = "-"
        else:
            in_use_text = f"{in_use[index][0]:g}/{in_use[index][1]:g}"
        notes = []
        if index == reference_index:
            notes.append("reference")
        if index == fastest:
            notes.append("fastest passing")
        if index in tied and index != fastest:
            notes.append("ties in time")
        if index == chosen:
            notes.append("CHOSEN")
        passes = "no"
        if index in passing:
            passes = "yes"
        lines.append(
            f"| {setting['cap']} | {setting['gs_tol']:g} | "
            f"{setting['gg_tol']:g} | {in_use_text} | {held_text} | "
            f"{drawn_text} | {format_number(all_stats[0])} | {time_text} | "
            f"{passes} | {', '.join(notes)} |",
        )
    lines.append("")
    for line in footer:
        lines.append("# " + line)
    # "\n".join puts one newline between the lines; the last one ends the file
    text = "\n".join(lines) + "\n"
    print(text, flush=True)
    output.write_text(text, encoding="utf-8")
    print(f"record written: {output}", flush=True)


def scan_local_points(
    model,  # the Cobaya model of the example
    ci,  # the project's compiled interface
    read_vector,  # zero-argument function returning the masked theory vector
    precision,  # (n, n) masked inverse covariance
    points,  # all stored points
    settings,  # the list of build_settings
    reference_index,  # position of the reference in settings
    production,  # the likelihood's own setting
    threads,  # OpenMP threads of the timed calls
    rank,  # this process's MPI rank (0 without MPI)
    size,  # number of MPI processes (1 without MPI)
    camb_physics,  # dict of checked CAMB settings, completed here
):
    """Scan this process's share of the points: rank, rank + size, ...

    After the first point it checks what the run itself applied: the
    OpenMP maximum and the transfer accuracy, k range and N_eff from CAMB.

    Arguments:
      model           = the Cobaya model of the example.
      ci              = the project's compiled interface.
      read_vector     = zero-argument function returning the masked theory
                        vector.
      precision       = (n, n) masked inverse covariance.

      points          = all stored points; this process takes every size-th
                        one starting at rank.
      settings        = the list of build_settings.
      reference_index = position of the reference in settings.
      production      = the likelihood's own setting.

      threads         = OpenMP threads of the timed calls.
      rank            = this process's MPI rank (0 without MPI).
      size            = the number of MPI processes (1 without MPI).

      camb_physics    = dict of source CAMB settings; the applied transfer
                        settings and N_eff are added under "runtime".

    Returns:
      {point index: (deltas, seconds, predictions)} for this process's points.

    Raises:
      ValueError if CAMB applied different accuracy controls or N_eff.
      AssertionError for unexpected OpenMP allocation or an invalid vector.
    """
    local = {}
    first = True
    for index in range(rank, len(points), size):
        start = time.perf_counter()
        (
            deltas,
            seconds,
            predictions,
        ) = scan_point(
            model=model,
            ci=ci,
            read_vector=read_vector,
            precision=precision,
            point=points[index],
            settings=settings,
            reference_index=reference_index,
            production=production,
            rotation=index % len(settings),
            threads=threads,
            warm_up=first,
        )
        if first:
            # CDLL opens the compiled library already loaded in this
            # process, so omp_get_max_threads reports the team in use
            native_threads = CDLL(ci.__file__).omp_get_max_threads()
            if native_threads != threads:
                raise AssertionError(
                    f"cosmolike runs {native_threads} OpenMP threads, "
                    f"OMP_NUM_THREADS asks for {threads}",
                )
            # the first return value (CAMB's results object) is not needed
            unused_results, transfer = (
                model.theory["camb.transfers"].get_CAMB_transfers()
            )
            params = transfer.Params
            applied = {
                "nnu": float(params.N_eff),
                "AccuracyBoost": float(params.Accuracy.AccuracyBoost),
                "k_per_logint": int(params.Transfer.k_per_logint),
                "kmax": float(params.Transfer.kmax),
            }
            for key, value in applied.items():
                if not np.isclose(value, camb_physics[key], rtol=0, atol=1e-6):
                    raise ValueError(
                        f"rank {rank}: CAMB applied {key}={value}; "
                        f"expected {camb_physics[key]}"
                    )
            camb_physics["runtime"] = applied
            print(
                f"rank {rank}: initialized CAMB {applied}, "
                f"native OpenMP maximum {native_threads}",
                flush=True,
            )
            first = False
        local[index] = (deltas, seconds, predictions)
        print(
            f"  rank {rank}: point {index + 1}/{len(points)} "
            f"({time.perf_counter() - start:.1f} s)",
            flush=True,
        )
    return local


def summarize_scan(
    output,  # text record and filename stem of the companion prediction archive
    precision,  # masked inverse covariance, stored once for all points and settings
    gathered,  # results, error, CAMB settings and precision digest for each rank
    inputs,  # the return value of load_scan_inputs
    settings,  # the list of build_settings
    reference_index,  # position of the reference in settings
    in_use,  # list of (gg, gs) tolerances in use per setting, or None
    recorded,  # the likelihood settings the example runs with
    space,  # "real" or "fourier"
    shipped,  # {key: value} of the class yaml
    class_yaml,  # the class yaml path, relative to the project
    threads,  # OpenMP threads per process
    size,  # number of processes
    camb_physics,  # dict of checked CAMB settings of this process
):
    """Assemble the results, choose the setting, write the record.

    Arguments:
      gathered        = results, optional error, effective CAMB settings and precision
                        digest from each process. Each point carries its distances, timings
                        and masked predictions.
      inputs          = the return value of load_scan_inputs.
      settings        = the list of build_settings.
      reference_index = position of the reference in settings.
      in_use          = list of (gg, gs) tolerances in use per setting, or None in Fourier
                        space.

      recorded        = the likelihood settings the example runs with.
      space           = "real" or "fourier".
      shipped         = {key: value} of the class yaml.
      class_yaml      = the class yaml path, relative to the project.
      camb_physics    = dict of checked CAMB settings of this process.

      threads         = OpenMP threads per process.
      size            = number of processes.

    Returns:
      0 when the class yaml ships the chosen values, 1 otherwise.

    Raises:
      RuntimeError when a process failed or a point has no result.
    """
    points = inputs["points"]
    held = inputs["held"]
    n_points = len(points)
    status = 0
    failures = []
    deltas = np.zeros((n_points, len(settings)))
    seconds = np.zeros((n_points, len(settings)))
    filled = np.zeros(n_points, dtype=bool)
    predictions = np.empty((n_points, len(settings), len(precision)), dtype=np.float64)
    precision_hash = hashlib.sha256(precision.tobytes()).hexdigest()
    for part in gathered:
        (
            part_results,
            part_failure,
            part_physics,
            part_precision_hash,
        ) = part
        if part_failure is not None:
            failures.append(part_failure)
            continue
        if part_physics != camb_physics or part_precision_hash != precision_hash:
            raise ValueError("MPI ranks used different CAMB settings or precision matrices")
        for index in part_results:
            if not 0 <= index < n_points or filled[index]:
                raise ValueError(f"Invalid or duplicate scan point index {index}")
            deltas[index] = part_results[index][0]
            seconds[index] = part_results[index][1]
            predictions[index] = part_results[index][2]
            filled[index] = True
    if 0 < len(failures):
        raise RuntimeError("the scan failed:\n  " + "\n  ".join(failures))
    if not filled.all():
        raise RuntimeError(
            f"{int(np.sum(~filled))} of {n_points} points have no result",
        )
    if "groups" in inputs:
        return save_engine_caps(
            output=output,
            vectors=predictions,
            precision=precision,
            inputs=inputs,
            settings=settings,
            camb_physics=camb_physics,
        )
    selection = choose_setting(
        settings=settings,
        deltas=deltas,
        seconds=seconds,
    )
    chosen = settings[selection[0]]
    chosen_values = {
        "lmax_nonlimber": chosen["cap"],
        "nonlimber_tolerance_gs": chosen["gs_tol"],
        "nonlimber_tolerance_gg": chosen["gg_tol"],
    }
    (
        keys,
        notes,
    ) = compared_keys(
        space=space,
        likelihood_values=recorded,
    )
    mismatches = []
    for key in keys:
        if float(shipped[key]) != float(chosen_values[key]):
            mismatches.append(
                f"{key}: shipped {shipped[key]}, chosen {chosen_values[key]:g}",
            )
    n_held = int(np.sum(held))
    project = os.path.basename(os.path.dirname(TESTS_DIR))
    camb_text = []
    for key in camb_physics:
        camb_text.append(f"{key} {camb_physics[key]}")
    likelihood_text = []
    for key in recorded:
        likelihood_text.append(f"{key} {recorded[key]}")
    shipped_text = []
    for key in SHIPPED_KEYS:
        shipped_text.append(f"{key} {shipped[key]}")
    header = [
        f"Non-Limber settings scan: {project} {inputs['example']} "
        f"({space} space)",
        "script: tests/data_vector/nonlimber_settings_scan.py",
        f"sample_group: {inputs['sample_group']}",
        f"configuration: {inputs['configuration']}, the N-random-models "
        "example as that check evaluates it",
        f"points: {inputs['archive']} (sha256 {inputs['archive_sha256']}), "
        f"{n_points} points: {n_points - n_held} drawn, {n_held} held",
        "CAMB: " + ", ".join(camb_text),
        "likelihood as run: " + ", ".join(likelihood_text),
        f"threads: {threads} OpenMP per process, {size} process(es)",
        f"reference: lmax_nonlimber {REFERENCE_CAP}, tolerances (gs, gg) = "
        f"({REFERENCE_PAIR[0]:g}, {REFERENCE_PAIR[1]:g}), the exit off",
        "delta chi2 = (d - d_ref)^T C^-1 (d - d_ref), C^-1 the masked "
        f"inverse covariance; a point fails at or above {DELTA_CHI2_LIMIT}",
        "time: one cosmolike data-vector computation after a table "
        f"refresh, mean +- standard error over the {n_points} points",
    ]
    footer = [
        "rule: the fastest setting whose largest delta chi2 over all "
        f"{n_points} points is < {DELTA_CHI2_LIMIT}; settings within "
        f"{TIE_STANDARD_ERRORS:g} standard errors of its time (paired "
        "over the points) tie, and the smaller cap, then the larger "
        "tolerance, wins the tie",
        f"chosen: lmax_nonlimber {chosen['cap']}, nonlimber_tolerance_gs "
        f"{chosen['gs_tol']:g}, nonlimber_tolerance_gg {chosen['gg_tol']:g}",
        f"shipped ({class_yaml}): " + ", ".join(shipped_text),
    ]
    for note in notes:
        footer.append(note)
    if 0 == len(mismatches):
        footer.append("verdict: PASS, the class yaml ships the chosen values")
    else:
        footer.append(
            f"verdict: FAIL, {class_yaml} differs from the finite-reference "
            "ranking: " + "; ".join(mismatches),
        )
        status = 1
    # Store points in their original table order. A new reference can then be
    # compared with every saved vector using this single survey precision.
    archive = Path(u.TESTS_DIR).parent / inputs["archive"]
    if sha256_of_file(archive) != inputs["archive_sha256"]:
        raise ValueError(f"Point table changed during the scan: {archive}")
    with np.load(archive, allow_pickle=False) as bank:
        names = bank["names"]
        values = np.empty((len(points), len(names)), dtype=np.float64)
        for row, point in enumerate(points):
            for column, name in enumerate(names):
                values[row, column] = point[name]
        np.testing.assert_array_equal(values, bank["values"])
        if "focused" == inputs["sample_group"]:
            # One stream generates accepted Fisher proposals. The broad bank
            # instead has individual row seeds, including replacement draws.
            provenance = {
                "seed": bank["seed"],
                "proposal_indices": bank["proposal_indices"],
            }
        else:
            provenance = {"seeds": bank["seeds"]}
        np.savez_compressed(
            output.with_suffix(".npz"),
            predictions=predictions,
            precision=precision,
            names=names,
            values=values,
            sample_group=inputs["sample_group"],
            held=held,
            caps=[setting["cap"] for setting in settings],
            gs_tolerance=[setting["gs_tol"] for setting in settings],
            gg_tolerance=[setting["gg_tol"] for setting in settings],
            reference_index=reference_index,
            delta_chi2=deltas,
            seconds=seconds,
            configuration=inputs["configuration"],
            configuration_sha256=sha256_of_file(
                Path(u.TESTS_DIR).parent / inputs["configuration"]
            ),
            point_table_sha256=inputs["archive_sha256"],
            likelihood=inputs["likelihood"],
            likelihood_settings_json=json.dumps(recorded, sort_keys=True),
            camb_settings_json=json.dumps(camb_physics, sort_keys=True),
            omp_threads=threads,
            mpi_ranks=size,
            **provenance,
        )
    write_record(
        output=output,
        header=header,
        settings=settings,
        in_use=in_use,
        deltas=deltas,
        seconds=seconds,
        held=held,
        selection=selection,
        reference_index=reference_index,
        footer=footer,
    )
    return status


def cap_engine_inputs(archived_points=None):
    """Read the 25 broad draws, 25 conditional Fisher draws and ordinary fiducial.

    The model must run the ordinary (MCMC) numerical settings with zero
    quadratic bias. Without archived_points the points are the fiducial,
    the first 25 rows of the broad bank and the 25 focused draws; with
    it, the 51 rows saved in that file, which must hold the same fiducial
    and broad rows and lie inside the current prior.

    Arguments:
      archived_points = a saved study .npz whose points are replayed, or
                        None (the named banks of the project).

    Returns:
      the dictionary of load_scan_inputs, with points, groups
      ("fiducial", "broad", "focused"), labels, focused_sha256 and
      contours_json set for the 51 points (and replayed_archive_sha256
      with archived_points).
    """
    inputs = load_scan_inputs()
    if np.any(inputs["held"][:25]):
        raise ValueError("Both banks must describe the same model with all broad coordinates free.")
    info, center = nmodels_current_info(u=u, example=inputs["example"])
    if info != inputs["info"]:
        raise ValueError("The scan and the fiducial use different model settings.")
    like = info["likelihood"][inputs["likelihood"]]
    ordinary = {
        "integration_accuracy": 1,
        "accuracyboost": 1.,
        "internal_accuracyboost": 1.,
        "nonlimber_zmax": 4.5,
        "adopt_limber_gs": 0,
        "adopt_limber_gg": 0,
        "IA_model": 0,
    }
    for key in ("integration_accuracy_ss", "integration_accuracy_gs", "integration_accuracy_gg"):
        ordinary[key] = 1.
    for key, expected in ordinary.items():
        if expected != like[key]:
            raise ValueError(f"Expected {key}={expected}, got {like[key]}.")
    for i in range(1, 11):
        if 0 != info["params"][f"ROMAN_KL_B2_{i}"]["value"]:
            raise ValueError("The fixed-bias cap study requires zero quadratic bias.")
    project = Path(TESTS_DIR).parent
    with np.load(project / inputs["archive"]) as broad:
        seeds = broad["seeds"][:25]
    if archived_points is None:
        focus = load_scan_inputs(focused=True)
        if inputs["info"] != focus["info"]:
            raise ValueError("The broad and focused bank configurations differ.")
        with np.load(project / focus["archive"]) as focused:
            proposals = focused["proposal_indices"]
        inputs["points"] = [center] + inputs["points"][:25] + focus["points"]
        inputs["groups"] = ["fiducial"] + ["broad"] * 25 + ["focused"] * 25
        inputs["labels"] = (
            ["fiducial"] + [f"broad_seed{s}" for s in seeds]
            + [f"focused_proposal{s}" for s in proposals]
        )
        inputs["focused_sha256"] = focus["archive_sha256"]
        contour_file = project / "tests/fisher_reference/3x2pt/lcdm_accuracy_contours.json"
        inputs["contours_json"] = contour_file.read_text()
    else:
        # Replay the draws saved in a study archive, for example after the
        # Fisher calibration was computed again.
        from cobaya.parameterization import Parameterization
        from cobaya.prior import Prior

        with np.load(archived_points, allow_pickle=False) as stored:
            if str(stored["broad_sha256"]) != inputs["archive_sha256"]:
                raise ValueError("The historical broad input hash differs from the named source.")
            columns = stored["names"].tolist()
            rows = stored["values"]
            if rows.shape != (51, 35) or set(columns) != set(center):
                raise ValueError("Expected the 35-coordinate fiducial and two 25-point banks.")
            points = [dict(zip(columns, row, strict=True)) for row in rows]
            if points[:26] != [center] + inputs["points"][:25]:
                raise ValueError("The archived fiducial or broad draws differ from the named inputs.")
            for group in (rows[1:26], rows[26:]):
                if not np.all(np.ptp(group, axis=0) > 0.):
                    raise ValueError("Each group must vary every parameter.")
            prior = Prior(Parameterization(info["params"]), info_prior=info["prior"])
            for point in points:
                if not np.isfinite(prior.logps(np.array([point[k] for k in prior.params]))).all():
                    raise ValueError("An archived draw is outside the current joint prior.")
            inputs["labels"] = stored["labels"].tolist()
            inputs["groups"] = stored["groups"].tolist()
            if inputs["groups"] != ["fiducial"] + ["broad"]*25 + ["focused"]*25:
                raise ValueError("The archived group order changed.")
            inputs["points"] = points
            inputs["focused_sha256"] = str(stored["focused_sha256"])
            inputs["contours_json"] = str(stored["contours_json"])
        inputs["replayed_archive_sha256"] = sha256_of_file(archived_points)
    return inputs


def save_engine_caps(
    output,  # output stem for the predictions and figure
    vectors,  # point by (cap, engine) by full survey bin
    precision,  # masked survey inverse covariance
    inputs,  # common model and both named point banks
    settings,  # ordered native caps and engines
    camb_physics,  # applied CAMB settings
):
    """Write group labels, vectors, numerical controls and joint prediction distances.

    For every pair of settings (i, j), delta = vector_i - vector_j splits
    into the clustering part (entries 2000 and up), the galaxy-shear part
    (entries 1100 to 1999) and their cross term, each weighted with its
    block of the precision; the shear entries (the first 1100) must not
    change, and full = gg + gs + cross must hold to rounding.

    Arguments:
      output       = output stem; the record gets .npz, the figure .png.
      vectors      = (51, n_settings, 2200) masked vectors: points,
                     settings, data-vector entries.
      precision    = (2200, 2200) masked inverse covariance; it must equal
                     the one of tests/frozen/nmodels_example2.npz.
      inputs       = the dictionary of cap_engine_inputs.
      settings     = the native settings, in the order of vectors.
      camb_physics = the CAMB settings that ran.

    Returns:
      0; with --radial-ranks, 1 when a focused draw of the MCMC or
      reweighting setting (SVD rank 2 at radial boost 4 or 8) reaches 0.2
      against the last setting.
    """
    from itertools import combinations

    # a tag names a setting, e.g. 4000_SVD2_R4: clustering cap, engine (SVD
    # with its rank, or FKEM) and, for --radial-ranks, the radial boost
    tags = []
    for setting in settings:
        engine = f'SVD{setting["rank"]}' if setting["lowrank"] else "FKEM"
        tag = f'{setting["gg_cap"]}_{engine}'
        if setting.get("full_radial"):
            tag += f'_R{int(setting["radial"])}'
        tags.append(tag)
    if (51, len(settings), 2200) != vectors.shape:
        raise ValueError(f"Unexpected survey prediction layout {vectors.shape}.")
    metric_source = Path(u.TESTS_DIR) / "frozen" / "nmodels_example2.npz"
    with np.load(metric_source, allow_pickle=False) as survey:
        np.testing.assert_array_equal(survey["precision"], precision)
    pairs = []
    scores = []
    for i, j in combinations(range(len(settings)), 2):
        delta = vectors[:, i] - vectors[:, j]
        np.testing.assert_array_equal(delta[:, :1100], 0.)
        gs_cap_i = 225 if settings[i].get("gg_only") else settings[i]["cap"]
        gs_cap_j = 225 if settings[j].get("gg_only") else settings[j]["cap"]
        if gs_cap_i == gs_cap_j and settings[i]["radial"] == settings[j]["radial"]:
            np.testing.assert_array_equal(delta[:, :2000], 0.)
        gg = delta[:, 2000:]
        gs = delta[:, 1100:2000]
        gg_norm = np.sum((gg @ precision[2000:, 2000:]) * gg, axis=1)
        gs_norm = np.sum((gs @ precision[1100:2000, 1100:2000]) * gs, axis=1)
        cross = 2 * np.sum((gg @ precision[2000:, 1100:2000]) * gs, axis=1)
        full = np.sum((delta @ precision) * delta, axis=1)
        components = np.column_stack((full, gg_norm, gs_norm, cross))
        np.testing.assert_allclose(components[:, 0], components[:, 1:].sum(axis=1),
                                   rtol=1.e-11, atol=1.e-11)
        if not np.isfinite(components).all() or np.any(components[:, :3] < 0.):
            raise ValueError("Invalid full-vector or single-probe prediction distance.")
        pairs.append(f"{tags[i]}_vs_{tags[j]}")
        scores.append(components)
    names = list(inputs["points"][0])
    archive = output.with_suffix(".npz")
    np.savez_compressed(
        archive,
        vectors=vectors,
        precision_source="tests/frozen/nmodels_example2.npz",
        precision_sha256=hashlib.sha256(precision.tobytes()).hexdigest(),
        pairs=pairs,
        scores=scores,
        components=["full", "gg", "ggl", "cross"],
        labels=inputs["labels"],
        groups=inputs["groups"],
        names=names,
        values=[[p[k] for k in names] for p in inputs["points"]],
        settings_json=json.dumps(settings, sort_keys=True),
        clustering_only=settings[0].get("gg_only", False),
        full_radial=settings[0].get("full_radial", False),
        contours_json=inputs["contours_json"],
        replayed_archive_sha256=inputs.get("replayed_archive_sha256", ""),
        configuration_json=json.dumps(inputs["info"], sort_keys=True),
        camb_settings_json=json.dumps(camb_physics, sort_keys=True),
        broad_sha256=inputs["archive_sha256"],
        focused_sha256=inputs["focused_sha256"],
    )
    plot_cap_comparison(archive, output.with_suffix(".png"))
    print(f"Saved full prediction distances and both sample groups to {archive}.")
    if not settings[0].get("full_radial"):
        return 0

    # Only the MCMC and reweighting settings must pass at every focused draw.
    # Both FKEM alternatives and every broad draw are reported for comparison.
    descriptions = []
    for setting in settings:
        engine = "FKEM"
        if setting["lowrank"]:
            engine = f'SVD ({setting["rank"]} terms)'
        descriptions.append(
            f'{engine}, clustering cap {setting["gg_cap"]}, '
            f'radial boost {setting["radial"]:g}'
        )
    failed = False
    for index, tag in enumerate(tags[:-1]):
        distance = scores[pairs.index(f"{tag}_vs_{tags[-1]}")][:, 0]
        for group in ("broad", "focused"):
            selected = distance[np.asarray(inputs["groups"]) == group]
            qualified = int(np.count_nonzero(selected < DELTA_CHI2_LIMIT))
            required = group == "focused" and tag in ("4000_SVD2_R4", "4000_SVD2_R8")
            rule = "required" if required else "advisory"
            print(
                f"{descriptions[index]} versus {descriptions[-1]}, {group} ({rule}): "
                f"{qualified}/{len(selected)} below {DELTA_CHI2_LIMIT}, "
                f"maximum prediction distance {selected.max():.2g}."
            )
            if required and qualified < len(selected):
                failed = True
    if failed:
        print("A focused MCMC or reweighting prediction missed the distance limit.")
    return int(failed)


def plot_cap_comparison(source, output):
    """Show the distribution across 25 focused and 25 broad draws alongside the fiducial.

    Arguments:
      source = a record of save_engine_caps (.npz).
      output = path of the figure (.png).
    """
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from shared_test_units.nonlimber_bias import set_figure_style

    with np.load(source) as saved:
        pairs = saved['pairs'].tolist()
        assert saved['groups'].tolist() == ['fiducial'] + ['broad'] * 25 + ['focused'] * 25
        assert len(set(saved['labels'].tolist())) == 51
        assert saved['components'].tolist()[0] == 'full'
        scores = saved['scores'][:, :, 0]
        if "full_radial" in saved and saved["full_radial"].item():
            from matplotlib.colors import LogNorm
            from matplotlib.lines import Line2D

            columns = saved["names"].tolist()
            coords = saved["values"][1:]
            x = coords[:, columns.index("omegam")]
            y = coords[:, columns.index("As_1e9")]
            contour = json.loads(saved["contours_json"].item())["panels"]["omegam"]
            choices = ("225_FKEM_R4", "4000_FKEM_R4", "4000_SVD2_R4", "4000_SVD2_R8")
            titles = ("FKEM, cap 225", "FKEM, cap 4000", "SVD MCMC, boost 4", "SVD reweighting, boost 8")
            rows = [scores[pairs.index(tag + "_vs_4000_SVD16_R16"), 1:] for tag in choices]
            low = min(float(row[row > 0].min()) for row in rows)
            norm = LogNorm(vmin=min(low, .1), vmax=1., clip=True)
            with mpl.rc_context():
                set_figure_style()
                from matplotlib.ticker import MultipleLocator
                fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
                fig.subplots_adjust(left=.09, right=.87, bottom=.09, top=.88, wspace=.13, hspace=.21)
                for ax, row, title in zip(axes.flat, rows, titles, strict=True):
                    for segments, line, width in zip(contour, ("--", "-"), (1.4, 1.8), strict=True):
                        for segment in segments:
                            path = np.asarray(segment)
                            ax.plot(path[:, 0], path[:, 1], line, color=".25", lw=width, zorder=1)
                    for group, marker, edge in (("broad", "o", "none"), ("focused", "^", "black")):
                        selected = np.flatnonzero(saved["groups"][1:] == group)
                        order = selected[np.argsort(row[selected])]
                        artist = ax.scatter(x[order], y[order], c=row[order], norm=norm, cmap="viridis",
                                            marker=marker, edgecolors=edge, s=43, linewidths=.55, zorder=2)
                    ax.set_xticks([.25, .35, .45])
                    ax.xaxis.set_minor_locator(MultipleLocator(.01))
                    ax.yaxis.set_minor_locator(MultipleLocator(.1))
                    ax.set_title(title, fontsize=18)
                    ax.tick_params(labelsize=15)
                for ax in axes[1]:
                    ax.set_xlabel(r"$\Omega_m$")
                for ax in axes[:, 0]:
                    ax.set_ylabel(r"$10^9 A_s$")
                cax = fig.add_axes([.90, .16, .018, .63])
                colorbar = fig.colorbar(artist, cax=cax, extend="max")
                colorbar.set_label(r"Prediction $\Delta\chi^2$")
                ticks = [t for t in (1e-5, 1e-4, .001, .01, .1, .2, 1.) if t >= norm.vmin]
                colorbar.set_ticks(ticks, labels=[f"{t:g}" for t in ticks])
                cax.axhline(.2, color=".25", linewidth=1.2)
                handles = [Line2D([], [], ls="", marker="o", color=".35", label="25 broad draws"),
                           Line2D([], [], ls="", marker="^", color=".35", label="25 Fisher-focused draws"),
                           Line2D([], [], ls="-", color=".25", label="68% Fisher"),
                           Line2D([], [], ls="--", color=".25", label="95% Fisher")]
                legend = fig.legend(
                    handles=handles,
                    loc="upper center",
                    ncol=4,
                    frameon=False,
                    fontsize=16,
                )
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
                legend_box = legend.get_window_extent(renderer)
                assert fig.bbox.xmin <= legend_box.xmin <= legend_box.xmax <= fig.bbox.xmax
                for ax in axes.flat:
                    assert not legend_box.overlaps(ax.bbox)
                    assert not legend_box.overlaps(ax.title.get_window_extent(renderer))
                fig.savefig(output, dpi=180, bbox_inches="tight")
                plt.close(fig)
            return
        gg_only = bool(saved["clustering_only"]) if "clustering_only" in saved else (
            "2000_FKEM_vs_2000_SVD16" in pairs and np.all(saved["scores"][:, :, 2:] == 0.)
        )
        if gg_only:
            cap_list = sorted({int(key.split("_", 1)[0]) for key in pairs})
        else:
            cap_list = (225, 400, 600, 1000)
        high = cap_list[-1]

    with mpl.rc_context():
        set_figure_style()
        fig, axes = plt.subplots(1, 3, figsize=(15.5 if len(cap_list) > 4 else 13.1, 4.5), sharey=True)
        fig.subplots_adjust(left=.095, right=.99, bottom=.26 if gg_only else .21, top=.76, wspace=.08)
        for i, (axis, comparison) in enumerate(zip(axes, ('matched', 'FKEM', 'SVD16'))):
            caps = cap_list if i == 0 else cap_list[:-1]
            title = 'FKEM vs SVD16' if i == 0 else f'{comparison} vs its cap {high}'
            if gg_only and len(cap_list) == 3 and 0 < i:
                title = comparison
                changes = [(1000, 1500), (1500, 2000), (1000, 2000)]
                caps = [f"{a}\n→{b}" for a, b in changes]
            axis.set_title(title, fontsize=20, pad=7)
            axis.axhline(.2, color='.25', linewidth=1.15, linestyle='--', zorder=1)
            axis.set_yscale('log')
            axis.tick_params(axis='both', labelsize=16)
            for j, cap in enumerate(caps):
                key = f'{cap}_FKEM_vs_{cap}_SVD16' if i == 0 else f'{cap}_{comparison}_vs_{high}_{comparison}'
                if gg_only and len(cap_list) == 3 and 0 < i:
                    a, b = changes[j]
                    key = f'{a}_{comparison}_vs_{b}_{comparison}'
                row = scores[pairs.index(key)]
                assert row.shape == (51,) and (row > 0).all()
                # Horizontal offsets expose the 25 points sharing the exact same cap.
                focused = axis.scatter(j + np.linspace(-.23, -.025, 25),
                                       row[26:], c='#0072B2', s=20, alpha=.72, zorder=3)
                fid, = axis.plot(j, row[0], linestyle='none', marker='D', markersize=7,
                                 markerfacecolor='none', markeredgecolor='black', zorder=4)
                broad = axis.scatter(j + np.linspace(.025, .23, 25), row[1:26],
                                     marker='^', s=24, facecolors='none',
                                     edgecolors='#bd6700', linewidths=1.05, zorder=2)
            axis.set_xticks(range(len(caps)), caps)
            axis.set_xlim(-.46, len(caps)-.54)
        axes[0].set_ylabel(r'Prediction $\Delta\chi^2$', fontsize=21)
        fig.supxlabel(r'Clustering multipole cap ($b_2=0$)' if gg_only else 'Non-Limber multipole cap', y=.035, fontsize=21)
        legend = fig.legend([focused, fid, broad], ['25 Fisher-focused draws', 'Fiducial',
                             '25 broad draws'], frameon=False, fontsize=17,
                            loc='upper center', bbox_to_anchor=(.52, 1.04), ncol=3)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bounds = legend.get_window_extent(renderer)
        assert all(not bounds.overlaps(ax.get_tightbbox(renderer)) for ax in axes)
        fig.savefig(output, dpi=180)
        plt.close(fig)


def main():
    """Run the scan, choose the setting, write the record, check the yaml.

    Returns:
      the process exit status: 0 when the class yaml ships the chosen
      values, 1 otherwise.
    """
    parser = argparse.ArgumentParser(
        description="Scan the non-Limber early exit and cap on the "
                    "N-random-models points",
    )
    parser.add_argument(
        "--mpi",
        action="store_true",
        help="split the points over the MPI processes of mpirun",
    )
    parser.add_argument(
        "--focused",
        action="store_true",
        help="read the 25 saved joint Fisher-region draws instead of the 50 broad points",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="text record path (.txt); the prediction archive uses the same stem (.npz)",
    )
    parser.add_argument(
        "--engine-caps",
        action="store_true",
        help="compare FKEM and SVD16 at caps 225, 400, 600 and 1000 on both 25-row banks",
    )
    parser.add_argument(
        "--redraw-engine-caps",
        metavar="PREDICTIONS.npz",
        type=Path,
        help="redraw the 25 broad and 25 Fisher-focused rows from saved scores",
    )
    parser.add_argument(
        "--clustering-caps",
        action="store_true",
        help="vary only clustering over six caps from 225 to 2000; keep galaxy–shear at 225",
    )
    parser.add_argument(
        "--radial-ranks",
        action="store_true",
        help=("compare FKEM at clustering caps 225/4000 with SVD at cap 4000, "
              "using radial boosts 4/8/16 and galaxy–shear cap 225"),
    )
    parser.add_argument(
        "--archived-points",
        type=Path,
        help="use the exact two draw banks and Fisher contours in a saved study NPZ",
    )
    parser.add_argument(
        "--fourier-cap-scan",
        action="store_true",
        help="measure the matched 3x2pt mean at caps 800 through 5000",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate the matched Fourier cap inputs without building a model",
    )
    args = parser.parse_args()
    if args.fourier_cap_scan:
        if args.engine_caps or args.clustering_caps or args.radial_ranks:
            parser.error("Choose the Fourier cap scan or a legacy cap study.")
        if args.focused or args.redraw_engine_caps or args.archived_points:
            parser.error("The Fourier cap scan reads both named point banks itself.")
        from shared_test_units.fourier_cap_scan import run

        prepare_environment()
        inputs = cap_engine_inputs()
        check_camb_physics(
            info=inputs["info"],
            configuration=inputs["configuration"],
        )
        study_inputs = {
            "project": "roman_kl",
            "info": inputs["info"],
            "points": inputs["points"],
            "groups": inputs["groups"],
            "sources": {
                "broad": inputs["archive_sha256"],
                "focused": inputs["focused_sha256"],
            },
            "likelihood": inputs["likelihood"],
            "engine": 1,
            "sizes": (1100, 900, 200),
            "bands": 20,
        }
        output_dir = args.output
        if output_dir is None:
            output_dir = Path(TESTS_DIR).parent / "chains" / "fourier_cap_scan"
        return run(
            u=u,
            inputs=study_inputs,
            output_dir=output_dir.resolve(),
            mpi=args.mpi,
            dry_run=args.dry_run,
        )
    if args.dry_run:
        parser.error("--dry-run requires --fourier-cap-scan.")
    if sum((args.engine_caps, args.clustering_caps, args.radial_ranks)) > 1:
        parser.error("Choose one of --engine-caps, --clustering-caps or --radial-ranks.")
    cap_study = args.engine_caps or args.clustering_caps or args.radial_ranks
    if args.archived_points and not cap_study:
        parser.error("--archived-points requires a cap or radial study.")
    if args.redraw_engine_caps:
        if args.mpi or cap_study or args.focused:
            parser.error("Redrawing takes a saved archive and one process.")
        figure = args.output or args.redraw_engine_caps.with_suffix(".png")
        if figure.suffix != ".png":
            parser.error("Use a .png path for the redrawn figure.")
        plot_cap_comparison(args.redraw_engine_caps, figure)
        return 0
    if cap_study and args.focused:
        parser.error("The matched engine study already includes both sets of points.")

    output = args.output
    if output is None and cap_study:
        name = "nonlimber_engine_caps"
        if args.clustering_caps:
            name = "nonlimber_clustering_caps"
        if args.radial_ranks:
            name = "nonlimber_radial_ranks"
        output = Path(TESTS_DIR).parent / "chains" / (name + ".npz")
    if output is None:
        output = Path(RECORD_FILE)
        if args.focused:
            output = output.with_stem(output.stem + "_focused")
    output = output.resolve()
    if cap_study and output.suffix != ".npz":
        parser.error("The matched engine study writes an .npz archive and a .png figure.")
    if not cap_study and output.suffix != ".txt":
        parser.error("Use a .txt output path for the FKEM cap scan.")
    if not output.parent.is_dir():
        parser.error("The parent directory of --output must exist.")
    communicator = None
    rank = 0
    size = 1
    if args.mpi:
        from mpi4py import MPI

        communicator = MPI.COMM_WORLD
        rank = communicator.Get_rank()
        size = communicator.Get_size()
    elif 1 < int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")):
        parser.error("use --mpi under mpirun, or every process repeats the scan")
    threads = int(os.environ["OMP_NUM_THREADS"])

    # every check below runs before the model is built; it also moves the
    # process to ROOTDIR, the folder the yaml paths are relative to
    prepare_environment()
    if cap_study:
        inputs = cap_engine_inputs(args.archived_points)
    else:
        inputs = load_scan_inputs(focused=args.focused)
    # Protect both banks even when the requested scan uses just one of them.
    archive_output = output.with_suffix(".npz").resolve()
    metric_archive = Path(TESTS_DIR) / "frozen" / "nmodels_example2.npz"
    if archive_output == metric_archive.resolve():
        parser.error("--output would overwrite the frozen survey predictions and precision.")
    if args.archived_points and archive_output == args.archived_points.resolve():
        parser.error("--output would overwrite the saved point and contour archive.")
    focused_tables = getattr(u, "NMODELS_FOCUSED_POINT_TABLES", {})
    for tables in (u.NMODELS_POINT_TABLES, focused_tables):
        for filename, _ in tables.values():
            if archive_output == (Path(TESTS_DIR) / filename).resolve():
                parser.error("--output would overwrite a saved input point table")
    camb_physics = check_camb_physics(
        info=inputs["info"],
        configuration=inputs["configuration"],
    )
    (
        shipped,
        class_yaml,
    ) = read_shipped_values(likelihood_name=inputs["likelihood"])
    points = inputs["points"]

    if 0 == rank:
        print(
            f"building the model of {inputs['example']} "
            f"({inputs['configuration']}) in {size} process(es) ...",
            flush=True,
        )
    local = {}
    failure = None
    with build_model(info=inputs["info"]) as model:
        like = model.likelihood[inputs["likelihood"]]
        sampled = set(model.parameterization.sampled_params())
        if sampled != set(points[0]):
            raise AssertionError(
                "the stored points and the model sample different parameters:\n"
                f"  only in the model: {sorted(sampled - set(points[0]))}\n"
                f"  only in the points: {sorted(set(points[0]) - sampled)}\n"
                "check the named point table against the live sampled parameters",
            )
        recorded = {}
        for key in RECORDED_LIKELIHOOD_KEYS:
            if not hasattr(like, key):
                raise AttributeError(
                    f"the likelihood {inputs['likelihood']} has no {key}; "
                    f"declare it in {class_yaml}",
                )
            recorded[key] = getattr(like, key)
        production = {
            "cap": int(recorded["lmax_nonlimber"]),
            "gs_tol": float(recorded["nonlimber_tolerance_gs"]),
            "gg_tol": float(recorded["nonlimber_tolerance_gg"]),
        }
        (
            ci,
            read_vector,
            precision,
            space,
        ) = vector_reader(model=model)
        (
            settings,
            reference_index,
        ) = build_settings(space=space)
        if not cap_study and like.nonlimber_lowrank_gg:
            # The default scan moves the FKEM cap of both observables
            # together. Production clustering runs SVD, so every setting
            # selects FKEM explicitly.
            production.update(lowrank=like.nonlimber_lowrank_gg, rank=like.nonlimber_lowrank_rank,
                              gg_cap=like.nonlimber_lowrank_lmax, radial=like.nonlimber_accuracyboost)
            for setting in settings:
                setting.update(lowrank=0, rank=5, gg_cap=setting["cap"], radial=like.nonlimber_accuracyboost)
        if cap_study:
            if "fourier" != space or [1100, 900, 200] != list(ci.compute_data_vector_3x2pt_fourier_sizes()):
                raise ValueError("The KL matched-cap study requires the complete Fourier vector.")
            production.update(
                lowrank=like.nonlimber_lowrank_gg,
                rank=like.nonlimber_lowrank_rank,
                gg_cap=like.nonlimber_lowrank_lmax,
                radial=like.nonlimber_accuracyboost,
            )
            settings = []
            caps = (225, 400, 600, 1000, 1500, 2000) if args.clustering_caps else (225, 400, 600, 1000)
            for cap in caps:
                for flag, rank_value in ((0, 5), (1, 16)):
                    settings.append({
                        "cap": 225 if args.clustering_caps and flag else cap,
                        "gg_cap": cap,
                        "gg_only": args.clustering_caps,
                        "gs_tol": 0.,
                        "gg_tol": 0.,
                        "lowrank": flag,
                        "rank": rank_value,
                        "radial": 8.,
                    })
            reference_index = len(settings) - 2
            if args.radial_ranks:
                settings = [dict(cap=225, gg_cap=225, rank=5, radial=4.,
                                 lowrank=0, gg_tol=0., gs_tol=0., full_radial=True),
                            dict(cap=4000, gg_cap=4000, rank=5, radial=4., gg_only=True,
                                 lowrank=0, gg_tol=0., gs_tol=0., full_radial=True)] + [
                    dict(cap=225, gg_cap=4000, rank=rank_value, radial=radial,
                         lowrank=1, gg_tol=0., gs_tol=0., full_radial=True)
                    for rank_value, radial in ((2, 4.), (2, 8.), (16, 16.))
                ]
                reference_index = len(settings) - 1


        # the tolerances in use (divided by 1 + 2 (accuracyboost - 1) above
        # accuracyboost 1), read back from cosmolike for every real-space
        # setting
        in_use = None
        if "real" == space:
            in_use = []
            for setting in settings:
                apply_setting(
                    ci=ci,
                    setting=setting,
                )
                effective = ci.get_nonlimber_tolerance()
                in_use.append((float(effective[0]), float(effective[1])))

        try:
            local = scan_local_points(
                model=model,
                ci=ci,
                read_vector=read_vector,
                precision=precision,
                points=points,
                settings=settings,
                reference_index=reference_index,
                production=production,
                threads=threads,
                rank=rank,
                size=size,
                camb_physics=camb_physics,
            )
        except Exception as error:
            if communicator is None:
                raise
            # under MPI every process must reach the gather below, or the
            # others wait forever; rank 0 raises the error after it
            traceback.print_exc()
            failure = f"rank {rank}: {type(error).__name__}: {error}"

    # Keep one precision matrix on rank zero. A digest verifies that the
    # other ranks used the same matrix without transferring it over MPI.
    part = (
        local,
        failure,
        camb_physics,
        hashlib.sha256(precision.tobytes()).hexdigest(),
    )
    # gather is a collective call: every rank sends its part, rank 0
    # receives the list of all parts, and the other ranks receive None.
    if communicator is not None:
        gathered = communicator.gather(part, root=0)
    else:
        gathered = [part]
    status = 0
    summary_error = None
    if 0 == rank:
        try:
            status = summarize_scan(
                output=output,
                precision=precision,
                gathered=gathered,
                inputs=inputs,
                settings=settings,
                reference_index=reference_index,
                in_use=in_use,
                recorded=recorded,
                space=space,
                shipped=shipped,
                class_yaml=class_yaml,
                threads=threads,
                size=size,
                camb_physics=camb_physics,
            )
        except Exception:
            if communicator is None:
                raise
            # the other processes wait in the broadcast below; they leave
            # with this error instead of waiting forever
            traceback.print_exc()
            summary_error = "rank 0 could not summarize the scan (traceback above)"
    if communicator is not None:
        # every process leaves with rank 0's verdict: bcast is a collective
        # call, and every rank receives rank 0's (status, summary_error)
        (
            status,
            summary_error,
        ) = communicator.bcast(
            (status, summary_error),
            root=0,
        )
        if summary_error is not None:
            raise RuntimeError(summary_error)
    return status


if "__main__" == __name__:
    sys.exit(main())
