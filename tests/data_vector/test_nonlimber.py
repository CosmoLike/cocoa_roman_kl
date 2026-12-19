"""Check the non-Limber clustering and galaxy-galaxy lensing predictions.

The Limber approximation replaces the projection of the 3D power
spectrum onto the sky by one wavenumber per multipole; it fails at low l
for kernels that overlap in redshift, and the thin lens bins of this
project make the difference measurable at high l too. Here the
clustering spectra C_l^gg use the low-rank SVD projection in every band
(rank 2, cap 4000) and the galaxy-galaxy lensing spectra C_l^gs the FKEM
projection below l = 225. The tests, each documented next to its class:

  - TestNonLimberGG, TestNonLimberGGL: each Limber flag reaches the C
    code and changes only its own block of the data vector;
  - TestNonLimberLowrankGG: the distance between the SVD and FKEM
    clustering engines at the frozen fiducial keeps its measured value;
  - TestNonLimberTolerance: the early-exit tolerance, the FKEM hand-off
    and the noise they put into finite-difference derivatives;
  - TestSsGsScaleCut: the UV-fraction scale cut of C_ss and C_gs.

all_gg_stage and redraw_all_gg are not tests: they are one stage of the
quadratic-bias study (--bias-study all-gg).

A failure means that a non-Limber setting does not reach the C code,
changes the wrong block, leaves state behind, or moves the frozen chi2
or a measured delta chi2. Each message names the setting or the check.

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python -m pytest -s ./projects/roman_kl/tests/data_vector/test_nonlimber.py

Started as a script, the file runs one of these modes instead:

    --bias-study STAGE ...
        one stage of the quadratic-bias engine study
        (shared_test_units/nonlimber_bias.py lists the stages);
    --bias-study all-gg --output FOLDER [--mpi]
        FKEM against SVD clustering at the 50 points of
        FOLDER/bias_points.npz (all_gg_stage), then the figure;
    --bias-study redraw-all-gg --output FOLDER
        redraw that figure from FOLDER/all_gg_engines.npz;
    --plot-scale-cuts FOLDER
        run the three scale-cut checks and draw their figure into FOLDER;
    --redraw-scale-cuts FOLDER
        redraw that figure from the saved cut grids, without a model.

Without these options, unittest runs the test classes.
"""

import os

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")

import sys
import unittest
from pathlib import Path

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u
import cosmolike_roman_kl_interface as ci

# Unit test: non-Limber galaxy clustering (adopt_limber_gg).
#
# The galaxy clustering (gg) spectrum C_l^gg enters the data vector
# through w(theta) in real space and directly in Fourier space. The
# Limber approximation replaces the exact projection of the 3D power
# spectrum onto the sky by the single wavenumber k = (l + 1/2)/chi; it
# fails at low l when the redshift kernels are narrow. The likelihood
# yaml key adopt_limber_gg chooses how C_l^gg is computed:
#
# With adopt_limber_gg: 0, SVD projects the galaxy density term for
# every retained band. Rank 2 uses two separable terms to represent the
# square root of the nonlinear galaxy power across scales and redshifts.
# The unequal-time power uses the geometric mean. With adopt_limber_gg: 1
# the density term instead uses Limber throughout. Thin spectroscopic
# lens bins make the distinction measurable even at high multipoles.
#
# It evaluates the frozen 3x2pt fiducial (NLA) three times in one
# process: the default, the other setting, the default again, and
# computes
#
#     delta chi2 = delta^T C^-1 delta,
#     delta = dv(non-Limber) - dv(Limber),
#
# with C^-1 the masked inverse covariance: the chi2 a Limber model would
# score against a data set generated with non-Limber clustering. It
# prints the total and the contribution of each lens bin (the bin's own
# block of delta, cross-covariance with other bins ignored).
#
# Assertions:
#   1. delta chi2 is above a dead-flag floor: the flag reaches the C code
#      and the clustering cache notices the change (a stale cache gives
#      zero);
#   2. only clustering entries change: cosmic shear, galaxy-galaxy
#      lensing, and every other block are bitwise equal between the two
#      evaluations;
#   3. switching back to the default reproduces the first data vector
#      bitwise;
#   4. delta chi2 matches the value measured for this project
#      (DCHI2_MEASURED below) to 5%: a change in the non-Limber code, the
#      kernels, or the covariance shows up here;
#   5. the default evaluation reproduces the frozen reference chi2
#      (checked last, so a stale snapshot cannot hide checks 1-4).
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_kl/tests/data_vector/test_nonlimber.py::TestNonLimberGG

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here, under the original test class names.
TestNonLimberGG = u.nonlimber_suite(
    u,
    name="TestNonLimberGG",
    kind="gg",
    measured=47.26044250,
    default=0,
)


# Unit test: non-Limber galaxy-galaxy lensing (adopt_limber_gs).
#
# The galaxy-galaxy lensing (ggl) spectrum C_l^gs enters the data vector
# through gamma_t(theta) in real space and directly in Fourier space. The
# Limber approximation replaces the exact projection of the 3D power
# spectrum onto the sky by the single wavenumber k = (l + 1/2)/chi; it
# fails at low l when the redshift kernels are narrow. The likelihood
# yaml key adopt_limber_gs chooses how C_l^gs is computed:
#
# With adopt_limber_gs: 0, FKEM projects the linear galaxy–shear term
# below the separate cap of 225 and adds the nonlinear term in Limber.
# Above the handoff the full spectrum uses Limber. Setting
# adopt_limber_gs: 1 uses Limber for the full spectrum at every band.
#
# The Limber approximation fails at low l for the lens-source pairs
# whose kernels overlap in redshift (lens bin = source bin, or the
# source bin in front of the lens bin, where the signal is the intrinsic
# alignment of the sources times the lens density). In this project the
# measured-pair cut (ggl_exclude) already removes those pairs, the first
# pair [0, 0] included, so Limber costs little: DCHI2_MEASURED = 0.10,
# below the 0.2 band of the reference tests, with the largest
# contributions from each lens bin paired with the source bin right
# behind it (adjacent bins still overlap in redshift). The frozen
# fiducial has A1 = 0 and no magnification bias, so here C_l^gs is pure
# galaxy-galaxy lensing. This test measures the difference from the
# default FKEM galaxy–shear projection at that fiducial.
#
# It evaluates the frozen 3x2pt fiducial (NLA) three times in one
# process: non-Limber, Limber, non-Limber again, and computes
#
#     delta chi2 = delta^T C^-1 delta,
#     delta = dv(non-Limber) - dv(Limber),
#
# with C^-1 the masked inverse covariance: the chi2 the Limber model
# would score against a data set generated with non-Limber ggl. It prints
# the total and the contribution of each lens-source pair (the pair's own
# block of delta, cross-covariance with other pairs ignored).
#
# Assertions:
#   1. delta chi2 is above a dead-flag floor: the flag reaches the C code
#      and the ggl cache notices the change (a stale cache gives zero);
#   2. only ggl entries change: cosmic shear, clustering, and every other
#      block are bitwise equal between the two evaluations;
#   3. switching back to the default reproduces the first data vector
#      bitwise;
#   4. delta chi2 matches the value measured for this project
#      (DCHI2_MEASURED below) to 5%: a change in the non-Limber code, the
#      kernels, or the covariance shows up here;
#   5. the default (non-Limber) evaluation reproduces the frozen
#      reference chi2 (checked last, so a stale snapshot cannot hide
#      checks 1-4).
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_kl/tests/data_vector/test_nonlimber.py::TestNonLimberGGL

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here, under the original test class names.
TestNonLimberGGL = u.nonlimber_suite(
    u,
    name="TestNonLimberGGL",
    kind="ggl",
    measured=0.1028898752,
    default=0,
)


# The frozen NLA fiducial uses SVD rank 2 up to a clustering cap of
# 4000. FKEM projects the separable linear spectrum and treats the
# nonlinear contribution in Limber, using a cap of 225 here. Galaxy–
# shear keeps its own FKEM calculation at 225 on both calls.
#
# The shared test switches SVD → FKEM → SVD. It verifies that only the
# clustering block moves, that the return is bitwise identical, that
# SVD matches the frozen score, and that the covariance-weighted
# prediction distance stays within 10% of the measured fiducial value.
#
# python -m pytest projects/roman_kl/tests/data_vector/test_nonlimber.py::TestNonLimberLowrankGG
DCHI2_MEASURED = 0.43209835

TestNonLimberLowrankGG = u.lowrank_gg_suite(
    u,
    name="TestNonLimberLowrankGG",
    measured=DCHI2_MEASURED,
    default=1,
)


# Unit test: the non-Limber early-exit tolerance, the FKEM hand-off
# and the noise of the low-rank (SVD) engine.
#
# The non-Limber real-space C_l switch a lens bin (gg) or a lens-source
# pair (gs) to Limber once they agree with Limber within a tolerance; the
# switch multipole moves with the parameters and puts steps into
# finite-difference derivatives. init_nonlimber_tolerance sets the
# tolerances (likelihood keys nonlimber_tolerance_gg = 0.002 and
# nonlimber_tolerance_gs = 0.01 by default; 0 = no early exit). The
# shared factory (cosmolike_core/shared_test_units/suites.py,
# nonlimber_tolerance_suite) documents the checks. The CPL Example 3 exposes all three stencil
# coordinates at the ordinary numerical settings:
#
#     This project's 3x2pt data vector is in Fourier space:
#     C_gg_tomo_ells and C_gs_tomo_ells never take the early exit,
#     so test 3 checks that the tolerance changes nothing and test
#     4 is skipped; the FKEM hand-off (5) and the SVD noise (6)
#     apply to the Fourier vector.
#
# The stencil noise is the whitened fourth difference of five evaluations
# (cosmolike_notebook_utils.fisher.get_stencil_noise, step h = 0.025) of
# the w0, wa and ROMAN_KL_B1_10 columns.
#
# At the stored fiducial, the hand-off check compares FKEM caps 150 and
# 200 with the numerical bounds supplied below. Its one-sided fourth-
# difference bound is a regression diagnostic, not a proof that a hand-off
# contribution is absent. Smooth fourth-order curvature also contributes.
#
# The SVD comparison sets the same galaxy-shear FKEM cap in both runs:
# only the galaxy-clustering engine changes. The measured fourth differences
# must satisfy this project's unchanged relative margin and absolute floor.
# The controlled comparison and validation are recorded in
# `tests/nonlimber_matched_caps_20261119.json`.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_kl/tests/data_vector/test_nonlimber.py::TestNonLimberTolerance -s

def _ordinary_nonlimber_inputs(
    example,  # CPL Evaluate YAML in the test run
    tatt,  # the diagnostic uses the example's NLA settings
):
    """Read sampled w0, w0+wa and lens bias at the Roman KL CPL fiducial.

    The shared tolerance suite calls this function for the configuration
    and the point it evaluates.

    Arguments:
      example = file name in the working or baseline test YAMLs.
      tatt    = True asks for TATT intrinsic alignment; this comparison
                runs with NLA only, so True fails the assertion below.

    Returns:
      (info, point): the Cobaya input dictionary without its sampler
      block, and the {parameter: value} point of its evaluate override.
    """
    from cobaya.yaml import yaml_load_file
    from shared_test_units.baseline_yamls import yaml_path

    assert not tatt
    # Use the same CAMB tolerances as the CPL survey checks.
    path = yaml_path(tests_dir=u.TESTS_DIR, relative=example)
    info = yaml_load_file(str(path))
    point = info.pop("sampler")["evaluate"]["override"]
    return info, point


# The bounds noise_bound, handoff_margin and svd_margin come from this
# project's measurement (the comment block above).
TestNonLimberTolerance = u.nonlimber_tolerance_suite(
    u,
    name="TestNonLimberTolerance",
    example="EXAMPLE_EVALUATE3.yaml",
    bias_parameter="ROMAN_KL_B1_10",
    expected_defaults=(0.002, 0.01),
    expected_lmax_nonlimber=225,
    evaluate_inputs=_ordinary_nonlimber_inputs,
    interface=ci,
    change_bound=None,
    noise_bound=0.006,
    handoff_margin=0.1,
    svd_rule='not_larger',
    svd_margin=0.1,
)


# Unit test: the UV-fraction scale cut of C_ss and C_gs (cosmo2D_scuts).
#
# The scale cut of arXiv:2603.13031 splits each Fourier spectrum C_l into
# the part sourced by modes below a cut k_max/D(z) (the IR part) and the
# rest (the UV part), and keeps a band power while the UV fraction
# |C_UV|/(|C_UV| + |C_IR|) stays below alpha = 0.05. k_max is quoted at
# z = 0 in h/Mpc, and D is the linear growth factor with D(0) = 1. The
# kept bands of a spectrum are a prefix in l; its last band center is
# l_max(k_max). This file checks the cut of cosmic shear C_ss (Limber,
# the only shear projection in cosmolike) and of galaxy-galaxy lensing
# C_gs on both projections adopt_limber_gs selects (Limber, and the FKEM
# non-Limber split).
#
# The checks (the shared factory fourier_ss_gs_scale_cut_suite of
# cosmolike_core/shared_test_units/suites.py), on the frozen 3x2pt fiducial:
#   1. window off, the scale-cut drivers against the data-vector path,
#      bit for bit;
#   2. C_IR + C_UV = C;
#   3. for C_ss with the intrinsic alignment off, C_IR agrees with an
#      independent numpy Limber integral;
#   4. at k_max = 50 h/Mpc the UV fraction is below alpha in every band;
#   5. l_max does not decrease with k_max, and the kept bands form nested
#      prefixes in l;
# and the next ordinary evaluation after the cut gives the data vector
# of before bit for bit.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_kl/tests/data_vector/test_nonlimber.py::TestSsGsScaleCut

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here.
TestSsGsScaleCut = u.fourier_ss_gs_scale_cut_suite(
    u,
    name="TestSsGsScaleCut",
    example="example2",
)


def all_gg_stage(
    study,  # Roman KL project binding for the 45-parameter model
    u,  # project model constructor and point conventions
    ci,  # compiled Fourier survey interface
    output,  # directory containing the 50 points and their Fisher contours
    communicator=None,  # optionally distribute disjoint rows over MPI ranks
):
    """Compare FKEM and SVD clustering at R4 with galaxy–shear held at cap 225.

    Each input has 1100 shear, 900 galaxy–shear and 200 clustering entries.
    Save both clustering predictions, their full-survey distance and a checksum
    of the common shear and galaxy–shear prediction at that point.

    R4 is the radial boost nonlimber_accuracyboost = 4. The model is the
    study's free-bias configuration with the SVD clustering cap at 4000;
    the stage stops when a likelihood or CAMB setting differs from the
    listed ones, or when a point lies outside the prior. With MPI, rank r
    evaluates the rows r, r + size, r + 2 size, ...; rank 0 collects all
    rows, checks that every rank used the same inputs, and writes the
    record.

    Arguments:
      study        = the BiasStudy of this project (the 45-parameter
                     model).
      u            = this project's cocoa_test_utils module.
      ci           = the compiled interface.
      output       = folder that holds bias_points.npz (25 broad and 25
                     focused points); the record all_gg_engines.npz is
                     written there.
      communicator = MPI communicator whose ranks share the rows, or None
                     for one process.

    Returns:
      nothing; rank 0 writes output/all_gg_engines.npz and prints, for
      the broad (prior) and the focused points, how many have a distance
      below delta chi2 = 0.2.
    """
    import hashlib
    from dataclasses import replace

    import numpy as np
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior
    from data_vector.nonlimber_settings_scan import scan_point, vector_reader
    from shared_test_units.nonlimber_bias import describe, native_projection_controls

    # Step 1: the point bank (50 rows of 45 coordinates) and its checksum
    point_file = output / "bias_points.npz"
    point_hash = hashlib.sha256(point_file.read_bytes()).hexdigest()
    with np.load(point_file) as bank:
        names = bank["names"].tolist()
        values = bank["values"]
        groups = bank["group"]
    if values.shape != (50, 45) or groups.tolist() != ["prior"] * 25 + ["focused"] * 25:
        raise ValueError("Expected 25 broad and 25 focused free-bias points.")
    rank = 0 if communicator is None else communicator.rank
    size = 1 if communicator is None else communicator.size
    threads = int(os.environ["COCOA_TEST_OMP_THREADS"])
    # Step 2: the configuration. dataclasses.replace returns a copy of
    # study with the clustering cap changed to 4000.
    matched = replace(study, cap=4000)
    info, center, _ = matched.configuration(
        u=u,
        mode="svd2",
        gs_cap=225,
    )
    likelihood = info["likelihood"][study.likelihood]
    # the settings the record assumes; any other value stops the stage
    required = {
        "accuracyboost": 1.,
        "integration_accuracy": 1,
        "nonlimber_accuracyboost": 4.,
        "nonlimber_zmax": 4.5,
        "lmax_nonlimber": 225,
        "nonlimber_lowrank_lmax": 4000,
        "nonlimber_lowrank_gg": 1,
        "nonlimber_lowrank_rank": 2,
        "nonlimber_tolerance_gg": 0.,
        "nonlimber_tolerance_gs": 0.,
    }
    for key, value in required.items():
        if likelihood[key] != value:
            raise ValueError(f"The all-band study requires {key}={value}.")
    camb = info["theory"]["camb"]["extra_args"]
    if (camb["AccuracyBoost"], camb["k_per_logint"], camb["kmax"]) != (1.05, 10, 10):
        raise ValueError("The all-band study requires baseline CAMB settings 1.05/10/10.")
    # Step 3: every point must lie inside the prior of this configuration.
    # order[j] is the column of values that holds the j-th prior parameter.
    prior = Prior(Parameterization(info["params"]), info_prior=info.get("prior"))
    if set(names) != set(prior.params) or set(names) != set(center) or len(names) != 45:
        raise ValueError("The point bank and the configured parameter names differ.")
    order = [names.index(name) for name in prior.params]
    for i, coordinates in enumerate(values[:, order]):
        if not np.isfinite(coordinates).all():
            raise ValueError(f"Input row {i+1} contains nonfinite coordinates.")
        if not np.isfinite(prior.logps(coordinates)).all():
            raise ValueError(f"Input row {i+1} is outside the current parameter support.")
    # Step 4: the two settings of every point. production is the SVD
    # (rank 2) calculation; dict(production, key=value, ...) copies it and
    # replaces the named keys.
    production = dict(
        cap=225,
        gg_cap=4000,
        lowrank=1,
        rank=2,
        radial=4.,
        gs_tol=0.,
        gg_tol=0.,
    )
    # FKEM shares one cap between observables. The scanner reads only C_gg at
    # 4000 and joins it to the actual galaxy–shear calculation at 225.
    fkem = dict(
        production,
        cap=4000,
        lowrank=0,
        rank=5,
        gg_only=True,
    )
    model, fiducial, precision = matched.model_at_center(
        u=u,
        ci=ci,
        info=info,
        center=center,
    )
    local = []
    with model:
        interface, read_vector, metric, space = vector_reader(model)
        assert interface is ci and space == "fourier"
        np.testing.assert_array_equal(precision, metric)
        assert list(ci.compute_data_vector_3x2pt_fourier_sizes()) == [1100, 900, 200]
        ell = np.asarray(ci.get_binning_fourier_space()).copy()
        cap = production["gg_cap"]
        if ell.shape != (20,) or not np.all((1. <= ell) & (ell < cap - 1)):
            raise ValueError("The clustering cap must cover all measured bands.")
        # Step 5: rank r takes the rows r, r + size, ... scan_point evaluates
        # both settings at the point (rotation = i % 2 alternates which one
        # runs first) and returns, in the order of settings, the distance of
        # each from the reference (production) and the two masked vectors,
        # means[0] (FKEM) and means[1] (SVD). The
        # first 2000 entries (shear and galaxy-shear) must be equal, so the
        # distance equals the one of the clustering block alone.
        for i in range(rank, len(values), size):
            scores, _, means = scan_point(
                model=model,
                ci=ci,
                read_vector=read_vector,
                precision=metric,
                point=dict(zip(names, values[i], strict=True)),
                settings=[fkem, production],
                reference_index=1,
                production=production,
                rotation=i % 2,
                threads=threads,
                warm_up=False,
            )
            np.testing.assert_array_equal(means[0, :2000], means[1, :2000])
            difference = means[0, 2000:] - means[1, 2000:]
            np.testing.assert_allclose(
                scores[0],
                difference @ precision[2000:, 2000:] @ difference,
                rtol=2.e-12,
                atol=1.e-15,
            )
            controls = native_projection_controls(ci)
            assert controls == (225, 4000, 1, 2)
            prefix_hash = hashlib.sha256(means[1, :2000].tobytes()).hexdigest()
            local.append((i, means[0, 2000:], means[1, 2000:], prefix_hash, scores[0]))
            print(
                f"Rank {rank}, {groups[i]} row {i+1}: FKEM vs. SVD (2 terms), "
                f"delta chi2 = {scores[0]:.2g}",
                flush=True,
            )
        # the fiducial must come back bit for bit after the scan
        restored = matched.prediction(model=model, ci=ci, point=center)
        np.testing.assert_array_equal(restored, fiducial)
    metric_hash = hashlib.sha256(precision.tobytes()).hexdigest()
    config = describe(info, center)
    signature = (point_hash, metric_hash, hashlib.sha256(config.encode()).hexdigest())
    # Step 6: gather is a collective call: every rank sends its
    # (rows, signature) pair, rank 0 receives the list of all pairs, and
    # the other ranks receive None and return.
    if communicator is None:
        gathered = [(local, signature)]
    else:
        gathered = communicator.gather((local, signature), root=0)
    if rank:
        return
    # every rank used the same points, precision and configuration
    assert all(item == signature for _, item in gathered)
    # the generator walks every row of every rank's batch; sorted orders
    # the rows by their first entry, the row index
    rows = sorted(row for batch, _ in gathered for row in batch)
    assert [row[0] for row in rows] == list(range(50))
    scores = np.array([row[4] for row in rows])
    # Step 7: the record
    np.savez_compressed(
        output / "all_gg_engines.npz",
        fkem_gg=np.array([row[1] for row in rows]),
        svd2_gg=np.array([row[2] for row in rows]),
        common_prefix_sha256=np.array([row[3] for row in rows]),
        scores=scores,
        groups=groups,
        ell=ell,
        precision_gg=precision[2000:, 2000:],
        full_precision_sha256=metric_hash,
        point_table_sha256=point_hash,
        gg_cap=controls[1],
        gs_cap=controls[0],
        svd_rank=controls[3],
        radial=production["radial"],
        settings=config,
    )
    for group in ("prior", "focused"):
        subset = scores[groups == group]
        print(f"{group}: {(subset < .2).sum()}/25 below 0.2; maximum {subset.max():.2g}",
              flush=True)


def redraw_all_gg(study, output):
    """Plot the saved FKEM–SVD distances on the matching 45D Fisher marginals.

    Each panel shows one quadratic bias against Omega_m at the 50 points,
    colored by the distance, over the bounded Fisher contours of the study
    (BiasStudy.draw_bias_planes).

    Arguments:
      study  = the BiasStudy of this project; it draws the figure.
      output = folder of all_gg_engines.npz, bias_points.npz and
               bias_contours.json.

    Returns:
      nothing; all_gg_engines.png and .pdf are written into output.

    Raises:
      ValueError when bias_points.npz is not the point table of the record.
    """
    import hashlib

    import numpy as np

    with np.load(output / "all_gg_engines.npz") as record:
        scores = record["scores"]
        rank = int(record["svd_rank"])
        cap = int(record["gg_cap"])
        gs_cap = int(record["gs_cap"])
        radial = float(record["radial"])
        point_file = output / "bias_points.npz"
        actual_hash = hashlib.sha256(point_file.read_bytes()).hexdigest()
        if record["point_table_sha256"].item() != actual_hash:
            raise ValueError("The saved points and the engine comparison differ.")
    positive = scores[scores > 0]
    # the lower end of the logarithmic color scale: the power of ten at or
    # below the smallest positive distance, at most 0.1
    lower = min(.1, 10. ** np.floor(np.log10(positive.min()))) if len(positive) else .1
    study.draw_bias_planes(
        output=output,
        cap=cap,
        score=scores,
        stem="all_gg_engines",
        lower=lower,
        radial=radial,
        gs_cap=gs_cap,
        svd_rank=rank,
    )


# __name__ is "__main__" only when this file runs directly as a
# script; pytest imports the module instead, so this block stays
# idle under pytest
if "__main__" == __name__:
    if "--bias-study" in sys.argv[1:]:
        from shared_test_units.nonlimber_bias import BiasStudy

        study = BiasStudy(
            likelihood="roman_kl.combo_3x2pt",
            survey_name="Roman KL",
            linear_names=tuple(f"ROMAN_KL_B1_{i}" for i in range(1, 11)),
            bias_names=tuple(f"ROMAN_KL_B2_{i}" for i in range(1, 11)),
            dimension=45,
            amplitude=2.128048,
            cap=225,
            radial=4,
            fisher_integration=2,
            sizes_getter="compute_data_vector_3x2pt_fourier_sizes",
            fisher_camb={
                "AccuracyBoost": 2.,
                "k_per_logint": 50,
                "kmax": 10,
                "lens_potential_accuracy": 1.,
            },
        )
        # all-gg and redraw-all-gg are the stages of this file; every other
        # stage goes to BiasStudy.main
        if any(arg in ("all-gg", "redraw-all-gg") for arg in sys.argv[1:]):
            import argparse

            parser = argparse.ArgumentParser(description=all_gg_stage.__doc__)
            parser.add_argument(
                "--bias-study",
                choices=("all-gg", "redraw-all-gg"),
                required=True,
            )
            parser.add_argument(
                "--output",
                type=Path,
                required=True,
                help="Directory containing bias_points.npz and bias_contours.json.",
            )
            parser.add_argument("--mpi", action="store_true")
            args = parser.parse_args()
            if args.bias_study == "redraw-all-gg" and args.mpi:
                parser.error("Redraw with one process.")
            if not args.mpi and int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")) > 1:
                parser.error("Pass --mpi when multiple processes compute the study.")
            comm = None
            if args.mpi:
                from mpi4py import MPI
                comm = MPI.COMM_WORLD
            output = args.output.resolve()
            try:
                if args.bias_study == "all-gg":
                    all_gg_stage(
                        study=study,
                        u=u,
                        ci=ci,
                        output=output,
                        communicator=comm,
                    )
                if comm is None or comm.rank == 0:
                    redraw_all_gg(study, output)
            except Exception:
                # With MPI, one rank that stops would leave the others
                # waiting in gather forever: Abort(1) ends every rank.
                # print_exc prints the error first, because Abort ends the
                # process without Python's own report.
                if comm is not None:
                    import traceback
                    traceback.print_exc()
                    comm.Abort(1)
                raise
        else:
            study.main(u=u, ci=ci, argv=sys.argv[1:])
    elif "--plot-scale-cuts" in sys.argv[1:] or "--redraw-scale-cuts" in sys.argv[1:]:
        import argparse
        import tempfile
        from shared_test_units.figures import plot_fourier_scale_cuts

        parser = argparse.ArgumentParser(description="Plot the Fourier UV-fraction cuts.")
        actions = parser.add_mutually_exclusive_group(required=True)
        actions.add_argument(
            "--plot-scale-cuts",
            type=Path,
            metavar="DIRECTORY",
            help="Evaluate the frozen shear and two galaxy-lensing projections.",
        )
        actions.add_argument(
            "--redraw-scale-cuts",
            type=Path,
            metavar="DIRECTORY",
            help="Redraw the three saved cut grids without evaluating a model.",
        )
        args = parser.parse_args()
        if args.plot_scale_cuts is not None:
            # Freeze verification may change the working directory to Cocoa.
            directory = args.plot_scale_cuts.resolve()
            directory.mkdir(parents=True, exist_ok=True)
            # Publish only a complete, verified set. A failed assertion leaves
            # any previous plots and arrays in the user's directory intact.
            # The with block deletes the temporary folder at its end.
            with tempfile.TemporaryDirectory(dir=directory) as temporary:
                stage = Path(temporary)
                case = u.fourier_ss_gs_scale_cut_suite(
                    u=u,
                    name="TestSsGsScaleCut",
                    example="example2",
                    output_directory=stage,
                )
                # case is a test class; case(methodName=NAME) builds one
                # instance of it that runs only the method NAME
                suite = unittest.TestSuite()
                for method in ("test_shear", "test_ggl_limber", "test_ggl_fkem"):
                    suite.addTest(case(methodName=method))
                result = unittest.TextTestRunner(verbosity=2).run(suite)
                if not result.wasSuccessful():
                    raise SystemExit(1)
                image = plot_fourier_scale_cuts(directory=stage)
                # Path.replace moves each file into directory and
                # overwrites a file of the same name there
                for file in stage.iterdir():
                    file.replace(directory / file.name)
                print(directory / image.name)
        else:
            print(plot_fourier_scale_cuts(directory=args.redraw_scale_cuts))
    else:
        unittest.main(verbosity=2)
