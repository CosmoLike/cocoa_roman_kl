"""Check the matter-power models, baryonic feedback and their numerical accuracy.

The classes of this file, each documented next to it:

  - TestBaryonAccuracyAdvisory (BF0-BF7): default against high accuracy
    for each baryonic-feedback method, advisory;
  - TestBaryonDrift (BD1-BD7): each feedback method against its frozen
    data vector;
  - TestEE2Race (test 18): the race check with the Cocoa version of
    EuclidEmulator2 (EE2) supplying the nonlinear matter power;
  - TestCfastptVsFastptSweep (tests 15-17): the C code cfastpt against
    the Python FAST-PT package for the TATT integrals;
  - TestHalofitVsEE2 (NL1, NL2): CAMB's HMCode2020 prescriptions against
    the EE2 gravity-only reference, advisory.

Why: the nonlinear matter power and the TATT integrals enter every
prediction, so a change of a model, or of its numerical accuracy, must
show up as a delta chi2. A failing check prints the method, the point or
the cosmology and its chi2 or delta chi2.

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python -m pytest -s ./projects/roman_kl/tests/data_vector/test_matter_power.py

Started as a script, the file runs one of three modes instead:

    --ee2-benchmark NEW_FOLDER [--dry-run] [--install]
        compare the installed EE2 with the original code on the survey's
        own inputs and time the boost call alone
        (shared_test_units/emulator_inputs_and_ee2.py); --dry-run checks the inputs
        without building EE2, --install publishes the records;
    --redraw-ee2 RESULT_FOLDER
        redraw the EE2 figures from a saved benchmark;
    --redraw TABLE_FOLDER
        redraw the NL1/NL2 comparison from its saved tables, no model.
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
from shared_test_units.small_suites import check_cb_power_option


def test_skip_unused_cb_power_preserves_vector():
    """Omit P_cb only for a 3x2pt model with no halo terms."""
    check_cb_power_option(u=u, example="example2")


# Baryonic feedback accuracy checks BF0-BF7: default vs high accuracy.
#
# The class these checks live in is built by the shared factory
# baryon_accuracy_suite (cosmolike_core/shared_test_units/suites.py), and
# what each check means physically is documented in the cosmolike_core
# README's shared data-vector checks, baryonic-feedback section. In
# short: each check evaluates this project's example1 configuration
# (cosmic shear, NLA) with the bfmt theory block computing one feedback
# method and reports the advisory delta
#
#     delta chi2 = chi2(high accuracy) - chi2(default)
#
# against a vector the default-settings model generated on the fly, and
# BF0 scans the accuracy knobs one at a time with the Akino SP(k)
# method on. The methods and their fixed parameter points live in
# cocoa_test_utils.BARYON_METHODS and BARYON_POINT_OVERRIDES.
#
# This file adds to test_accuracy.py and does not replace or modify
# it. Two evaluations per check, one of them at high accuracy: expect
# minutes per check. To run only this file (from the Cocoa/ folder,
# cocoa environment active, start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_kl/tests/data_vector/test_matter_power.py::TestBaryonAccuracyAdvisory

# The factory builds the test class bound to this project's tables;
# assigning it to the usual module-level name is what makes pytest
# collect it here, under the original test class names.
TestBaryonAccuracyAdvisory = u.baryon_accuracy_suite(u)


# Baryonic feedback drift tests BD1-BD7: frozen-vector pinning.
#
# The class these tests live in is built by the shared factory
# baryon_drift_suite (cosmolike_core/shared_test_units/suites.py), and what
# each test means physically is documented in the cosmolike_core
# README's shared data-vector checks, baryonic-feedback section. In
# short: each test evaluates this project's example1 configuration
# (cosmic shear, NLA) with the bfmt theory block computing one feedback
# method, against that method's frozen data vector (written at freeze
# time by generate_frozen_reference.py --baryons, when the chi2 against
# it was zero by construction), so the assertion
#
#     chi2 <= chi2_tolerance
#
# pins the whole feedback pipeline against drift. The methods and their
# fixed parameter points live in cocoa_test_utils.BARYON_METHODS and
# BARYON_POINT_OVERRIDES.
#
# One evaluation per test: expect minutes per test. To run only this
# file (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_kl/tests/data_vector/test_matter_power.py::TestBaryonDrift

# The factory builds the test class bound to this project's tables;
# assigning it to the usual module-level name is what makes pytest
# collect it here, under the original test class names.
TestBaryonDrift = u.baryon_drift_suite(u)


# Unit test 18: the race check with the EuclidEmulator2 nonlinear P(k).
#
# EuclidEmulator2 (EE2) emulates the nonlinear boost B(k, z) = P_nl/P_lin
# measured in N-body simulations; with non_linear_emul: 1 the likelihood
# multiplies it onto the linear spectrum below z = 10 (Halofit above).
# Cocoa pins a modified EE2 (the EE2_GIT_COMMIT of
# set_installation_options.sh): OpenMP threading, a 1,010-redshift
# capacity, the get_boost2 API with a pre-built emulator, memory-leak
# fixes, and a bilinear interpolation with a border fix (the
# repository's README documents them).
#
# Test 18 is the race check with EE2 on: on one model instance, the
# fiducial is evaluated fresh and again as the 10th of 10 cosmologies in
# a row (the nine others are cocoa_test_utils.RACE_PERTURBATIONS). EE2's
# compute is OpenMP-threaded, so leaked state or a thread race inside it
# shifts the second fiducial value; the two must agree within
# RACE_TOLERANCE (1e-4).
#
# The separate --ee2-benchmark mode (module docstring) builds the
# unmodified EE2 (commit ff59f66) next to the installed one and compares
# their boosts on this project's own inputs.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_kl/tests/data_vector/test_matter_power.py::TestEE2Race

# The shared factories (cosmolike_core/shared_test_units/suites.py) build
# the classes; assigning each return value to the usual module-level
# name is what makes pytest collect it here, under the original test class names.
TestEE2Race = u.ee2_suite(
    u,
    name="TestEE2Race",
    race=(
        'test_x18_ee2_race_ten_in_a_row',
        18,
        'example1',
        'example1 (cosmic shear, NLA+EE2)',
    ),
)


# Unit tests 15-17: cfastpt vs python FAST-PT, compared directly.
#
# Cosmolike offers two implementations of the perturbation-theory
# integrals that the TATT intrinsic-alignment model needs (FAST-PT
# evaluates them with FFTLog convolutions of the linear power spectrum):
# cfastpt, a C implementation built into the cosmolike interface
# (`IA_code: 0`, the default), and the python FAST-PT package used
# through the fastpt theory block (`IA_code: 1`).
#
# 15. example1 (cosmic shear): the same 30 hard-coded points across the
#      intrinsic-alignment prior (FASTPT_COMPARISON_POINTS: 20 drawn
#      across the prior boxes plus a one-parameter-at-a-time family, all
#      five TATT parameters varied, A1 included; cosmology fixed at the
#      frozen fiducial) evaluated three times: with cfastpt, with FASTPT
#      at the pass configuration (FASTPT_LOW_SETTINGS, written out), and
#      with FASTPT at the doubled boosts (FASTPT_HIGH_SETTINGS). Every
#      block prints its theory vector at every point, and the cfastpt
#      vector plays the data at that point (its own chi2 against it is
#      zero by construction). The pass rule is the chi2 of the
#      FASTPT(low) vector against it, delta^T C^-1 delta: a pure
#      second-order deviation. A chi2 difference against the shipped data
#      would instead be dominated by the linear term, the slope of chi2 at
#      a point away from its minimum. FASTPT(high)'s deviation is printed
#      as the advisory FAST-PT grid response. Each configuration runs in
#      its own subprocess, so no cache survives from one block to the
#      next; inside a block the shared cosmology makes CAMB run once and
#      the 30 points cheap.
#
# 16. example2 (3x2pt): the same three-block sweep as test 15 on the
#      3x2pt likelihood, so the TATT terms are also scored inside
#      galaxy-galaxy lensing and under the 3x2pt covariance. The frozen
#      configuration fixes the quadratic bias b2 (ROMAN_KL_B2_*) to zero
#      in every lens bin, and cosmolike computes the one-loop galaxy-bias
#      terms only when some bin has b2 != 0 (has_b2_galaxies in
#      cosmo2D.c): this sweep compares the intrinsic-alignment tables
#      only, on the wider data vector.
#
# 17. example2_2x2pt (2x2pt): the same sweep on the 2x2pt likelihood
#      (galaxy clustering plus galaxy-galaxy lensing, cosmic shear
#      dropped). Clustering carries no intrinsic alignment, so here the
#      TATT tables are scored through galaxy-galaxy lensing alone, under
#      the 2x2pt covariance; the one-loop bias terms stay off as in
#      test 16.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_kl/tests/data_vector/test_matter_power.py::TestCfastptVsFastptSweep
#
# --high=1 repeats every block at the pushed camb/cosmolike settings
# of the low-vs-high accuracy checks; the full comparison is one run
# without the option and one with it. The design and the point values
# are shared with lsst_y1's tests 15-17; see that project's
# tests/README.md for the full discussion.
#
# The tests also read the --mask option (see conftest.py):
# --mask=frozen (the default) keeps the mask named in each frozen
# configuration, and --mask=ones keeps every data point (no scale cuts);
# the same 0.2 pass rule applies:
#
#     python -m pytest ./projects/roman_kl/tests/data_vector/test_matter_power.py::TestCfastptVsFastptSweep --mask=ones

# The shared factories (cosmolike_core/shared_test_units/suites.py) build
# the classes; assigning each return value to the usual module-level
# name is what makes pytest collect it here, under the original test class names.
TestCfastptVsFastptSweep = u.fastpt_sweep_suite(
    u,
    name="TestCfastptVsFastptSweep",
    cases=(
        (
            'test_x15_cfastpt_vs_fastpt_sweep',
            15,
            'example1',
            'example1 (cosmic shear',
        ),
        (
            'test_x16_cfastpt_vs_fastpt_sweep_3x2pt',
            16,
            'example2',
            'example2 (3x2pt',
        ),
        (
            'test_x17_cfastpt_vs_fastpt_sweep_2x2pt',
            17,
            'example2_2x2pt',
            'example2_2x2pt (2x2pt',
        ),
    ),
)


# Compare the gravity-only and feedback HMCode2020 prescriptions against
# EuclidEmulator2 on ten fixed (Omega_m, n_s, A_s) combinations. All
# other sampled parameters stay at their frozen values. CAMB uses
# mead2020 or mead2020_feedback with log10(T_AGN/K) = 7.7.
# Each distance is (m_HMCode − m_EE2)^T C^-1 (m_HMCode − m_EE2).
# The shared checks require finite, nonnegative distances for both
# prescriptions; their magnitudes describe the statistical cost of
# switching matter-power models for the selected survey mask. Use
# --mask=frozen (default) or --mask=ones (keep all data points).
# The two tests save paired shear and 3x2pt tables for --redraw.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/roman_kl/tests/data_vector/test_matter_power.py::TestHalofitVsEE2
#
#     python -m pytest ./projects/roman_kl/tests/data_vector/test_matter_power.py::TestHalofitVsEE2 --mask=ones

# The shared factories (cosmolike_core/shared_test_units/suites.py) build
# the classes; assigning each return value to the usual module-level
# name is what makes pytest collect it here, under the original test class names.
TestHalofitVsEE2 = u.nonlinear_suite(
    u,
    name="TestHalofitVsEE2",
    cases=(
        (
            'test_nl1_halofit_vs_ee2_cosmic_shear',
            'NL1',
            'example1',
            'example1 (cosmic shear',
        ),
        (
            'test_nl2_halofit_vs_ee2_3x2pt',
            'NL2',
            'example2',
            'example2 (3x2pt',
        ),
    ),
)


# __name__ is "__main__" only when this file runs directly as a
# script; pytest imports the module instead, so this block stays
# idle under pytest
if "__main__" == __name__:
    if "--ee2-benchmark" in sys.argv[1:] or "--redraw-ee2" in sys.argv[1:]:
        from shared_test_units.emulator_inputs_and_ee2 import main

        main(u, sys.argv[1:])
    elif "--redraw" in sys.argv[1:]:
        import argparse
        from shared_test_units.figures import redraw_nonlinear_comparison

        parser = argparse.ArgumentParser(description="Redraw the nonlinear comparison.")
        parser.add_argument(
            "--redraw",
            type=Path,
            required=True,
            metavar="TABLE_DIRECTORY",
        )
        print(redraw_nonlinear_comparison(directory=parser.parse_args().redraw))
    else:
        unittest.main(verbosity=2)
