"""Check numerical accuracy of the Roman kinematic-lensing predictions.

The fiducial checks vary one numerical setting at a time, then compare
the MCMC baseline with joint refinement for cosmic shear, 2×2pt and
3×2pt in both alignment models. They measure the prediction distance
delta.T @ precision @ delta on the retained data, where delta is the
difference of the two predictions and precision the inverse covariance
of the masked data vector.

The combined check reports distances at 50 broad draws and requires all
25 complete draws from the conditional 35-dimensional Fisher region to
meet the prediction-distance target of 0.2.

The native integration test holds CAMB fixed and measures nine
quadrature settings against level 7 at ten draws with the largest
clustering amplitudes.
Large distances at the ten broad-prior states are advisory. Four separate
checks require the ordinary quadrature to stay below delta chi2 = 0.2 on
25 complete draws from the matched shear or 3×2pt CPL Fisher calibration.

What a failure means. The one-setting scan, the six checks A1-A6 and the
native integration scan print their distances and do not fail on their
size. The N-random-models check fails when one of its 25 focused draws
reaches delta chi2 = 0.2; the message lists those rows.
test_focused_native_accuracy fails when, at one of the 25 draws
of its probe, the MCMC quadrature differs from level 7 by delta chi2 of
0.2 or more, or when the MCMC quadrature or level 7 differs that much
from the finer setting (NATIVE_EXTENDED_FINER), or when the saved draws
no longer match their pin; the message names the Fisher row.
TestAccuracyBoundaries fails when the compiled library accepts or
rejects the wrong integration_accuracy levels.

Run the tests from the Cocoa/ folder (start_cocoa.sh sourced). The
native integration scan takes hours, so pytest skips it unless
COCOA_TEST_NATIVE_SCAN=1:

    python -m pytest -s projects/roman_kl/tests/data_vector/test_accuracy.py

Started as a script, the first argument selects one mode:

    python projects/roman_kl/tests/data_vector/test_accuracy.py MODE ...

    --native-mpi --native-output NEW_FOLDER
        the native integration scan on MPI ranks
        (TestNativeIntegrationAccuracy);
    --redraw-native TABLE_FOLDER
        redraw the native figure from saved tables, without a model;
    diagnose [--mpi] [--seed N] ...
        the complete-model cost diagnostic
        (shared_test_units/accuracy_diagnostic.py; diagnose --help lists
        its options).

A mode on MPI ranks starts with mpirun:

    mpirun -n 2 --bind-to none python -m mpi4py \\
        projects/roman_kl/tests/data_vector/test_accuracy.py \\
        --native-mpi --native-output NEW_FOLDER
"""

import os
import sys

# The MPI modes split their work over MPI ranks with mpi4py.
# COBAYA_NOMPI=1 makes Cobaya behave as if it ran in one process: each
# rank builds and evaluates its own model, and Cobaya's own MPI handling
# (meant for its samplers) never runs. Cobaya reads the variable when it
# is imported, so it is set here, before any import that loads Cobaya.
# COCOA_NATIVE_MPI=1 tells the shared native suite
# (shared_test_units/native_integration.py) to use MPI.COMM_WORLD.
if "--native-mpi" in sys.argv:
    os.environ["COBAYA_NOMPI"] = "1"
    os.environ["COCOA_NATIVE_MPI"] = "1"
# sys.argv[1:2] is a list holding the first argument, or an empty list
# when there is none (a slice never raises IndexError). diagnose may run
# on MPI ranks (with --mpi); on one process the variable is harmless.
if sys.argv[1:2] == ["diagnose"]:
    os.environ["COBAYA_NOMPI"] = "1"
# A mode without MPI support, started by mpirun on R ranks, would run R
# identical copies that write the same files; stop such a launch. An MPI
# launcher puts the number of ranks into the environment before Python
# starts, so no mpi4py import is needed to read it: OMPI_COMM_WORLD_SIZE
# (Open MPI), PMI_SIZE (MPICH and Intel MPI), PMIX_SIZE (PMIx launchers,
# such as Slurm's srun) and MV2_COMM_WORLD_SIZE (MVAPICH2). The check runs
# only when the file is started as a script; pytest imports it.
if "__main__" == __name__:
    launched_ranks = 1
    for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MV2_COMM_WORLD_SIZE"):
        launched_ranks = max(launched_ranks, int(os.environ.get(key, "1")))
    if 1 < launched_ranks:
        native_mpi = sys.argv[1:2] == ["--native-mpi"]
        diagnostic_mpi = sys.argv[1:2] == ["diagnose"] and "--mpi" in sys.argv
        if not native_mpi and not diagnostic_mpi:
            raise SystemExit("MPI launch requires --native-mpi or diagnose --mpi.")

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")

import unittest

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u
from shared_test_units.worker_process import run_worker
import numpy as np
import pytest
import shared_test_units as cct
from shared_test_units import projection_suites
from shared_test_units.suites import nmodels_draw

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the advisory class; assigning its return value to the usual
# module-level name is what makes pytest collect it here, with
# unchanged test ids. Each roster row is (method name, advisory
# label, example, TATT flag, report label); knob_scan binds the
# example the one-knob-at-a-time scan evaluates.
TestAccuracyAdvisory = u.accuracy_suite(
    u,
    name="TestAccuracyAdvisory",
    checks=(
        (
            "test_a1_cosmic_shear_nla",
            "A1",
            "example1",
            False,
            "example1 (cosmic shear, NLA)",
        ),
        (
            "test_a2_cosmic_shear_tatt",
            "A2",
            "example1",
            True,
            "example1 (cosmic shear, TATT)",
        ),
        (
            "test_a3_2x2pt_nla",
            "A3",
            "example2_2x2pt",
            False,
            "example2_2x2pt (2x2pt, NLA)",
        ),
        (
            "test_a4_2x2pt_tatt",
            "A4",
            "example2_2x2pt",
            True,
            "example2_2x2pt (2x2pt, TATT)",
        ),
        (
            "test_a5_3x2pt_nla",
            "A5",
            "example2",
            False,
            "example2 (3x2pt, NLA)",
        ),
        (
            "test_a6_3x2pt_tatt",
            "A6",
            "example2",
            True,
            "example2 (3x2pt, TATT)",
        ),
    ),
    knob_scan="example2",
)


class TestAccuracyBoundaries(unittest.TestCase):
    """Check the integration_accuracy range before any costly evaluation.

    integration_accuracy is a signed integer level; integrals use its
    absolute value, and -1 is the level the likelihood requests on its
    emulated-data-vector route (use_emulator = 1). The galaxy cross-bin
    rule places min(128 + 64 L, 8192) quadrature nodes per interval at
    level L, so it keeps refining up to L = 126, where it reaches the
    8192-node cap. The native init_accuracy_boost therefore accepts
    -126 <= L <= 126 and stops the process with "must be in [-126, 126]"
    outside that range.

    Each trial imports the actual project binary in a separate process
    (subprocess.run): the native check calls exit(1), which inside
    pytest's own process would end the whole test run.
    """

    def test_integration_levels(self):
        """Accept levels inside [-126, 126] and reject 127 and -127.

        The levels -1, 0, 10, 62, 126 and -126 must exit with status 0;
        127 and -127 must exit with a nonzero status and print the native
        message. A failure on an accepted level means the compiled library
        rejects a valid setting; a failure on 127 or -127 means the range
        check is missing. Look first at init_accuracy_boost in
        cosmolike_core/cosmolike/generic_interface.cpp, then rebuild the
        project interface.
        """
        from pathlib import Path

        interface = Path(__file__).resolve().parents[2] / "interface"
        code = (
            "import sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, str(Path(sys.argv[1]).resolve().parents[2] "
            "/ 'external_modules/code/cosmolike_core'))\n"
            "from shared_test_units.worker_process import RANK_CPUS\n"
            "import cosmolike_roman_kl_interface as ci\n"
            "ci.initial_setup()\n"
            "ci.init_accuracy_boost(accuracy_boost=1.0, "
            "integration_accuracy=int(sys.argv[2]))\n"
        )
        # code is a small Python program run with python -c; sys.argv[1]
        # is the interface folder and sys.argv[2] the level under test.
        # subTest reports each level separately, so one bad level does not
        # hide the others.
        for level in (
            -1,
            0,
            10,
            62,
            126,
            -126,
            127,
            -127,
        ):
            with self.subTest(level=level):
                result = run_worker(
                    args=[
                        sys.executable,
                        "-c",
                        code,
                        str(interface),
                        str(level),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if 126 >= abs(level):
                    self.assertEqual(
                        result.returncode,
                        0,
                        result.stderr,
                    )
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(
                        "must be in [-126, 126]",
                        result.stdout + result.stderr,
                    )


# The six likelihoods, in the order of the A-checks. Each entry names its
# frozen configuration (a key of u.EXAMPLES, which holds the MCMC example
# settings), the intrinsic-alignment model (tatt False = NLA, True = TATT)
# and the label of the figure.
NATIVE_FAMILIES = {
    "shear_nla": {
        "example": "example1",
        "tatt": False,
        "label": "cosmic shear, NLA",
    },
    "shear_tatt": {
        "example": "example1",
        "tatt": True,
        "label": "cosmic shear, TATT",
    },
    "2x2pt_nla": {
        "example": "example2_2x2pt",
        "tatt": False,
        "label": "2x2pt, NLA",
    },
    "2x2pt_tatt": {
        "example": "example2_2x2pt",
        "tatt": True,
        "label": "2x2pt, TATT",
    },
    "3x2pt_nla": {
        "example": "example2",
        "tatt": False,
        "label": "3x2pt, NLA",
    },
    "3x2pt_tatt": {
        "example": "example2",
        "tatt": True,
        "label": "3x2pt, TATT",
    },
}

def _native_points():
    """Select ten saved joint-prior states with the largest galaxy amplitudes.

    The clustering amplitude grows as A_s times galaxy bias squared.
    Ranking this quantity selects sensitive numerical checks without
    changing their cosmology or nuisance values. Alignment amplitudes are
    fixed in this project's prior, so there is no separate alignment ranking.

    Returns:
      Ten (seed, sampled-parameter dictionary) pairs, in amplitude order.
    """
    points, held = nmodels_draw(u=u, example="example2")
    assert 50 == len(points) and not any(held)
    table, unused_digest = u.NMODELS_POINT_TABLES["example2"]
    with np.load(os.path.join(u.TESTS_DIR, table), allow_pickle=False) as saved:
        seeds = saved["seeds"].copy()
    fiducial = u.load_frozen_point("example2")
    amplitudes = []
    for point in points:
        amplitude = cct.largest_amplitude_ratio(point=point, fiducial=fiducial)
        amplitudes.append(amplitude)
    # sorted(range(n), key=amplitudes.__getitem__) orders the row indices
    # 0, ..., n-1 by amplitudes[index]; reverse=True puts the largest first
    rows = sorted(range(len(points)), key=amplitudes.__getitem__, reverse=True)
    selected = []
    for index in rows[:10]:
        selected.append((int(seeds[index]), points[index]))
    return selected


TestNativeIntegrationAccuracy = projection_suites.native_integration_suite(
    u=u,
    survey="Roman kinematic lensing",
    families=NATIVE_FAMILIES,
    select_points=_native_points,
    candidates=projection_suites.NATIVE_EXTENDED_CANDIDATES,
    reference_setting=projection_suites.NATIVE_EXTENDED_REFERENCE,
    finer_setting=projection_suites.NATIVE_EXTENDED_FINER,
)


def _native_reference(
    example,  # example key selecting the probe's Fisher reference
):
    """Return the directory and checksum of the probe's 25 saved joint draws.

    The checksum keeps every quadrature candidate at the same cosmologies
    and nuisance parameters. The returned directory holds the full draws
    and the bounded Fisher calibration that supplied them.

    Arguments:
      example = example1 (cosmic shear) or example2 (3x2pt).

    Returns:
      (directory, pin): tests/fisher_reference/ or its 3x2pt/ subfolder,
      and the SHA-256 pin that its focused_nuisance_25.npz must match.
    """
    directory = os.path.join(u.TESTS_DIR, "fisher_reference")
    if "example2" == example:
        return (
            os.path.join(directory, "3x2pt"),
            "336c0fcbfc19be20482041c4f30befffaf64cb07d830c71800693011da8839db",
        )
    assert "example1" == example
    return (
        directory,
        "6d622bbe0b81e2eab6e5dda606eaf2f90a8c6d938c387119b92b3e49f5e87f2d",
    )


@pytest.mark.parametrize(
    "family",
    [
        "shear_nla",
        "shear_tatt",
        "3x2pt_nla",
        "3x2pt_tatt",
    ],
)
def test_focused_native_accuracy(
    family,  # survey probe and intrinsic-alignment prescription
):
    """Require ordinary quadrature to agree with level seven on the 25 full draws.

    Each probe uses its own CPL Fisher calibration. NLA and TATT compare the
    same cosmologies and nuisances, with the extra TATT coefficients fixed at
    the project's test values.

    Arguments:
      family = a key of NATIVE_FAMILIES; pytest runs the function once
               per entry of the parametrize list above.
    """
    directory, table_hash = _native_reference(NATIVE_FAMILIES[family]["example"])
    projection_suites.check_focused_native_accuracy(
        u=u,
        family=family,
        config=NATIVE_FAMILIES[family],
        directory=directory,
        table_hash=table_hash,
        reference_setting=projection_suites.NATIVE_EXTENDED_REFERENCE,
        finer_setting=projection_suites.NATIVE_EXTENDED_FINER,
    )


# __name__ is "__main__" only when this file runs directly as a
# script; pytest imports the module instead, so this block stays
# idle under pytest
if "__main__" == __name__:
    if sys.argv[1:2] == ["--native-mpi"]:
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--native-mpi", action="store_true", required=True)
        parser.add_argument("--native-output", required=True, metavar="FRESH_DIRECTORY")
        args = parser.parse_args()
        # One instance of the test class, for one method. The test method
        # reads native_output from its instance; a set native_output also
        # lifts the skip that pytest applies to the hours-long scan.
        test = TestNativeIntegrationAccuracy("test_native_integration_accuracy")
        test.native_output = args.native_output
        suite = unittest.TestSuite()
        suite.addTest(test)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        # status 1 also for a skipped scan: the user asked for the scan
        raise SystemExit(0 if result.wasSuccessful() and not result.skipped else 1)
    elif sys.argv[1:2] == ["diagnose"]:
        from shared_test_units.accuracy_diagnostic import main

        main(u=u, argv=sys.argv[2:])
    elif sys.argv[1:2] == ["--redraw-native"]:
        import argparse
        from shared_test_units.figures import plot_native_integration

        parser = argparse.ArgumentParser(
            description="Redraw the native integration comparison.",
        )
        parser.add_argument(
            "--redraw-native",
            required=True,
            metavar="TABLE_DIRECTORY",
        )
        args = parser.parse_args()
        plot_native_integration(
            directory=args.redraw_native,
            families=NATIVE_FAMILIES,
            n_candidates=None,
            tolerance=0.2,
        )
    else:
        unittest.main(verbosity=2)
