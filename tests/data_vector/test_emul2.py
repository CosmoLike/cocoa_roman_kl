"""Check full EMUL2 provider selection, frozen scores and prediction accuracy.

The three Evaluate and three MCMC examples use emulators for matter power,
distances and the drag-epoch sound horizon. Their survey predictions still
come from the native Roman KL likelihood. The provider check inspects each
built model before and after evaluating a finite point, then exercises
its additional redshift-dependent sigma8 requirement.

E1 and E3 compare EMUL2 with its own frozen score at the frozen point.
E2 and E4 compare repeated evaluations. E5 compares the full predicted
vectors of EMUL2 and CAMB at 25 broad and 25 Fisher-focused points per
probe, varying cosmology and nuisance parameters together.
Its covariance-weighted distance uses the same survey mask on both routes.
The advisory E5 command records threshold exceedances and requires a valid
reference and candidate calculation. See tests/data_vector/README.md for
the saved inputs and the controls used for each kind of comparison.

A failure of test_emul2_runtime_providers names the yaml: a quantity
comes from another provider than the EMUL2 route declares, the posterior
is not finite, or the compiled library does not run OMP_NUM_THREADS
threads after an evaluation. A failure of E1 or E3 means that the
emulated likelihood moved from its frozen score; of E2 or E4, that it
depends on the evaluations before it. E5 reports large distances
without failing; it fails when a point table lacks rows or the
comparison is incomplete (a missing CAMB prediction, no valid vector),
and pytest skips it when the emulator code or networks are not
installed.

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python -m pytest -s ./projects/roman_kl/tests/data_vector/test_emul2.py
"""

import os

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
# "4" is cocoa_test_utils.REQUIRED_OMP_THREADS: the race checks need
# several threads, and the frozen references were computed with four.
# E5 may use one thread; the race methods still check their required count.
os.environ.setdefault(
    "OMP_NUM_THREADS", os.environ.get("COCOA_TEST_OMP_THREADS", "4"))

import sys
import unittest

import pytest

# The shim cocoa_test_utils.py (this project's data bound to the shared
# test machinery) lives one folder up, in tests/; insert(0, ...) puts
# that folder first on the module search path, so a direct run of this
# file and the worker subprocesses import this project's shim.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cocoa_test_utils as u


@pytest.mark.parametrize(
    "filename",
    [
        "EXAMPLE_EMUL2_EVALUATE1.yaml",
        "EXAMPLE_EMUL2_EVALUATE2.yaml",
        "EXAMPLE_EMUL2_EVALUATE3.yaml",
        "mcmc/EXAMPLE_EMUL2_MCMC1.yaml",
        "mcmc/EXAMPLE_EMUL2_MCMC2.yaml",
        "mcmc/EXAMPLE_EMUL2_MCMC3.yaml",
    ],
)
def test_emul2_runtime_providers(filename):
    """Check the original Roman KL model, then its explicit sigma8(z=0) request.

    The model is first built from the yaml as it is: H0 must come from the
    input parameters and rdrag from emulrdrag, and the posterior must be
    finite at the yaml's evaluate point (an MCMC yaml: at a valid random
    point). Then sigma8 at z = 0 is requested, which emulmps must supply,
    and the point is evaluated again.

    Arguments:
      filename = the yaml, relative to the project folder; pytest runs the
                 function once per entry of the parametrize list.
    """
    from ctypes import CDLL
    from pathlib import Path

    import numpy as np
    import cocoa_test_utils as u
    import cosmolike_roman_kl_interface as ci
    from cobaya.yaml import yaml_load_file
    from shared_test_units.emulator import check_emul2_providers

    u.require_cocoa_environment()
    project = Path(__file__).resolve().parents[2]
    info = yaml_load_file(str(project / filename))
    sampler = info.pop("sampler")
    info.pop("output", None)
    # CDLL opens the loaded interface a second time (the loader returns
    # the copy already in memory), so omp_get_max_threads reports the
    # OpenMP thread count the interface's next parallel region will use
    get_threads = CDLL(ci.__file__).omp_get_max_threads
    expected_threads = int(os.environ["OMP_NUM_THREADS"])
    with u.make_model(info) as model:
        thread_counts = [get_threads()]
        original = check_emul2_providers(model)
        assert "input" == original["H0"]
        assert "emulrdrag" == original["rdrag"]
        if "evaluate" in sampler:
            point = sampler["evaluate"]["override"]
            posterior = model.logposterior(point, cached=False)
        else:
            # draws points from the reference distribution of each sampled
            # parameter (its prior when the yaml gives no ref), seed 42,
            # until one has a finite posterior
            point, posterior = model.get_valid_point(
                max_tries=50 * model.prior.d(),
                random_state=np.random.default_rng(42),
            )
        assert np.isfinite(posterior.logpost), filename
        thread_counts.append(get_threads())
        assert original == check_emul2_providers(model)

        # Exercise the additional normalization only after verifying the
        # unmodified model: adding a requirement can change Cobaya's suppliers.
        model.add_requirements({"sigma8_z": {"z": [0.0]}})
        assert "emulmps" == check_emul2_providers(model)["sigma8_z"]
        posterior = model.logposterior(point, cached=False)
        assert np.isfinite(posterior.logpost), filename
        thread_counts.append(get_threads())
        assert "emulmps" == check_emul2_providers(model)["sigma8_z"]
        sigma8 = np.asarray(model.provider.get_sigma8_z([0.0]))
        assert (1,) == sigma8.shape and np.isfinite(sigma8[0]) and 0 < sigma8[0]
        print(
            f"{filename}: {original}, sigma8_z(0)={sigma8[0]:.4f}, "
            f"native OpenMP after build and both evaluations={thread_counts}"
        )
        assert thread_counts[1:] == [expected_threads] * 2



class TestEmul2Advisory(unittest.TestCase):
    """Advisory checks E1-E4, sharing one frozen-state verification.

    setUpClass runs once: it moves to ROOTDIR, verifies every frozen
    file against the SHA-256 manifest, and loads the frozen reference
    chi2 values. The manifest check still applies here: the frozen
    emulator configurations are pinned even though the trained-network
    files are not.
    """

    @classmethod
    def setUpClass(cls):
        """Check the Cocoa shell, verify the frozen files, load the references.

        unittest calls this once, before the first test of the class;
        @classmethod passes the class itself as cls, so cls.reference
        (the frozen reference chi2 values) is shared by every test.
        """
        u.require_cocoa_environment()
        u.verify_frozen()
        cls.reference = u.load_reference()

    def _accuracy_check(
        self,
        name,  # advisory identifier printed in the report
        example,  # emulator configuration key in EXAMPLES
        label,  # description of the emulated configuration
    ):
        """Evaluate the frozen EMUL2 configuration and report its score drift.

        Arguments:
          name    = the advisory label (E1 or E3) for the report.
          example = a key of cocoa_test_utils.EXAMPLES with the "emulator" flag.
          label   = one line naming the emulated configuration.

        Returns:
          nothing; a drift of CHI2_TOLERANCE or more fails the test.
        """
        chi2 = u.single_model_chi2(example, tatt=False)
        frozen_ref = self.reference[f"{example}_nla"]
        drift = u.report_chi2_test(
            number=name,
            label=label,
            chi2=chi2,
            ref=frozen_ref,
            tol=u.CHI2_TOLERANCE,
        )
        self.assertLess(drift, u.CHI2_TOLERANCE, msg=f"{example}: frozen EMUL2 drift")

    def _race_check(
        self,
        name,  # advisory identifier printed in the report
        example,  # emulator configuration key in EXAMPLES
        label,  # description of the emulated configuration
    ):
        """Require repeatability after changing and restoring emulator inputs.

        Arguments:
          name    = the advisory label (E2 or E4) for the report.
          example = a key of cocoa_test_utils.EXAMPLES with the "emulator" flag.
          label   = one line naming the emulated configuration.

        Returns:
          nothing; a difference above RACE_TOLERANCE fails the test.

        Raises:
          RuntimeError when OMP_NUM_THREADS is not the required "4"
          (assert_omp_threads).
        """
        u.assert_omp_threads()
        # the call returns a (fresh, tenth) pair; the assignment
        # unpacks it into the two names
        fresh, tenth = u.ten_in_a_row_chi2(example, tatt=False)
        u.report_emul2_race(
            f"{name}: {label}",
            fresh,
            tenth,
        )
        # Emulator accuracy against CAMB is advisory; identical inputs
        # must still give a repeatable numerical likelihood.
        self.assertLess(
            abs(tenth - fresh),
            u.RACE_TOLERANCE,
            msg="The emulated likelihood changed after returning "
                "to its fiducial point.",
        )

    def test_e1_emul2_example1_accuracy(self):
        """emul2 example1: recover its frozen EMUL2 likelihood score."""
        self._accuracy_check(
            "E1",
            "emul2_example1",
            "example1 (cosmic shear, emulated)",
        )

    def test_e2_emul2_example1_race(self):
        """emul2 example1: 10-in-a-row race check, required repeatability."""
        self._race_check(
            "E2",
            "emul2_example1",
            "example1 (cosmic shear, emulated) race check",
        )

    def test_e3_emul2_example2_accuracy(self):
        """emul2 example2: recover its frozen EMUL2 likelihood score."""
        self._accuracy_check(
            "E3",
            "emul2_example2",
            "example2 (3x2pt, emulated)",
        )

    def test_e4_emul2_example2_race(self):
        """emul2 example2: 10-in-a-row race check, required repeatability."""
        self._race_check(
            "E4",
            "emul2_example2",
            "example2 (3x2pt, emulated) race check",
        )


class TestHybridEmulator(unittest.TestCase):
    """Compare the hybrid matter emulator on fixed survey benchmarks.

    The points come from the saved benchmark tables, not from the frozen
    reference state of the other tests in this folder. The test runs when
    the candidate code and networks are installed. Broad-prior
    accuracy exceedances and individual nonfinite candidate predictions are
    advisory. Missing CAMB predictions or a comparison with no valid vectors
    fail the test. Saved Fisher contours do not affect the numerical verdict.
    """

    def test_e5_hybrid_emulator_accuracy(self):
        """Compare the cosmic-shear benchmark."""
        self._compare_hybrid_emulator("shear")

    def test_e5_hybrid_emulator_3x2pt(self):
        """Compare the full 3×2pt benchmark."""
        self._compare_hybrid_emulator("3x2pt")

    def _compare_hybrid_emulator(self, probe):
        """Run the saved 25 broad and 25 focused joint points for one probe.

        Arguments:
          probe = "shear" for tests/fisher_reference/ or "3x2pt" for
                  tests/fisher_reference/3x2pt/; passed on as --probe.

        Returns:
          nothing; the test fails when the driver exits with a nonzero
          status, which under --advisory means an incomplete calculation.
        """
        from datetime import datetime, timezone
        from pathlib import Path
        from shared_test_units.worker_process import run_worker

        project = Path(__file__).resolve().parents[2]
        root = project.parents[1]
        code = Path(
            os.environ.get(
                "EMULATOR_CODE_DIR",
                root / "external_modules/code/emulators/emultrf",
            ),
        )
        data = Path(
            os.environ.get(
                "EMULATOR_DATA_DIR",
                root / "external_modules/data/emultrf",
            ),
        )
        # The CLI uses the installed linear network and the selected hybrid
        # nonlinear network. Missing installations are a skip, while an
        # installed but broken numerical pipeline is a failed test.
        linear = root / "external_modules/data/emultrf/emulmps/npce_emul"
        nonlinear = data / "emulmps/w0wa_mead2020"
        required = [
            code / "emulmps/emulmps.py",
            code / "emulmps/emulmps_emul/emulmps_w0wa.py",
            linear / "emulator_npce.keras",
            linear / "metadata.joblib",
            nonlinear / "emulator_mead2020.keras",
            nonlinear / "metadata.joblib",
        ]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            self.skipTest(
                "Hybrid emulator inputs are not installed: " + ", ".join(missing),
            )

        # Each invocation gets its own output folder. Earlier scientific
        # results are retained, including failed draws and their provenance.
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = project / "chains/hybrid_emulator_tests" / (stamp + "_" + str(
            os.getpid(),
        ))
        environment = os.environ.copy()
        environment["OPENBLAS_NUM_THREADS"] = "1"
        environment["MKL_NUM_THREADS"] = "1"
        environment["VECLIB_MAXIMUM_THREADS"] = "1"
        print(
            f"E5 hybrid emulator vector accuracy ({probe}):",
            output,
            flush=True,
        )
        # frozen names the saved benchmark folder (fisher_reference/), not
        # the tests/frozen/ reference state of the other tests.
        frozen = project / "tests/fisher_reference"
        if "3x2pt" == probe:
            frozen /= "3x2pt"
            focused = frozen / "focused_25_emulator.txt"
        else:
            focused = frozen / "focused_25_joint.txt"
        prior = frozen / "prior_25_joint.txt"
        # The pass counts are quoted out of 25 points per table: a table with a
        # missing row would change that denominator even when every CAMB
        # evaluation succeeds. The list keeps the non-empty lines that are
        # not the "#" column header.
        for path, count in ((prior, 25), (focused, 25)):
            rows = [
                s
                for s in path.read_text().splitlines()
                if s.strip() and not s.startswith("#")
            ]
            self.assertEqual(
                len(rows),
                count,
                str(path),
            )
        result = run_worker(
            [
                sys.executable,
                str(project / "tests/compare_emulator_camb.py"),
                "--probe",
                probe,
                "--limit",
                "0.2",
                "--advisory",
                "--output",
                str(output),
            ],
            cwd=root,
            env=environment,
            check=False,
        )
        self.assertEqual(
            result.returncode,
            0,
            "Emulator vector comparison failed; inspect " + str(output),
        )


# __name__ is "__main__" only when this file runs directly as a
# script; pytest imports the module instead, so this block stays
# idle under pytest. unittest.main runs every test method of the
# classes above and prints one line per method (verbosity=2).

if "__main__" == __name__:
    unittest.main(verbosity=2)
