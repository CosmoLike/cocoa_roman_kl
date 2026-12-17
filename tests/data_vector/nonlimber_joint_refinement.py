"""The joint refinement of the non-Limber cap and the integration level (roman_kl).

When the MCMC non-Limber setting of the 3x2pt example is refined, does the
error come from the cap (with its early exits) or from the integration
level? The study lives in the shared module
external_modules/code/cosmolike_core/shared_test_units/nonlimber_checks.py:
its docstring explains the settings, the rows and the records. This driver
gives the project's inputs: the Fourier-space 3x2pt blocks (band powers)
and the projection the example runs (low-rank clustering, FKEM
galaxy-galaxy lensing); the boundary points follow the shared rule
(edge_points).

Outputs in --output-dir (default
projects/roman_kl/chains/nonlimber_joint_refinement/):
nonlimber_cap_reference.json, .npz (detail vectors) and .txt (the
tables). The level-7 vectors go to the reference store.

Run from the Cocoa/ folder with start_cocoa.sh sourced:

    OMP_NUM_THREADS=5 python \\
        projects/roman_kl/tests/data_vector/nonlimber_joint_refinement.py --dry-run
    OMP_NUM_THREADS=5 mpirun -n 2 --bind-to none python -m mpi4py \\
        projects/roman_kl/tests/data_vector/nonlimber_joint_refinement.py --mpi

--dry-run runs the configuration, initialization and A/B/A checks, times
one evaluation of every setting, prints the plan and writes nothing.
"""

import os

# OpenMP and BLAS read these when the compiled libraries load, so they are
# set before numpy, Cobaya or cosmolike is imported. Cobaya's own MPI stays
# off: with --mpi the study splits the points.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["COBAYA_NOMPI"] = "1"

import sys

# The tests folder is not a package; put it on the import path so the
# project's harness (tests/cocoa_test_utils.py) imports from any folder.
TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TESTS_DIR)
sys.path.insert(0, os.path.join(os.path.dirname(TESTS_DIR), "interface"))
import cocoa_test_utils as u

from shared_test_units.nonlimber_checks import JointRefinement, main
from shared_test_units.survey_points_and_blocks import OPTICAL_BLOCKS


# The example computes galaxy clustering with the low-rank SVD engine
# (nonlimber_lowrank_gg 1) up to its own cap nonlimber_lowrank_lmax, and
# galaxy-galaxy lensing with FKEM below lmax_nonlimber. Every setting keeps
# the engine, its rank and its cap (read back and recorded): the joint
# table refines the integration level, the FKEM cap and the radial grid
# around the shipped engine. The engine's own truncation is a separate
# check (the engine-cap study of nonlimber_settings_scan.py).
study = JointRefinement(
    project="roman_kl",
    probe="3x2pt",
    space="fourier",
    sizes_getter="compute_data_vector_3x2pt_fourier_sizes",
    blocks=OPTICAL_BLOCKS,
    split=("gs", "gg"),
    projection={
        "nonlimber_lowrank_gg": 1,
        "adopt_limber_gg": 0,
        "adopt_limber_gs": 0,
    },
    extra_keys=(
        "nonlimber_lowrank_rank",
        "nonlimber_lowrank_lmax",
    ),
    notes=(
        "galaxy clustering uses the low-rank engine at the shipped rank and cap "
        "in every setting; lmax_nonlimber is the FKEM cap of galaxy-galaxy lensing",
        "Fourier space: the early exits do not act on band powers",
    ),
)


if "__main__" == __name__:
    sys.exit(main(u=u, study=study, script=__file__))
