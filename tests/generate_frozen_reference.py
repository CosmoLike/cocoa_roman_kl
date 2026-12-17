"""Maintainer tool for replacing the frozen test reference.

These modes replace the inputs or predictions used by the tests.
Review the generated values before committing them.
The implementation lives in cosmolike_core/shared_test_units/freeze.py.

From Cocoa/ with the Cocoa environment active:
    python projects/roman_kl/tests/generate_frozen_reference.py --overwrite

Maintainer modes:
  --overwrite                     rebuild and pin the frozen reference
  --tatt-masks                    rewrite and pin per-mask descriptors
  --baryons                       regenerate and pin feedback vectors
  --refreeze EXAMPLE              refreeze one example from its declared source YAML
  --nmodels [EXAMPLE ...] [--mpi] compute stored N-models vectors
                                  (--changed-rows: changed points only)
  --nmodels-focused example2 [--mpi]  add the 25 focused reference vectors
"""

import os

# The references must be produced under the same OpenMP thread count
# the tests enforce, and before any cobaya/cosmolike import.
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")

import sys

# __file__ is this script's own path; insert(0, ...) puts the tests/
# folder first on the module search path, so the import below finds
# the shim no matter where the script was launched from
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cocoa_test_utils as u

# The data vectors --overwrite regenerates:
# {descriptor dataset: (generating example, TATT flag)},
# the shim's synthetic-vector roster.
VECTORS = u.SYNTHETIC_VECTORS

# The --mask reruns of the comparison sweeps read one frozen TATT
# dataset descriptor per scale-cut mask: identical to the base TATT
# descriptor except for its mask_file line. The harness picks the file
# "<tatt_dataset stem>_<mask>.dataset" for --mask=<mask> (fastpt_masks
# in shared_test_units.CocoaTestHarness). variant -> (base, mask).
TATT_MASK_VARIANTS = {
    "tatt_roman_kl_3x2_ones.dataset": ("tatt_roman_kl_3x2.dataset", "ones.mask"),
    "tatt_roman_kl_shear_ones.dataset": ("tatt_roman_kl_shear.dataset", "ones.mask"),
}


if "__main__" == __name__:
    sys.exit(
        u.freeze_main(
            u,
            script_file=__file__,
            usage=__doc__,
            vectors=VECTORS,
            mask_variants=TATT_MASK_VARIANTS,
        ),
    )
