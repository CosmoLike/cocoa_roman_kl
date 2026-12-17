r"""Check pinned inputs and replay saved focused N-models draws.

From Cocoa/ with the Cocoa environment active:
    python projects/roman_kl/tests/check_frozen_inputs.py \
        --replay-focused-draws example2
"""

import os

# Match the project tests before importing code that can initialize OpenMP.
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")

import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cocoa_test_utils as u
from shared_test_units.freeze import check_frozen_inputs_main


if "__main__" == __name__:
    sys.exit(check_frozen_inputs_main(u=u))
