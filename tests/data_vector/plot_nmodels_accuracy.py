r"""Redraw N-models accuracy from the saved broad and focused results.

From Cocoa/ with the Cocoa environment active:
    python projects/roman_kl/tests/data_vector/plot_nmodels_accuracy.py \
        --plot-nmodels example2 \
        --output projects/roman_kl/chains/plot_nmodels/nmodels75.png
"""

import os

# Match the project tests before importing code that can initialize OpenMP.
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")

import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cocoa_test_utils as u
from shared_test_units.freeze import plot_nmodels_accuracy_main


if "__main__" == __name__:
    sys.exit(plot_nmodels_accuracy_main(u=u))
