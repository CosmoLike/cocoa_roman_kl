"""Check nonlinear SVD galaxy spectra against direct spherical Bessel sums.

The shared checks run against this project's compiled interface.
"""

from pathlib import Path
import sys

import survey_inputs
from survey_inputs import ci
from shared_test_units.covariance_suites.svd import build_svd

(
    survey,
    spectra,
    test_direct_nonlinear_gg,
    test_signed_lens_window_cross,
    test_rank_cap_and_unchanged_fields,
    test_production_binding_and_threads,
    test_rejected_combinations,
    invalid_attempt,
) = build_svd(ci=ci, survey_inputs=survey_inputs, script=__file__)


if __name__ == "__main__" and len(sys.argv) == 4 and sys.argv[1] == "--invalid":
    invalid_attempt(case=sys.argv[2], directory=Path(sys.argv[3]))
