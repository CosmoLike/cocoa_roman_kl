"""Check the n(z) reader caches after live changes of the n(z) selection.

The redshift distributions n(z) of the source and lens bins are read
from histogram files and turned into smooth curves: a midpoint curve,
or the histogram prepared as a few constant cells per input cell (the
preparation factor) and interpolated with Akima splines. The compiled
library caches these curves and the mean redshift of each bin.

The checks live in cosmolike_core/shared_test_units/redshift_checks.py:
live flips of the z-column reading (Z_LOW left edges, Z_MID sample
points), the reconstruction (midpoint curve, histogram plus Akima), the
preparation factor and the stage-1 interpolant must take effect on the
very next query and restore every value bit for bit when the original
selection returns. They run on synthetic histograms, with no cosmology.
This stub only binds those checks to this project's compiled interface:
the machinery under test is the shared core, so the checks are identical
in every project.

Why: a cache that misses a change returns the curve of the previous
selection, and every prediction built on it is wrong without an error.
A failure names the selection whose values differ.

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python -m pytest -s \\
        ./projects/roman_kl/tests/data_vector/test_nz_cache_roundtrip.py
"""
import sys
from pathlib import Path

# The compiled interface lives in the project's interface/ folder.
# start_cocoa.sh puts that folder on the import path only for projects
# enabled in set_installation_options.sh, and this check must run for
# any compiled project, so resolve the interface folder and the shared
# core from this file's own location (tests/data_vector sits four
# levels below Cocoa/, which holds external_modules/code).
_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parents[2] / "interface"))
_CORE_DIR = str(_HERE.parents[4] / "external_modules" / "code"
                / "cosmolike_core")
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)

from shared_test_units.redshift_checks import build_nz_cache_tests
import cosmolike_roman_kl_interface as ci

# pytest collects these module-level names (a name starting with test_
# is a test); each callable carries its parametrization from the shared
# builder.
_suite = build_nz_cache_tests(ci)
test_post_load_boost = _suite["post_load_boost"]
test_zmid_convention_round_trip = _suite["zmid_convention"]
test_reconstruction_round_trip = _suite["reconstruction"]
test_interpolant_round_trip = _suite["interpolant"]
