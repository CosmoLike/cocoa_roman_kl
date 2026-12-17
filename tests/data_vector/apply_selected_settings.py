"""Report the selected settings or apply a reviewed report.

The end-to-end run (run_end_to_end.sh) writes no yaml of the repository:
its selections write their choices into the run's working copies,
RUN/yamls/. This file is the command line of the shared module
cosmolike_core/shared_test_units/survey_reporting.py, which documents
how a yaml is edited. Two modes:

  - --compare-yamls WORKING_COPIES --output REPORT: write the settings
    in which the working copies differ from tests/baseline_yamls/ into
    REPORT; no yaml is written. run_end_to_end.sh calls it at the end of
    a run, with REPORT = RUN/recommended_settings.tsv;
  - --from-report REPORT: write the settings of a reviewed report into
    the project's yamls.

Run from the Cocoa/ folder (start_cocoa.sh sourced; no model, no scan):

    python projects/roman_kl/tests/data_vector/apply_selected_settings.py \\
        --from-report RUN_FOLDER/recommended_settings.tsv \\
        [--change-log RUN_FOLDER/yaml_changes.tsv]

A changed yaml prints a line that starts with "CHANGED". A file whose
current value changed after the run is left unchanged, with a message
naming the key; the command then exits with status 1 and the line stays
in the report, to apply by hand.
"""

from pathlib import Path
import sys

# parents[4] of this file is the Cocoa/ folder: parents[0] is
# data_vector/, then tests/, roman_kl/, projects/ and Cocoa/
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "external_modules/code/cosmolike_core"))
from shared_test_units.survey_reporting import main


# __name__ is "__main__" only when this file runs directly as a script.
# SystemExit(status) ends the process with the status main returns.
if "__main__" == __name__:
    raise SystemExit(main(script=__file__))
