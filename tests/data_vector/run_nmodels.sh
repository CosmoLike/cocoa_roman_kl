#!/bin/bash
# The 50 broad and 25 focused joint draws of the live 3x2pt example.
# Sourced inside stage 4 after the working YAMLs and run copy are prepared.
if [ -z "${RUN_DIR:-}" ]; then
  pfail 'RUN_DIR'
  return 1
fi

# --nmodels and --nmodels-focused (generate_frozen_reference.py):
# compute the stored high-accuracy vectors of the broad and of the
# focused draws of example2, the references of the check below, in the
# run's copy of tests/.
run_step nmodels_frozen_broad "${RANKS:?}" "${GENERATE:?}" \
  --nmodels example2 \
  --mpi \
  || { error "STEP FAILED: nmodels_frozen_broad"; return 1; }

run_step nmodels_frozen_focused "${RANKS:?}" "${GENERATE:?}" \
  --nmodels-focused example2 \
  --mpi \
  || { error "STEP FAILED: nmodels_frozen_focused"; return 1; }

# VAR=x run_step ...: bash sets VAR=x for this call only (as for the
# unit tests of run_end_to_end.sh); the check draws its figure into the
# run's copy of tests/data_vector/figures. The pytest options:
#   - --mpi-nmodels (tests/conftest.py): the ranks split the parameter
#     points among them.
#   - -o addopts=: replace the addopts line of tests/pytest.ini
#     (-v -s -p no:cacheprovider) by nothing; with -q pytest prints one
#     dot per passing check.
#   - -k nmodels: only the tests of test_accuracy.py whose names contain
#     nmodels.
COCOA_ACCURACY_NMODELS_FIGURES="${RUN_FIGURES_DIR:?}" \
  run_step nmodels "${RANKS:?}" -m pytest \
  --mpi-nmodels \
  -o addopts= \
  -p no:cacheprovider \
  -q \
  "${ACCURACY:?}" -k nmodels \
  || warning "TEST FAILED: nmodels"
