#!/bin/bash
# The 50 broad and 25 focused joint draws of the live 3x2pt example.
# Sourced inside stage 4 after the working YAMLs and run copy are prepared.
if [ -z "${RUN_DIR:-}" ]; then
  pfail 'RUN_DIR'
  return 1
fi

run_step nmodels_frozen_broad "${RANKS:?}" "${GENERATE:?}" \
  --nmodels example2 \
  --mpi \
  || { error "STEP FAILED: nmodels_frozen_broad"; return 1; }

run_step nmodels_frozen_focused "${RANKS:?}" "${GENERATE:?}" \
  --nmodels-focused example2 \
  --mpi \
  || { error "STEP FAILED: nmodels_frozen_focused"; return 1; }

COCOA_ACCURACY_NMODELS_FIGURES="${RUN_FIGURES_DIR:?}" \
  run_step nmodels "${RANKS:?}" -m pytest \
  --mpi-nmodels \
  -o addopts= \
  -p no:cacheprovider \
  -q \
  "${ACCURACY:?}" -k nmodels \
  || warning "TEST FAILED: nmodels"
