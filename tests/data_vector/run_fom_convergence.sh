#!/bin/bash
# Sourced by run_end_to_end.sh after the run folder and helpers exist.
if [ -z "${RUN_DIR:-}" ]; then
  pfail 'RUN_DIR'
  return 1
fi
# Stage 8: the FoM convergence screens of each probe. RUN_ABS,
# benchmark_prepare and --benchmark-root work as in
# run_hybrid_emulator.sh (stage 7); run_step skips benchmark_prepare
# when stage 7 already ran it. --output DIR: check_fom_convergence.py
# writes its records into RUN/fom_<probe>/; publish_run.sh copies them
# into tests/fisher_reference/fom_<probe>/.
if begin_stage 8 "FoM convergence"; then
  STEP_THREADS="${THREADS:?}"
  RUN_ABS="$(cd "${RUN_DIR:?}" && pwd -P)" || return 1
  run_step benchmark_prepare 1 "${CORE_DIR:?}/shared_test_units/survey_reporting.py" benchmarks \
    prepare \
    --project "${PROJECT_DIR:?}" \
    --run "${RUN_ABS:?}" \
    || { error "STEP FAILED: benchmark_prepare"; return 1; }
  run_step fom_shear "${RANKS:?}" "${TESTS_DIR:?}/check_fom_convergence.py" \
    --benchmark-root "${RUN_ABS:?}/tests/fisher_reference" \
    --mpi \
    --probe shear \
    --output "${RUN_ABS:?}/fom_shear" \
    || warning "TEST FAILED: fom_shear"
  run_step fom_3x2pt "${RANKS:?}" "${TESTS_DIR:?}/check_fom_convergence.py" \
    --benchmark-root "${RUN_ABS:?}/tests/fisher_reference" \
    --mpi \
    --probe 3x2pt \
    --output "${RUN_ABS:?}/fom_3x2pt" \
    || warning "TEST FAILED: fom_3x2pt"
fi
unset -v RUN_ABS
