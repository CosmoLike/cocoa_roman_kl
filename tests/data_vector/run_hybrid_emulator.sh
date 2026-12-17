#!/bin/bash
# Sourced by run_end_to_end.sh after the run folder and helpers exist.
if [ -z "${RUN_DIR:-}" ]; then
  pfail 'RUN_DIR'
  return 1
fi
# Stage 7: EMUL2 against CAMB at the hybrid-emulator-test points of each
# probe, on the working copies.
#
# RUN_ABS is the absolute path of the run folder: cd enters it inside
# $(...), a subshell, so the folder of this shell does not change, and
# pwd -P prints it with every symbolic link resolved.
#
# benchmark_prepare (survey_reporting.py benchmarks prepare) writes the settings
# the selections chose into the run's copy of the saved benchmarks,
# RUN/tests/fisher_reference/, and into the live E5 yamls of RUN/yamls/.
# --benchmark-root points compare_emulator_camb.py at that copy; with
# --probe 3x2pt the script reads its 3x2pt/ subfolder.
#
# --output DIR: compare_emulator_camb.py writes its records into DIR
# (summary.txt, distances.txt, points.txt, ...). DIR must be below the
# project's chains/ folder, and the run folder is:
#   shear -> projects/roman_kl/chains/data_vector_tests/<run>/e5_shear/
#   3x2pt -> projects/roman_kl/chains/data_vector_tests/<run>/e5_3x2pt/
# No later step of the run reads these folders. publish_run.sh copies
# their records into tests/data_vector/figures/e5_<probe>/ when the
# user publishes the run.
#
# --advisory: report the error of every point, but do not fail on it.
# Without it, the script exits with status 1 when a point has
# delta_chi2 >= --limit (0.2 by default). With it, the status is 1 only
# when the calculation is incomplete, for example a point where CAMB
# gives no finite result. So the warning below means "the test did not
# finish", not "the emulator is not accurate enough"; the errors are in
# the step log and in RUN/e5_<probe>/:
#   one point at delta_chi2 = 1.7, every point computed
#     with --advisory -> status 0; without it -> status 1
#   CAMB gives no finite result at one point
#     with --advisory -> status 1 and "TEST FAILED: emulator_<probe>"
if begin_stage 7 "hybrid-emulator test: EMUL2 against CAMB"; then
  STEP_THREADS="${THREADS:?}"
  RUN_ABS="$(cd "${RUN_DIR:?}" && pwd -P)" || return 1
  run_step benchmark_prepare 1 "${CORE_DIR:?}/shared_test_units/survey_reporting.py" benchmarks \
    prepare \
    --project "${PROJECT_DIR:?}" \
    --run "${RUN_ABS:?}" \
    || { error "STEP FAILED: benchmark_prepare"; return 1; }
  run_step emulator_shear "${RANKS:?}" "${TESTS_DIR:?}/compare_emulator_camb.py" \
    --benchmark-root "${RUN_ABS:?}/tests/fisher_reference" \
    --probe shear \
    --mpi \
    --advisory \
    --output "${RUN_ABS:?}/e5_shear" \
    || warning "TEST FAILED: emulator_shear"
  run_step emulator_3x2pt "${RANKS:?}" "${TESTS_DIR:?}/compare_emulator_camb.py" \
    --benchmark-root "${RUN_ABS:?}/tests/fisher_reference" \
    --probe 3x2pt \
    --mpi \
    --advisory \
    --output "${RUN_ABS:?}/e5_3x2pt" \
    || warning "TEST FAILED: emulator_3x2pt"
fi
unset -v RUN_ABS
