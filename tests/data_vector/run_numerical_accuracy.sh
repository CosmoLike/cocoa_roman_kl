#!/bin/bash
# Sourced by run_end_to_end.sh. One output folder holds each probe's points,
# numerical controls, prediction distances and figures across the stages.
if [ -z "${RUN_DIR:-}" ]; then
  pfail 'RUN_DIR'
  return 1
fi

SURVEY="${DATA_VECTOR_DIR:?}/accuracy_run.py"
GENERATE="${TESTS_DIR:?}/generate_frozen_reference.py"
ACCURACY="${DATA_VECTOR_DIR:?}/test_accuracy.py"
STEP_THREADS="${THREADS:?}"

# Check both groups before running any of the expensive numerical stages.
# CASES lists below are shared with the corresponding per-probe steps.
ORDINARY_CASES="shear 3x2pt 2x2pt"
ORDINARY_CASES="${ORDINARY_CASES:?} shear_tatt 3x2pt_tatt 2x2pt_tatt"
W0WA_CASES="w0wa_3x2pt"

if [ "${STOP_STAGE:?}" -ge 2 ]; then
  source "${CORE_DIR:?}/shared_test_units/verify_survey_threads.sh" \
    ordinary "${THREADS:?}" ${ORDINARY_CASES:?} || return 1
fi
if [ "${STOP_STAGE:?}" -ge 6 ]; then
  source "${CORE_DIR:?}/shared_test_units/verify_survey_threads.sh" \
    w0wa "${THREADS:?}" ${W0WA_CASES:?} || return 1
fi

if begin_stage 1 "samples"; then
  source "${CORE_DIR:?}/shared_test_units/verify_survey_draws.sh" || return 1
  if [ "${WITH_FISHER}" = 1 ]; then
    source "${DATA_VECTOR_DIR:?}/run_fisher_summaries.sh" || return 1
  fi

  run_step survey_draws "${RANKS:?}" "${SURVEY:?}" draw --mpi \
    || { error "STEP FAILED: survey_draws"; return 1; }
fi

if begin_stage 2 "integration and projection accuracy"; then
  # The Fourier cap scan chooses its own ranks and threads; $(( )) is bash
  # arithmetic. In a one-node Slurm job with RANKS x THREADS of 90 or more
  # it runs 6 ranks of 15 threads in the three-per-socket layout of set_launcher
  # (CAP_BINDING=1, checked first by fourier_cap_preflight); otherwise it
  # keeps THREADS and at most 5 ranks:
  #   Slurm, RANKS=10, THREADS=9   -> 6 x 15, CAP_BINDING=1
  #   Slurm, RANKS=6, THREADS=15   -> 6 x 15, CAP_BINDING=1
  #   Slurm, RANKS=18, THREADS=5   -> 6 x 15, CAP_BINDING=1
  #   no Slurm, RANKS=2, THREADS=4 -> 2 x 4
  #   no Slurm, RANKS=8, THREADS=2 -> 5 x 2
  CAP_RANKS="${RANKS:?}"
  CAP_THREADS="${THREADS:?}"
  CAP_BINDING=0
  if [ -n "${SLURM_JOB_ID:-}" ] && [ "${SLURM_JOB_NUM_NODES:-1}" = 1 ] &&
     [ "$((RANKS * THREADS))" -ge 90 ]; then
    CAP_RANKS=6
    CAP_THREADS=15
    CAP_BINDING=1
  elif [ "${CAP_RANKS}" -gt 5 ]; then
    CAP_RANKS=5
  fi
  STEP_THREADS="${CAP_THREADS:?}"
  if [ "${CAP_BINDING:-}" = 1 ] && ! step_done fourier_cap_scan; then
    run_step fourier_cap_preflight "${CAP_RANKS:?}" \
      "${CORE_DIR:?}/shared_test_units/worker_process.py" --preflight "${PROJECT_DIR:?}" \
      --ranks "${CAP_RANKS:?}" --threads "${STEP_THREADS:?}" \
      --directory "${RUN_DIR:?}" \
      || { error "STEP FAILED: fourier_cap_preflight"; return 1; }
  fi
  run_step fourier_cap_scan "${CAP_RANKS:?}" \
    "${DATA_VECTOR_DIR:?}/nonlimber_settings_scan.py" \
    --fourier-cap-scan --mpi \
    --output "${RUN_FIGURES_DIR:?}/fourier_cap_scan" \
    || warning "TEST FAILED: fourier_cap_scan"
  STEP_THREADS="${THREADS:?}"
  unset -v CAP_BINDING
  source "${DATA_VECTOR_DIR:?}/run_bias_study.sh" || return 1
  GROUP="ordinary"
  CASES="${ORDINARY_CASES:?}"

  # ${CASES:?} is unquoted on purpose, in every loop of this file: bash
  # splits it at the spaces, so the loop runs once per probe:
  #   PROBE = shear, 3x2pt, 2x2pt, shear_tatt, 3x2pt_tatt, 2x2pt_tatt
  for PROBE in ${CASES:?}; do
    run_step "projections_${PROBE:?}" "${RANKS:?}" "${SURVEY:?}" \
      projections \
      --probe "${PROBE:?}" \
      --mpi || { error "STEP FAILED: projections_${PROBE}"; return 1; }
  done

  run_step "thread_checks_${GROUP:?}" "${RANKS:?}" "${SURVEY:?}" \
    preflight \
    --group "${GROUP:?}" \
    --mpi || { error "STEP FAILED: thread checks"; return 1; }

  run_step "block_checks_${GROUP:?}" "${RANKS:?}" "${SURVEY:?}" \
    blocks \
    --group "${GROUP:?}" \
    --mpi || { error "STEP FAILED: probe blocks"; return 1; }

  run_step "paired_times_${GROUP:?}" "${RANKS:?}" "${SURVEY:?}" \
    timing \
    --group "${GROUP:?}" \
    --mpi || { error "STEP FAILED: paired timings"; return 1; }

  # ${RECOMPUTE_OPTION} is unquoted on purpose, here and in every step
  # below: it holds no word or one word (read_options in
  # run_end_to_end.sh). Unquoted, an empty value adds no word to the
  # command; quoted, it would add an empty word '' that argparse
  # rejects ("unrecognized arguments"):
  #   RECOMPUTE_OPTION=""                       -> ... --mpi
  #   RECOMPUTE_OPTION="--recompute-references" -> ... --mpi
  #                                                --recompute-references
  #   "${RECOMPUTE_OPTION}", quoted, with ""    -> ... --mpi ''
  for PROBE in ${CASES:?}; do
    run_step "accuracy_${PROBE:?}" "${RANKS:?}" "${SURVEY:?}" \
      scores \
      --probe "${PROBE:?}" \
      --mpi \
      ${RECOMPUTE_OPTION} \
      || { error "STEP FAILED: accuracy_${PROBE}"; return 1; }
  done

  run_step "apply_${GROUP:?}" 1 "${SURVEY:?}" \
    apply \
    --group "${GROUP:?}" \
    || { error "STEP FAILED: apply_${GROUP}"; return 1; }

  # Compare the ordinary N-models setting after applying the selected controls.
  #
  # run_joint_refinement.sh (in shared_test_units/ of cosmolike_core,
  # shared by the projects) adds one step, nonlimber_joint: the joint
  # refinement of the non-Limber cap and the integration level
  # (nonlimber_joint_refinement.py), on these final settings. source
  # runs it in this shell, so it uses run_step, PROGRESS and the other
  # names of run_end_to_end.sh. When the step finished in an earlier
  # attempt, it first checks the saved record against these settings:
  #   record matches -> "nonlimber_joint 1" stays; run_step skips the step
  #   record differs -> it appends "nonlimber_joint 0"; the step runs again
  source "${CORE_DIR:?}/shared_test_units/run_joint_refinement.sh" || return 1
fi

if begin_stage 4 "N-random-models check"; then
  source "${DATA_VECTOR_DIR:?}/run_nmodels.sh" || return 1
fi

if begin_stage 6 "ΛCDM and w0wa"; then
  GROUP="w0wa"
  CASES="${W0WA_CASES:?}"

  for PROBE in ${CASES:?}; do
    run_step "projections_${PROBE:?}" "${RANKS:?}" "${SURVEY:?}" \
      projections \
      --probe "${PROBE:?}" \
      --mpi || { error "STEP FAILED: projections_${PROBE}"; return 1; }
  done

  run_step "thread_checks_${GROUP:?}" "${RANKS:?}" "${SURVEY:?}" \
    preflight \
    --group "${GROUP:?}" \
    --mpi || { error "STEP FAILED: thread checks"; return 1; }

  run_step "block_checks_${GROUP:?}" "${RANKS:?}" "${SURVEY:?}" \
    blocks \
    --group "${GROUP:?}" \
    --mpi || { error "STEP FAILED: probe blocks"; return 1; }

  run_step "paired_times_${GROUP:?}" "${RANKS:?}" "${SURVEY:?}" \
    timing \
    --group "${GROUP:?}" \
    --mpi || { error "STEP FAILED: paired timings"; return 1; }

  for PROBE in ${CASES:?}; do
    run_step "accuracy_${PROBE:?}" "${RANKS:?}" "${SURVEY:?}" \
      scores \
      --probe "${PROBE:?}" \
      --mpi \
      ${RECOMPUTE_OPTION} \
      || { error "STEP FAILED: accuracy_${PROBE}"; return 1; }
  done

  run_step w0wa_native_post "${RANKS:?}" "${SURVEY:?}" \
    native-post \
    --group w0wa \
    --mpi \
    ${RECOMPUTE_OPTION} \
    || { error "STEP FAILED: native postprocessing"; return 1; }

  run_step "apply_${GROUP:?}" 1 "${SURVEY:?}" \
    apply \
    --group "${GROUP:?}" \
    || { error "STEP FAILED: apply_${GROUP}"; return 1; }
fi

if begin_stage 5 "complete-model costs"; then
  # Stage 6 runs before stage 5, so the table and the costs cover both
  # groups. With LAST_STAGE below 6 the w0wa group has not run, and
  # --group ordinary leaves it out:
  #   LAST_STAGE=5 -> paired_summary_ordinary, survey_costs_ordinary
  #   LAST_STAGE=9 -> paired_summary, survey_costs (ordinary and w0wa)
  if [ "${STOP_STAGE:?}" -lt 6 ]; then
    run_step paired_summary_ordinary "${RANKS:?}" "${SURVEY:?}" \
      table \
      --group ordinary \
      --mpi || warning "TEST FAILED: paired_summary_ordinary"

    run_step survey_costs_ordinary "${RANKS:?}" "${SURVEY:?}" \
      cost \
      --group ordinary \
      --mpi || warning "TEST FAILED: survey_costs_ordinary"
  else
    run_step paired_summary "${RANKS:?}" "${SURVEY:?}" \
      table \
      --mpi || warning "TEST FAILED: paired_summary"

    run_step survey_costs "${RANKS:?}" "${SURVEY:?}" \
      cost \
      --mpi || warning "TEST FAILED: survey_costs"
  fi
fi

if begin_stage 9 "accuracy figures"; then
  run_step survey_figures 1 "${SURVEY:?}" plot \
    || warning "TEST FAILED: survey_figures"
fi

unset -v ORDINARY_CASES W0WA_CASES SURVEY GENERATE ACCURACY GROUP CASES PROBE
