#!/bin/bash
# Frozen fiducial checks; sourced after run_end_to_end.sh prepares the run.
if [ -z "${RUN_DIR:-}" ]; then
  pfail 'RUN_DIR'
  return 1
fi

if begin_stage 3 "fiducial checks"; then
  STEP_THREADS="${THREADS:?}"
  # -k EXPRESSION keeps the tests whose names (with their class and file
  # names) match it; "not WORD" drops every test whose name contains
  # WORD. FILTER drops the long native and focused accuracy scans, the
  # FAST-PT sweeps (the two steps below), the hybrid-emulator (E5) checks
  # and the N-random-models check (run_nmodels.sh).
  FILTER="not TestNativeIntegrationAccuracy"
  FILTER="${FILTER:?} and not TestFocusedNativeAccuracy"
  FILTER="${FILTER:?} and not TestFocusedFullAccuracy"
  FILTER="${FILTER:?} and not focused_native_accuracy"
  FILTER="${FILTER:?} and not TestCfastptVsFastptSweep"
  FILTER="${FILTER:?} and not TestHybridEmulator"
  FILTER="${FILTER:?} and not nmodels"
  FILTER="${FILTER:?} and not e5"
  # The pytest options of this step. tests/conftest.py defines
  # --mpi-classes, --mpi-fastpt and --mpi-nmodels;
  # shared_test_units/harness.py of cosmolike_core defines
  # --install-records and --high.
  #   - --mpi-classes: each MPI rank runs only its share of the selected
  #     checks; checks that share one setup go to the same rank. Rank 0
  #     prints the share of each rank ("Fiducial tests per rank: [...]").
  #   - -o addopts=: replace the addopts line of tests/pytest.ini
  #     (-v -s -p no:cacheprovider) by nothing, so only the options
  #     written here apply. For each passing check, pytest prints:
  #     without it -> the check's name, its report and PASSED (-v -s)
  #     with it    -> one dot (-q)
  #   - -p no:cacheprovider: pytest writes no .pytest_cache folder.
  #   - --install-records: the checks that save their printed values
  #     (photo-z conventions, FAST-PT sweeps, HMCode2020 against EE2
  #     tables) write the published copy; in a run, that is the run's
  #     copy of tests/. For the record of the FAST-PT sweeps:
  #     with it    -> RUN/tests/data_vector/figures/fastpt_grid_comparison.json
  #     without it -> RUN/test_records/fastpt_grid_comparison.json
  run_step fiducial_pytest "${RANKS:?}" -m pytest \
    --mpi-classes \
    -o addopts= \
    -p no:cacheprovider \
    -q \
    "${DATA_VECTOR_DIR:?}" -k "${FILTER:?}" --install-records \
    || warning "TEST FAILED: fiducial_pytest"

  # --mpi-fastpt: the ranks split the FAST-PT probes and alignment points
  # among them. Only one of --mpi-classes, --mpi-fastpt and --mpi-nmodels
  # may be given; tests/conftest.py stops the run otherwise.
  run_step fastpt_default "${RANKS:?}" -m pytest \
    --mpi-fastpt \
    -o addopts= \
    -p no:cacheprovider \
    -q \
    "${DATA_VECTOR_DIR:?}/test_matter_power.py::TestCfastptVsFastptSweep" --install-records \
    || warning "TEST FAILED: fastpt_default"

  # --high=1: the same sweep at the HIGH_ACCURACY settings, applied to
  # both FAST-PT implementations
  run_step fastpt_high "${RANKS:?}" -m pytest \
    --mpi-fastpt \
    -o addopts= \
    -p no:cacheprovider \
    -q \
    "${DATA_VECTOR_DIR:?}/test_matter_power.py::TestCfastptVsFastptSweep" --high=1 --install-records \
    || warning "TEST FAILED: fastpt_high"

  run_step photoz_figures 1 \
    "${DATA_VECTOR_DIR:?}/generate_photoz_convention_figure.py" \
    --output-dir "${RUN_FIGURES_DIR:?}" \
    || warning "TEST FAILED: photoz_figures"

  run_step scale_cut_figure 1 \
    "${DATA_VECTOR_DIR:?}/test_nonlimber.py" \
    --plot-scale-cuts "${RUN_FIGURES_DIR:?}/fourier_scale_cuts" \
    || warning "TEST FAILED: scale_cut_figure"

  run_step nonlinear_figure 1 "${DATA_VECTOR_DIR:?}/test_matter_power.py" \
    --redraw "${RUN_FIGURES_DIR:?}" \
    || warning "TEST FAILED: nonlinear_figure"

  run_step ee2_benchmark 1 "${DATA_VECTOR_DIR:?}/test_matter_power.py" \
    --ee2-benchmark "${RUN_DIR:?}/ee2_modifications" \
    --install \
    || warning "TEST FAILED: ee2_benchmark"
fi
unset -v FILTER
