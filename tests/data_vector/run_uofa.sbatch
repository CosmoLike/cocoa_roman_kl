#!/bin/bash
# The #SBATCH lines are options for sbatch, written in the file instead
# of on the command line. bash reads them as comments. sbatch reads them
# until the first command of the script. An option given to sbatch
# before the script name replaces the line here; the words after the
# script name go to the script ("$@" below):
#   sbatch --time=12:00:00 projects/roman_kl/tests/data_vector/run_uofa.sbatch
#     -> a 12-hour limit instead of 18 hours
#
# The job name and the log files: %x is the job name, %j the job ID.
# Job 123456 writes roman_klAcc-123456.out (output) and
# roman_klAcc-123456.err (errors) in the folder where sbatch was called.
#SBATCH --job-name=roman_klAcc
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
# One node, 10 MPI ranks (tasks), at most 5 on each of its two sockets,
# and 9 cores per rank for its OpenMP threads: 10 x 9 = 90 busy cores.
# --mem=0 gives the job all the memory of the node. --exclusive keeps
# other jobs off the node, so no other job uses the cores of the ranks
# or slows the timed steps.
#SBATCH --nodes=1
#SBATCH --ntasks=10
#SBATCH --ntasks-per-node=10
#SBATCH --ntasks-per-socket=5
#SBATCH --cpus-per-task=9
#SBATCH --mem=0
#SBATCH --exclusive
# The time limit (hours:minutes:seconds). Slurm stops the job after 18
# hours; submit again with --resume RUN_FOLDER to continue the run.
#SBATCH --time=18:00:00
# The queue, the quality of service and the account that pays: values
# of one group on the University of Arizona cluster. Change all three
# for another group or site.
#SBATCH --partition=high_priority
#SBATCH --exclude=r5u07n1,r5u08n1,r5u19n1,r5u20n1,r5u24n1
#SBATCH --qos=user_qos_timeifler
#SBATCH --account=timeifler
# The job starts with the environment of the shell that ran sbatch, so
# a job submitted from an activated Cocoa has ROOTDIR (see below).
#SBATCH --export=ALL

# The roman_kl end-to-end test run on one 96-core node of the University of
# Arizona cluster: 10 MPI ranks x 9 OpenMP threads where a step scales.
# Submit from the activated Cocoa/ folder (source start_cocoa.sh first):
#
#   sbatch projects/roman_kl/tests/data_vector/run_uofa.sbatch
#   sbatch projects/roman_kl/tests/data_vector/run_uofa.sbatch --with-fisher
#   sbatch projects/roman_kl/tests/data_vector/run_uofa.sbatch \
#     --resume RUN_FOLDER
#
# The options are those of run_end_to_end.sh. Before submitting, run the
# cheap checks on the login node:
#
#   source projects/roman_kl/tests/data_vector/check_end_to_end.sh
#
# The job writes only into its run folder,
# projects/roman_kl/chains/data_vector_tests/<job id>/. Site-specific module
# loads go here, never into run_end_to_end.sh.

# parenthesis = run in a subshell: the cd and the exports stay inside it
(
  cd "${SLURM_SUBMIT_DIR:?}" || { echo "CD FOLDER FAILED" >&2; exit 1; }

  # sbatch passes ROOTDIR but not the shell functions of start_cocoa.sh
  # (ptop, pfail, ...) that the scripts use
  if [ -z "${ROOTDIR:-}" ]; then
    # The job activates Cocoa itself. start_cocoa.sh removes and makes
    # again the links of the projects inside cobaya/. The jobs of one
    # array (sbatch --array) start together; while one job remakes a
    # link, the import of that likelihood fails in another job. So each
    # array task first waits 5 s plus 25 s per index. $(( )) is bash
    # arithmetic; ${SLURM_ARRAY_TASK_ID:-0} is 0 outside an array:
    #   sbatch run_uofa.sbatch              -> sleep 5
    #   sbatch --array=0-2 run_uofa.sbatch  -> tasks 0, 1, 2 sleep 5, 30, 55
    # A job submitted from an activated Cocoa has ROOTDIR and skips this.
    sleep "$((5 + ${SLURM_ARRAY_TASK_ID:-0} * 25))" || exit 1
    if [ -z "${CONDA_PREFIX:-}" ]; then
      source ~/.bashrc || exit 1
      if [ -z "${ROOTDIR:-}" ]; then
        conda activate cocoa || exit 1
      fi
    fi
  fi
  if [ -n "${ROOTDIR:-}" ]; then
    source "${ROOTDIR:?}/installation_scripts/flags_derived.sh" --functions-only || exit 1
  else
    source start_cocoa.sh || exit 1
  fi

  # Step two of "Running the tests" in tests/data_vector/README.md (Linux):
  # OpenMP settings and one thread per BLAS library. The steps that scale
  # use COCOA_RANKS MPI ranks of OMP_NUM_THREADS threads each
  #
  # One export sets and exports every NAME=VALUE word after it:
  #   - OMP_NUM_THREADS: OpenMP threads per rank, the --cpus-per-task (9)
  #   - COCOA_RANKS: MPI ranks, the --ntasks (10); run_end_to_end.sh
  #     reads it
  #   - OMP_DYNAMIC=FALSE: OpenMP may not lower the thread count itself
  #   - OMP_PLACES=cores, OMP_PROC_BIND=close: each thread stays on one
  #     physical core, next to the other cores of its rank
  #   - OPENBLAS_*, MKL_, VECLIB_MAXIMUM_ and NUMEXPR_NUM_THREADS: the
  #     linear-algebra libraries under NumPy (OpenBLAS, Intel MKL, Apple
  #     vecLib, NumExpr). Each one can start a thread pool of its own;
  #     1 keeps every rank at its OpenMP threads.
  # Example: a rank bound to cores 0-8 runs its 9 OpenMP threads on
  # cores 0, 1, ..., 8, one each. A NumPy matrix product inside that
  # rank runs on one thread instead of adding threads on those cores.
  export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-9}" \
    COCOA_RANKS="${SLURM_NTASKS:?}" \
    OMP_DYNAMIC=FALSE \
    OMP_PROC_BIND=close \
    OMP_PLACES=cores \
    OPENBLAS_NUM_THREADS=1 \
    OPENBLAS_DEFAULT_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

  # the run folder is named after the job ID, unless COCOA_RUN_NAME is set
  export COCOA_RUN_NAME="${COCOA_RUN_NAME:-${SLURM_JOB_ID:?}}"

  # "$@" passes the options given to sbatch
  source projects/roman_kl/tests/data_vector/run_end_to_end.sh "$@"
)
