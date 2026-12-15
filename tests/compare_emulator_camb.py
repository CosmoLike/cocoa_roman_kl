"""Compare full EMUL2 and CAMB predictions at fixed Roman kinematic-lensing cosmologies.

At each saved point the two routes predict the same shear or 3x2pt
band powers with the same nuisance parameters. On the retained
survey rows, their difference is weighted by the inverse covariance:

    Δχ² = (d_EMUL2 − d_CAMB)ᵀ C⁻¹ (d_EMUL2 − d_CAMB).

The default comparison threshold is Δχ² < 0.2. Use --limit to select a
different threshold when reproducing a diagnostic.

The saved benchmark. The standard run reads tests/fisher_reference/
(cosmic shear) or tests/fisher_reference/3x2pt/ (--probe 3x2pt). Its
benchmark.yaml fixes the likelihood, mask, covariance and MCMC numerical
settings. The 3x2pt benchmark uses a galaxy–shear cap of 225 and an SVD
clustering cap of 4000 with two terms. Each probe has 25 broad-prior and
25 focused draws of the cosmology and nuisance parameters. The joint
focused_25_emulator.txt also enforces the hybrid model’s training support.
The focused draws retain the correlations of the saved bounded Fisher forecast.
The cosmologies satisfy 0.2 < Omega_m < 0.475 and 0.89 <= ns <= 1.04.
The physical baryon density obeys Omega_b h^2 < 0.035 (h = H0/100).
Both routes fix the neutrino mass sum at 0.06 eV and use plain mead2020.
Both routes evaluate exactly the same parameter rows. A run with other
--configuration, --models, --seed or --points values draws or reads its
own points from that configuration's priors, restricted to the same
region.

What a failure means. Without --advisory the exit code counts the points
with Δχ² >= limit together with the incomplete calculations. With --advisory
(the E5 pytest wrapper in data_vector/test_emul2.py) only an incomplete
calculation fails: a CAMB prediction that could not be computed, a
focused table that cannot be read, or no finite distance at all. Results,
failed points included, go to a new directory below chains/. Read its
summary.txt first, then distances.txt and points.txt to find the
cosmologies with a large prediction distance.

Run from activated Cocoa (one project at a time):
    python projects/roman_kl/tests/compare_emulator_camb.py
    mpirun -n 2 --bind-to none python -m mpi4py \
      projects/roman_kl/tests/compare_emulator_camb.py --mpi

MPI assigns independent parameter points or Fisher columns to each rank;
OpenMP accelerates each rank's model evaluations. Keep BLAS at one thread.

Use EMULATOR_CODE_DIR and EMULATOR_DATA_DIR to select candidate checkouts.
COCOA_TEST_INTERFACE_DIR optionally selects an independently built native
interface.

The saved Fisher forecast supplies the focused sample and the 68% and
95% contours. check_fom_convergence.py calls main(fisher=True) for the
separate CAMB-only derivative check.
"""

import argparse
import os
from pathlib import Path
import sys

# Set thread ownership before NumPy, TensorFlow or the native library loads.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = os.environ["OMP_NUM_THREADS"]
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["COBAYA_NOMPI"] = "1"

project = Path(__file__).resolve().parents[1]
root = project.parents[1]
core = root / "external_modules/code/cosmolike_core"
interface = Path(os.environ.get("COCOA_TEST_INTERFACE_DIR", project / "interface"))
sys.path.insert(0, str(core))
sys.path.insert(0, str(interface))
sys.path.insert(0, str(root / "cobaya"))
from shared_test_units.worker_process import RANK_CPUS

import cosmolike_roman_kl_interface as ci
from shared_test_units import (
    run_matter_emulator_prior_check,
    plot_matter_emulator_fisher,
)


def fisher_calibration_columns(
    model,  # initialized Cobaya model at the fiducial point
    likelihood,  # Roman likelihood supplying the tomographic shear-bin layout
    center,  # sampled parameter values at the fiducial point
    steps,  # requested parameters mapped to their absolute stencil steps
    mpi_comm=None,  # MPI communicator accepted by the driver, unused here
):
    """Return exact shear-calibration derivatives for the Fisher test.

    The multiplicative shear calibration m_i of source bin i scales every
    cosmic-shear pair (i, j) by (1 + m_i)(1 + m_j). The derivative with
    respect to m_i is therefore the prepared vector divided by (1 + m_i)
    on the rows of every pair that contains bin i (twice for the auto pair
    i = j). It needs no new prediction and carries no finite-difference
    noise, so the ROMAN_KL_M<i> columns add nothing to the FoM noise estimate.

    The shared Fisher driver calls this at the fiducial state. Reading the
    native vector reuses that state and makes no CAMB call. Source-bin and
    angular-bin counts come from the initialized project likelihood. The
    shortcut holds only for the cosmic-shear likelihood (probe "xi")
    without baryon principal components (PCs): other probes and the
    additive PC templates are not scaled by (1 + m_i), so they keep
    numerical derivatives.

    Arguments:
      model      = the initialized Cobaya model.
      likelihood = its project likelihood (source_ntomo source bins, ncl multipole bins
                   per pair).
      center     = the sampled parameter values of the fiducial point.
      steps      = {name: absolute step} of the differentiated parameters; only
                   calibration names present here get a column.
      mpi_comm   = not used; the shared driver does not pass it.

    Returns:
      {name: (column, column)}. The shared driver expects the derivative at
      step h and at h/2; the exact column is the same at both. An empty
      dictionary when the shortcut does not apply.
    """
    if ("xi" != likelihood.probe or likelihood.use_baryon_pca
            or likelihood.create_baryon_pca):
        return {}
    from cosmolike_notebook_utils.fisher import shear_calibration_derivatives

    # Canonical ordering matters: to_input(dict) changes Cobaya's ordering.
    # check_sampled returns the sampled values in Cobaya's own order, and
    # to_input maps them to every input parameter by name.
    inputs = model.parameterization.to_input(
        sampled_params_values=model.parameterization.check_sampled(center),
    )
    names = ["ROMAN_KL_M" + str(i + 1) for i in range(likelihood.source_ntomo)]
    columns = shear_calibration_derivatives(
        vector=ci.compute_data_vector_masked(),
        calibration=[inputs[name] for name in names],
        nangular=likelihood.ncl,
        real_space=False,
    )
    # Exact algebra has the same result at h and h/2; all other columns
    # still use the shared numerical derivative and convergence check.
    return {name: (columns[:, i], columns[:, i])
            for i, name in enumerate(names) if name in steps}


# E5 compares only points whose CAMB sigma8 lies in this window, the
# fiducial region the samplers reach: random and focused points outside
# it are drawn again; rows of a --points table outside it are not scored.
SIGMA8_WINDOW = (0.6, 1.0)


def main(
    *,
    fisher=False,  # True runs the CAMB Fisher convergence check
    ladders=None,  # named accuracy ladders available to the Fisher check
):
    """Parse the command line and run one emulator or FoM comparison.

    One parser serves two tests. With fisher=False (this file run directly,
    or test_emul2.py E5) it compares the candidate emulator with CAMB. With
    fisher=True (check_fom_convergence.py) it skips the emulator and runs
    the CAMB-only FoM convergence test. Options that belong to only one of
    the two tests are added only in that mode; set_defaults gives the other
    mode's attributes a value so the code below can read them in both.

    The standard benchmark applies when --configuration is the saved
    benchmark.yaml, --models is 25, --seed is 137 and no --points table is
    given. Both theories then read the same saved broad and focused rows. The
    3x2pt focused table also satisfies the candidate emulator’s support.

    Arguments:
      fisher = True for the FoM convergence test, False for the emulator comparison
               (default: False).

    Returns:
      nothing; the process exits with status 0 when every requested
      comparison passed and 1 otherwise. --plot-only redraws a saved
      comparison and exits with status 0.
    """
    description = (
        "Screen the CAMB Fisher FoM with one fixed stencil spacing."
        if fisher else __doc__
    )
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--configuration", default=None)
    parser.add_argument("--benchmark-root", type=Path,
                        help="Run-local copy of tests/fisher_reference")
    parser.add_argument(
        "--probe",
        choices=("shear", "3x2pt"),
        default="shear",
        help="Probe selection for the saved benchmark",
    )
    parser.add_argument(
        "--models",
        type=int,
        default=25,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=137,
    )
    parser.add_argument(
        "--limit",
        type=float,
        default=1.0 if fisher else .2,
        help="Emulator prediction-distance threshold (default 0.2)."
        if not fisher else "Fisher mode uses its separate 1%% relative FoM tolerance.",
    )
    parser.add_argument(
        "--points",
        type=Path,
        help="Named-column parameter table instead of random draws",
    )
    parser.set_defaults(
        no_fisher=False,
        fisher_reference=None,
        plot_only=None,
        validate_fisher_steps=False,
        save_fisher_contours=False,
    )
    if fisher:
        parser.add_argument(
            "--validate-fisher-steps",
            action="store_true",
            help="Explicitly audit full h/h2 and higher-accuracy grids",
        )
        parser.add_argument(
            "--save-fisher-contours",
            action="store_true",
            help="Also integrate bounded contours for future plots",
        )
    else:
        parser.add_argument(
            "--no-fisher",
            action="store_true",
            help="Omit the saved Fisher contour",
        )
        parser.add_argument(
            "--fisher-reference",
            type=Path,
            help="Use a different saved Fisher reference directory",
        )
    parser.add_argument(
        "--output",
        type=Path,
        help="New result directory below project chains/",
    )
    if not fisher:
        parser.add_argument(
            "--plot-only",
            type=Path,
            help="Redraw a completed comparison directory",
        )
    parser.add_argument(
        "--fisher-sample-power",
        type=int,
        default=18,
        help="log2 bounded-Fisher proposals per repetition",
    )
    parser.add_argument(
        "--advisory",
        action="store_true",
        help="Report error sizes; fail only incomplete calculations",
    )
    parser.add_argument(
        "--local-points",
        type=Path,
        default=None,
        help="Named-column table replacing the generated local comparison points",
    )
    parser.add_argument(
        "--mpi",
        action="store_true",
        help="Distribute points and Fisher columns across MPI ranks",
    )
    parser.set_defaults(ladder=None, lcdm=False)
    if fisher and ladders:
        parser.add_argument(
            "--ladder",
            choices=ladders,
            help="Run this accuracy ladder of check_fom_convergence.py",
        )
    args = parser.parse_args()
    if args.ladder and args.validate_fisher_steps:
        parser.error("--ladder belongs to the cheap screen, not --validate-fisher-steps.")
    benchmark = (args.benchmark_root.resolve() if args.benchmark_root is not None
                 else project / "tests/fisher_reference")
    if "3x2pt" == args.probe:
        benchmark /= "3x2pt"
    benchmark_yaml = benchmark / "benchmark.yaml"
    if args.configuration is None:
        args.configuration = str(benchmark_yaml)
    # True when the run uses the saved benchmark yaml; only then is the
    # saved Fisher reference the default source of the plotted contours.
    standard_configuration = (project / args.configuration).resolve() == benchmark_yaml
    # Each rank owns its Cobaya model and native state. The shared test
    # distributes different jobs and lets rank zero write combined results.
    # Cobaya's own MPI remains disabled; this driver owns the work split.
    mpi_comm = None
    if args.mpi:
        from mpi4py import MPI
        mpi_comm = MPI.COMM_WORLD
    elif 1 < int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")):
        parser.error("Use --mpi with mpirun to distribute work without duplicate writes.")
    if 1 > args.models or 0 >= args.limit:
        parser.error("models and limit must be positive")
    points_file = args.points.resolve() if args.points is not None else None
    title = "Roman KL - Cosmic shear" if "shear" == args.probe else "Roman KL - 3x2pt"
    if not fisher and (mpi_comm is None or 0 == mpi_comm.Get_rank()):
        import matplotlib

        matplotlib.rcParams['mathtext.fontset'] = 'stix'
        matplotlib.rcParams['font.family'] = 'STIXGeneral'
        matplotlib.rcParams['mathtext.rm'] = 'Bitstream Vera Sans'
        matplotlib.rcParams['mathtext.it'] = 'Bitstream Vera Sans:italic'
        matplotlib.rcParams['mathtext.bf'] = 'Bitstream Vera Sans:bold'
        matplotlib.rcParams['xtick.bottom'] = True
        matplotlib.rcParams['xtick.top'] = False
        matplotlib.rcParams['ytick.right'] = False
        matplotlib.rcParams['axes.edgecolor'] = 'black'
        matplotlib.rcParams['axes.linewidth'] = '1.0'
        matplotlib.rcParams['axes.labelsize'] = 'medium'
        matplotlib.rcParams['axes.grid'] = True
        matplotlib.rcParams['grid.linewidth'] = '0.0'
        matplotlib.rcParams['grid.alpha'] = '0.18'
        matplotlib.rcParams['grid.color'] = 'lightgray'
        matplotlib.rcParams['legend.labelspacing'] = 0.77
        matplotlib.rcParams['savefig.bbox'] = 'tight'
        matplotlib.rcParams['savefig.format'] = 'pdf'
        matplotlib.rcParams['axes.labelsize'] = 24
        matplotlib.rcParams['xtick.labelsize'] = 22
        matplotlib.rcParams['ytick.labelsize'] = 19
        matplotlib.rcParams['legend.fontsize'] = 22
        matplotlib.rcParams['figure.titlesize'] = 26
    if args.plot_only is not None:
        if mpi_comm is not None and 0 != mpi_comm.Get_rank():
            sys.exit(0)
        output = args.plot_only.resolve()
        saved = output / "source.yaml"
        if saved.is_file():
            from cobaya.yaml import yaml_load_file

            titles = {
                "roman_kl.cosmic_shear": "Roman KL - Cosmic shear",
                "roman_kl.combo_3x2pt": "Roman KL - 3x2pt",
            }
            survey = next(iter(yaml_load_file(str(saved))["likelihood"]))
            title = titles.get(survey, "Roman KL")
        local = output / "local"
        plot_matter_emulator_fisher(
            output=output / "fisher",
            points_file=output / "points.txt",
            distances_file=output / "distances.txt",
            project_name=title,
            local_points_file=local / "points.txt" if local.is_dir() else None,
            local_distances_file=local / "distances.txt" if local.is_dir() else None,
        )
        sys.exit(0)
    output_dir = args.output.resolve() if args.output is not None else None
    local_points = args.local_points.resolve() if args.local_points is not None else None
    # Use both complete point tables for the ordinary prediction comparison.
    fixed_benchmark = (standard_configuration and 25 == args.models
                and 137 == args.seed and points_file is None)
    fisher_reference = args.fisher_reference
    if fisher_reference is not None:
        fisher_reference = fisher_reference.resolve()
    if fixed_benchmark and not fisher:
        points_file = benchmark / "prior_25_joint.txt"
        if local_points is None:
            # The joint E5 sample also enforces the CPL emulator's trained support.
            if args.probe == "3x2pt":
                local_points = benchmark / "focused_25_emulator.txt"
            else:
                local_points = benchmark / "focused_25_joint.txt"
        for required_table in (points_file, local_points):
            if not required_table.is_file():
                parser.error(f"Required benchmark table is missing: {required_table}")
    if standard_configuration and fisher_reference is None:
        fisher_reference = benchmark
    # The joint benchmark writes the original ten-bin amplitude cut as ten
    # equivalent bin cuts so that the bounded Fisher sample uses the same prior.
    amplitude_bias_cuts = {}
    if "3x2pt" == args.probe:
        from cobaya.yaml import yaml_load_file

        source = project / args.configuration
        priors = yaml_load_file(str(source)).get("prior", {})
        scales = (
            1.24,
            1.36,
            1.48,
            1.60,
            1.72,
            1.84,
            1.96,
            2.08,
            2.20,
            2.32,
        )
        for index, scale in enumerate(scales, start=1):
            bias = f"ROMAN_KL_B1_{index}"
            cut = f"amplitude_cut_{bias}"
            if cut in priors:
                expression = (
                    f"lambda As_1e9, {bias}: 0.0 if "
                    f"(As_1e9/2.128048)*({bias}/{scale})**2 <= 8 else -np.inf"
                )
                if priors[cut] != expression:
                    parser.error(f"{cut} differs from the bounded Fisher prior")
                amplitude_bias_cuts[cut] = (
                    "As_1e9",
                    bias,
                    2.128048,
                    scale,
                    8.0,
                )
    os.chdir(root)
    failed = run_matter_emulator_prior_check(
        sigma8_window=SIGMA8_WINDOW,
        amplitude_bias_cuts=amplitude_bias_cuts,
        project=project,
        project_name=title,
        mpi_comm=mpi_comm,
        configuration=args.configuration,
        get_precision=ci.get_inv_cov_masked,
        n_models=args.models,
        seed=args.seed,
        limit=args.limit,
        fisher=fisher,
        fisher_accuracy_ladder=ladders[args.ladder] if args.ladder else None,
        validate_fisher_steps=args.validate_fisher_steps,
        save_fisher_contours=args.save_fisher_contours,
        fisher_reference=None if args.no_fisher else fisher_reference,
        focused_models=25 if fixed_benchmark or local_points is not None else 0,
        output_dir=output_dir,
        fisher_sample_power=args.fisher_sample_power,
        points_file=points_file,
        advisory=args.advisory,
        local_points_file=local_points,
        derivative_provider=fisher_calibration_columns,
    )
    sys.exit(1 if failed else 0)

if "__main__" == __name__:
    main()
