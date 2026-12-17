"""Resolve Roman KL covariance trials from measured data-vector controls.

The ordinary 3x2pt YAML supplies the MCMC endpoint. The accuracy diagnostic
records the raised-control result for the native L2(1,1,1) case, which
supplies the Postprocessing endpoint. The covariance keeps its own 20 Fourier
bands and non-Limber grid; the three profiles refine a common Gaussian
Limber radial rule. Two further profiles change only halo quadrature.
"""

from pathlib import Path

from shared_test_units.covariance_fom_and_checks import measured_profiles


def profiles():
    """Return five profiles tied to the Roman KL 3x2pt measurements.

    The shared reader checks the selected diagnostic case against its
    applied control record before interpolating the midpoint. The KL
    likelihood uses a separate SVD clustering cutoff, so the covariance
    keeps its own Gaussian non-Limber cutoff.

    Returns:
      Mapping of MCMC, Midpoint, Postprocessing and two halo refinements.
    Raises:
      ValueError when the YAML or measured diagnostic no longer matches
      the declared dataset and selected case.
    """
    project = Path(__file__).resolve().parents[2]
    return measured_profiles(
        project=project,
        example=3,
        likelihood="combo_3x2pt",
        dataset="roman_kl_3x2.dataset",
        post_case="native L2(1,1,1) + raised other controls",
        pk_z_refinement=1,
        fourier=(100000, 4000, 2),
    )
