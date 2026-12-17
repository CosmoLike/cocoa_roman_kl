"""Roman KL inputs for the shared survey test drivers."""

SETTINGS = {
    "covariance": {
        "adapter": "roman_kl_covariance",
        "source": "EXAMPLE_EVALUATE_COVARIANCE.yaml",
        "joint": False,
        "matched_derivatives": False,
        "cluster_precision": False,
        "highest": (3, 2, 32, 3, 75),
    },
    "derivative_case": (3, "combo_3x2pt"),
    "bounded_proposal": False,
    "redshift_physical_covariance": True,
    "block_cases": {},
    "block_probe_overrides": {},
    "fisher_reference_suffix": None,
    "two_by_two_parent_examples": {},
    "two_by_two_parent_sampler": 2,
    "fisher_keep_dark_energy": False,
    "fisher_amplitude_benchmark": None,
    "fisher_remove_amplitude_cut": False,
    # The free-bias forecast uses the joint 45-parameter study's FKEM controls.
    "bias_fisher": {
        "integration_accuracy": 2,
        "nonlimber_accuracyboost": 4.0,
        "lmax_nonlimber": 600,
        "nonlimber_lowrank_lmax": 600,
    },
    "bias_production": (2, 4000),
    "bias_fourier_layout": True,
    "projection_gg_cap": "lowrank",
    "benchmarks": (
        ("benchmark.yaml", "shear", "cosmic_shear"),
        ("3x2pt/benchmark.yaml", "w0wa_3x2pt", "combo_3x2pt"),
    ),
    "live_e5": (),
}
