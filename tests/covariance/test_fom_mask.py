"""Check the roman_kl 3x2pt mask against covariance row identities."""

from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
CORE = PROJECT.parents[1] / "external_modules/code/cosmolike_core"
sys.path[:0] = [str(PROJECT / name) for name in ("tests", "covariance", "interface")]
sys.path.insert(0, str(CORE))

from shared_test_units.common import make_model
from shared_test_units.covariance_fom import _derivative_inputs, _layout, _resolve


def test_roman_kl_retained_mask_keeps_observable_identity():
    """Retained rows preserve every observable and angular-bin identity."""
    mask_file = PROJECT / "tests/frozen/data/ones.mask"
    mask_table = np.loadtxt(mask_file)
    np.testing.assert_array_equal(mask_table[:, 0], np.arange(2200))
    mask = mask_table[:, 1].astype(bool)

    ci, _, settings, options = _resolve(project=PROJECT)
    inputs, center, _ = _derivative_inputs(project=PROJECT)
    name, = inputs["likelihood"]
    assert name == "roman_kl.combo_3x2pt"
    assert inputs["likelihood"][name]["data_file"] == "roman_kl_3x2.dataset"
    assert len(center) == 37

    with make_model(info=inputs) as model:
        layout = _layout(
            ci=ci,
            like=model.likelihood[name],
            space=options["space"],
            settings=settings,
        )

    assert layout["size"] == 2200
    retained = np.flatnonzero(mask[:2200])
    assert retained.size == 2200
    np.testing.assert_array_equal(layout["native_rows"], retained)
    np.testing.assert_array_equal(layout["covariance_rows"], retained)
