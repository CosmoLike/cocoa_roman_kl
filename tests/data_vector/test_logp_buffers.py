"""Check native likelihood scoring with strided and read-only inputs.

The shared check builds a tiny synthetic masked measurement, independent
of the frozen data and CAMB. Run with pytest after sourcing start_cocoa.sh.
"""

from shared_test_units.small_suites import check_logp_buffers


def test_logp_buffers(tmp_path):
    """Every array representation must give the same masked likelihood."""
    check_logp_buffers(
        project="roman_kl",
        space="fourier",
        tmp_path=tmp_path,
    )
