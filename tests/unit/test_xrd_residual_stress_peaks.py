"""Where ``locate_stress_peak`` puts a peak whose position is known exactly.

Each scan here is a single-line (Cu K-alpha1) Gaussian placed at a known angle on a flat
background, noise-free, so a location method that is symmetric about the peak must return that
angle to rounding. The cases are the ones the stress suites (``test_xrd_residual_stress.py``,
``test_app_xrd_stress.py``) did not reach: a location without the Lorentz-polarization-absorption
correction, a parabola through a top narrower than five points, and a split top the parabola
cannot resolve.
"""

from __future__ import annotations

import numpy as np
import pytest

from pytex.diffraction.xrd import RadiationSpec
from pytex.diffraction.xrd_measurement import MeasuredPowderPattern
from pytex.diffraction.xrd_residual_stress import StressScan, locate_stress_peak

CU_KA1 = RadiationSpec.cu_ka()
CENTRE_DEG = 140.0
BACKGROUND = 100.0


def _scan(net: np.ndarray, axis: np.ndarray) -> StressScan:
    pattern = MeasuredPowderPattern(
        name="known peak",
        two_theta_deg=axis,
        intensity=BACKGROUND + net,
        radiation=CU_KA1,
        synthetic=True,
    )
    return StressScan(phi_deg=0.0, psi_deg=20.0, pattern=pattern)


def _gaussian_scan(*, fwhm_deg: float, step_deg: float, height: float = 10000.0) -> StressScan:
    half_span = 10.0
    count = round(2.0 * half_span / step_deg) + 1
    axis = CENTRE_DEG + np.linspace(-half_span, half_span, count)
    net = height * np.exp(-4.0 * np.log(2.0) * ((axis - CENTRE_DEG) / fwhm_deg) ** 2)
    return _scan(net, axis)


@pytest.mark.parametrize("method", ["pseudo_voigt", "parabola", "centroid"])
def test_without_the_lpa_correction_a_symmetric_peak_is_found_where_it_was_put(
    method: str,
) -> None:
    """The correction tilts the profile; without it, the symmetric peak stays where it was put."""

    peak = locate_stress_peak(
        _gaussian_scan(fwhm_deg=0.8, step_deg=0.02),
        method=method,  # type: ignore[arg-type]
        expected_two_theta_deg=CENTRE_DEG,
        window_deg=6.0,
        expected_fwhm_deg=0.8,
        lpa_correction=False,
    )
    assert peak.two_theta_deg == pytest.approx(CENTRE_DEG, abs=2.0e-4)
    assert peak.two_theta_uncertainty_deg > 0.0
    assert peak.lpa_corrected is False


def test_the_lpa_correction_moves_the_located_peak() -> None:
    """The comparison above means something only if the correction does change the answer."""

    scan = _gaussian_scan(fwhm_deg=0.8, step_deg=0.02)
    located = {
        flag: locate_stress_peak(
            scan,
            method="centroid",
            expected_two_theta_deg=CENTRE_DEG,
            window_deg=6.0,
            expected_fwhm_deg=0.8,
            lpa_correction=flag,
        ).two_theta_deg
        for flag in (True, False)
    }
    assert located[True] != pytest.approx(located[False], abs=1.0e-4)


def test_a_parabola_through_a_top_narrower_than_five_points_uses_the_five_around_the_maximum() -> (
    None
):
    """On a coarse step only the maximum lies above the top fraction: three coefficients need
    more points than that, so the fit takes the two either side of it."""

    peak = locate_stress_peak(
        _gaussian_scan(fwhm_deg=0.25, step_deg=0.1),
        method="parabola",
        expected_two_theta_deg=CENTRE_DEG,
        window_deg=6.0,
        expected_fwhm_deg=0.25,
        lpa_correction=False,
    )
    assert peak.two_theta_deg == pytest.approx(CENTRE_DEG, abs=1.0e-6)


def test_a_split_top_makes_the_parabola_refuse_instead_of_reporting_the_dip() -> None:
    """Two horns over a shallow dip: a parabola through them opens upward, and its vertex is the
    bottom of the dip, not a peak. The location refuses and says what to do instead."""

    step = 0.02
    axis = CENTRE_DEG + np.arange(-300, 301) * step
    net = np.zeros(axis.size)
    middle = axis.size // 2
    net[middle - 12 : middle + 13] = 8500.0
    net[middle - 15 : middle - 9] = 10000.0
    net[middle + 10 : middle + 16] = 10000.0
    with pytest.raises(ValueError, match=r"opens upward; the peak top is not resolved"):
        locate_stress_peak(
            _scan(net, axis),
            method="parabola",
            expected_two_theta_deg=CENTRE_DEG,
            window_deg=6.0,
            expected_fwhm_deg=0.2,
            lpa_correction=False,
        )
