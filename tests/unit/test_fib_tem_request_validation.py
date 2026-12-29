"""The refusals of the FIB footprint fit and of the zone-axis atlas that no other test reaches.

The footprint fit needs positive scan steps and a rectangle of positive size; a rectangle wider
than the grain is not an error but a placement of length zero at the grain's centroid. The
zone-axis atlas needs a positive reciprocal-space cutoff.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pytex.app.phases import builtin_phase
from pytex.fib.placement import fit_footprint
from pytex.tem.atlas import zone_axis_atlas


def _grain() -> np.ndarray:
    """A 40 x 20 um grain at 0.5 um steps, as in ``test_fib_selection.py``."""

    mask = np.zeros((60, 100), dtype=bool)
    mask[10:50, 10:90] = True
    return mask


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"step_um": (0.0, 0.5)}, r"step_um must be positive"),
        ({"step_um": (0.5, -0.5)}, r"step_um must be positive"),
        ({"length_um": 0.0}, r"The rectangle must have positive length and width"),
        ({"width_um": -1.0}, r"The rectangle must have positive length and width"),
    ],
)
def test_the_footprint_fit_refuses(changes: dict[str, Any], match: str) -> None:
    request: dict[str, Any] = {
        "step_um": (0.5, 0.5),
        "theta_sample_deg": 90.0,
        "length_um": 15.0,
        "width_um": 2.0,
    }
    request.update(changes)
    with pytest.raises(ValueError, match=match):
        fit_footprint(_grain(), **request)


def test_the_footprint_fit_reports_the_steps_before_the_rectangle() -> None:
    with pytest.raises(ValueError, match="step_um must be positive"):
        fit_footprint(
            _grain(), step_um=(0.0, 0.5), theta_sample_deg=0.0, length_um=0.0, width_um=0.0
        )


def test_a_rectangle_wider_than_the_grain_gets_length_zero_at_its_centroid() -> None:
    mask = _grain()
    result = fit_footprint(
        mask, step_um=(0.5, 0.5), theta_sample_deg=0.0, length_um=60.0, width_um=50.0
    )
    assert not result.fits
    assert result.largest_length_um == 0.0
    rows, cols = np.nonzero(mask)
    np.testing.assert_allclose(
        result.center_scan_um, (0.5 * cols.mean(), 0.5 * rows.mean()), atol=1e-9
    )


def test_the_zone_axis_atlas_refuses_a_non_positive_cutoff() -> None:
    phase = builtin_phase("al_fcc").to_phase()
    with pytest.raises(ValueError, match="cutoff_inv_angstrom must be strictly positive"):
        zone_axis_atlas(phase, max_index=1, cutoff_inv_angstrom=0.0)
