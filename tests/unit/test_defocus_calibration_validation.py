"""Every refusal of `PoleFigureDefocusCalibration`, and the order in which they are made.

A calibration read back from JSON or built by hand is checked at construction. The tilt rings
are checked first, then each ring's factor, intensity, spread and count, then that the factors
are the ring intensities over the lowest-tilt ring's, and last the background and the reducer.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pytex import CRYSTAL_FRAME, Lattice, Phase, PoleFigureDefocusCalibration, SymmetrySpec
from pytex.core.lattice import CrystalPlane, MillerIndex


def _pole() -> CrystalPlane:
    lattice = Lattice(3.52, 3.52, 3.52, 90.0, 90.0, 90.0, crystal_frame=CRYSTAL_FRAME)
    phase = Phase(
        "synthetic nickel reference",
        lattice=lattice,
        symmetry=SymmetrySpec.from_point_group("m-3m", reference_frame=CRYSTAL_FRAME),
        crystal_frame=CRYSTAL_FRAME,
    )
    return CrystalPlane(MillerIndex((1, 1, 1), phase=phase), phase=phase)


def _calibration(**changes: Any) -> PoleFigureDefocusCalibration:
    fields: dict[str, Any] = {
        "pole": _pole(),
        "tilt_deg": [0.0, 30.0, 60.0],
        "defocus_factors": [1.0, 0.8, 0.5],
        "ring_intensities": [100.0, 80.0, 50.0],
        "azimuthal_relative_std": [0.0, 0.01, 0.02],
        "ring_counts": [4, 4, 4],
        "reference_tilt_deg": 0.0,
        "reference_intensity": 100.0,
        "background": 10.0,
        "reducer": "median",
        "synthetic": True,
    }
    fields.update(changes)
    return PoleFigureDefocusCalibration(**fields)


def test_a_valid_calibration_holds_float_arrays_and_read_only_counts() -> None:
    calibration = _calibration()
    assert calibration.tilt_deg.dtype == np.float64
    assert calibration.ring_counts.dtype == np.int64
    assert calibration.ring_counts.flags.writeable is False
    assert calibration.max_azimuthal_relative_std == pytest.approx(0.02)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        (
            {
                "tilt_deg": [0.0],
                "defocus_factors": [1.0],
                "ring_intensities": [100.0],
                "azimuthal_relative_std": [0.0],
                "ring_counts": [4],
            },
            r"at least two tilt rings",
        ),
        ({"tilt_deg": [0.0, 30.0, 30.0]}, r"finite and strictly increasing"),
        ({"tilt_deg": [0.0, np.nan, 60.0]}, r"finite and strictly increasing"),
        (
            {"tilt_deg": [-5.0, 30.0, 60.0], "reference_tilt_deg": -5.0},
            r"must lie in \[0, 90\] degrees",
        ),
        ({"tilt_deg": [0.0, 30.0, 95.0]}, r"must lie in \[0, 90\] degrees"),
        ({"defocus_factors": [1.0, 0.0, 0.5]}, r"Defocusing factors must be positive and finite"),
        ({"defocus_factors": [1.0, np.inf, 0.5]}, r"factors must be positive and finite"),
        ({"defocus_factors": [2.0, 0.8, 0.5]}, r"normalized to one"),
        ({"ring_intensities": [100.0, -80.0, 50.0]}, r"ring intensities must be positive"),
        ({"azimuthal_relative_std": [0.0, -0.01, 0.0]}, r"deviations must be non-negative"),
        ({"ring_counts": [4, 4]}, r"one positive count per tilt ring"),
        ({"ring_counts": [4, 0, 4]}, r"one positive count per tilt ring"),
        ({"reference_tilt_deg": 30.0}, r"reference_tilt_deg must equal the lowest calibrated tilt"),
        ({"reference_intensity": 90.0}, r"reference_intensity must equal the lowest-tilt ring"),
        ({"defocus_factors": [1.0, 0.7, 0.5]}, r"ring intensities divided by reference intensity"),
        ({"background": -1.0}, r"background must be finite and non-negative"),
        ({"background": np.nan}, r"background must be finite and non-negative"),
        ({"reducer": "mode"}, r"reducer must be 'mean' or 'median'"),
    ],
)
def test_a_calibration_refuses(changes: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _calibration(**changes)


def test_a_calibration_reports_its_tilts_before_its_rings() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        _calibration(
            tilt_deg=[60.0, 30.0, 0.0], defocus_factors=[2.0, 0.8, 0.5], ring_counts=[0, 0, 0]
        )


def test_a_calibration_reports_its_rings_before_its_reference() -> None:
    with pytest.raises(ValueError, match="one positive count per tilt ring"):
        _calibration(ring_counts=[4, 0, 4], reference_tilt_deg=30.0, reducer="mode")


def test_a_calibration_reports_its_reference_before_its_background_and_reducer() -> None:
    with pytest.raises(ValueError, match="reference_intensity must equal"):
        _calibration(reference_intensity=90.0, background=-1.0, reducer="mode")


def test_a_calibration_reports_its_background_before_its_reducer() -> None:
    with pytest.raises(ValueError, match="background must be finite"):
        _calibration(background=-1.0, reducer="mode")
