"""Every refusal of `MeasuredPowderPattern` and `PowderPatternComparison`, and their order.

A portable result that is read back from JSON or built by hand is checked at construction, so a
wrong one fails there with a message that names what is wrong. Where an input is wrong in two
ways, the earlier check reports: the name, then the profile, then the unit, then the
uncertainties for a measured pattern; the four arrays, then the fitted statistics, for a
comparison.
"""

from __future__ import annotations

import operator
from typing import Any

import numpy as np
import pytest

from pytex import (
    CRYSTAL_FRAME,
    Lattice,
    MeasuredPowderPattern,
    Phase,
    PowderPattern,
    PowderPatternComparison,
    RadiationSpec,
    SymmetrySpec,
)


def _simulated() -> PowderPattern:
    lattice = Lattice(3.5, 3.5, 3.5, 90.0, 90.0, 90.0, crystal_frame=CRYSTAL_FRAME)
    phase = Phase(
        "analytical test phase",
        lattice=lattice,
        symmetry=SymmetrySpec.from_point_group("m-3m", reference_frame=CRYSTAL_FRAME),
        crystal_frame=CRYSTAL_FRAME,
    )
    return PowderPattern(
        phase=phase,
        radiation=RadiationSpec.cu_ka(),
        reflections=(),
        two_theta_grid_deg=np.arange(20.0, 25.0),
        intensity_grid=np.arange(1.0, 6.0),
    )


def _measured(**changes: Any) -> MeasuredPowderPattern:
    fields: dict[str, Any] = {
        "name": "measured",
        "two_theta_deg": np.array([20.0, 21.0, 22.0]),
        "intensity": np.array([1.0, 4.0, 2.0]),
        "synthetic": True,
    }
    fields.update(changes)
    return MeasuredPowderPattern(**fields)


def _comparison(**changes: Any) -> PowderPatternComparison:
    fields: dict[str, Any] = {
        "measured": _measured(),
        "simulated": _simulated(),
        "two_theta_deg": [20.0, 21.0, 22.0],
        "observed_intensity": [1.0, 4.0, 2.0],
        "calculated_intensity": [1.5, 3.0, 2.0],
        "residual_intensity": [-0.5, 1.0, 0.0],
        "scale_factor": 1.0,
        "background_offset": 0.0,
        "profile_r_factor": 0.2,
        "weighted_profile_r_factor": 0.25,
        "correlation_coefficient": 0.9,
        "weight_model": "unit",
        "fitted_background": False,
    }
    fields.update(changes)
    return PowderPatternComparison(**fields)


# -- MeasuredPowderPattern -----------------------------------------------------------------


def test_a_valid_measured_pattern_keeps_float_arrays_and_freezes_its_metadata() -> None:
    pattern = _measured(standard_uncertainty=[1.0, 2.0, 1.5], metadata={"instrument": "demo"})
    assert pattern.two_theta_deg.dtype == np.float64
    assert pattern.standard_uncertainty is not None
    assert pattern.standard_uncertainty.tolist() == [1.0, 2.0, 1.5]
    assert len(pattern) == 3
    with pytest.raises(TypeError):
        operator.setitem(pattern.metadata, "instrument", "other")


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"name": "   "}, r"name must be non-empty"),
        ({"intensity": np.array([1.0, 2.0])}, r"axis and intensity arrays must align"),
        ({"two_theta_deg": np.array([20.0, np.nan, 22.0])}, r"finite and strictly increasing"),
        ({"intensity": np.array([1.0, np.inf, 2.0])}, r"finite and non-negative"),
        ({"intensity_unit": "photons"}, r"one of counts, counts_per_second, arbitrary\."),
        ({"standard_uncertainty": [1.0, 1.0]}, r"Standard uncertainties must align"),
        ({"standard_uncertainty": [1.0, 0.0, 1.0]}, r"finite and strictly positive"),
        ({"standard_uncertainty": [1.0, np.nan, 1.0]}, r"finite and strictly positive"),
    ],
)
def test_a_measured_pattern_refuses(changes: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _measured(**changes)


def test_a_measured_pattern_reports_its_name_before_its_profile() -> None:
    with pytest.raises(ValueError, match="name must be non-empty"):
        _measured(name="", two_theta_deg=np.array([20.0]), intensity=np.array([1.0]))


def test_a_measured_pattern_reports_its_profile_before_its_unit() -> None:
    with pytest.raises(ValueError, match="only zero intensity"):
        _measured(intensity=np.zeros(3), intensity_unit="photons")


def test_a_measured_pattern_reports_its_unit_before_its_uncertainties() -> None:
    with pytest.raises(ValueError, match="intensity_unit must be one of"):
        _measured(intensity_unit="photons", standard_uncertainty=[1.0])


# -- PowderPatternComparison ---------------------------------------------------------------


def test_a_valid_comparison_holds_float_arrays() -> None:
    comparison = _comparison()
    assert comparison.point_count == 3
    assert comparison.residual_intensity.dtype == np.float64
    assert "R_p = 0.2" in comparison.describe()


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        (
            {
                "two_theta_deg": [20.0],
                "observed_intensity": [1.0],
                "calculated_intensity": [1.0],
                "residual_intensity": [0.0],
            },
            r"must align and contain two points",
        ),
        ({"observed_intensity": [1.0, 4.0]}, r"must align and contain two points"),
        (
            {"calculated_intensity": [1.5, np.nan, 2.0], "residual_intensity": [-0.5, np.nan, 0.0]},
            r"comparison arrays must be finite",
        ),
        ({"two_theta_deg": [20.0, 22.0, 21.0]}, r"angles must be strictly increasing"),
        (
            {"observed_intensity": [-1.0, 4.0, 2.0], "residual_intensity": [-2.5, 1.0, 0.0]},
            r"Observed powder-pattern intensities must be non-negative",
        ),
        ({"residual_intensity": [0.0, 1.0, 0.0]}, r"observed minus calculated"),
        ({"scale_factor": np.nan}, r"PowderPatternComparison\.scale_factor must be finite"),
        (
            {"background_offset": np.inf},
            r"PowderPatternComparison\.background_offset must be finite",
        ),
        (
            {"profile_r_factor": np.nan},
            r"PowderPatternComparison\.profile_r_factor must be finite",
        ),
        (
            {"weighted_profile_r_factor": np.inf},
            r"PowderPatternComparison\.weighted_profile_r_factor must be finite",
        ),
        (
            {"correlation_coefficient": np.nan},
            r"PowderPatternComparison\.correlation_coefficient must be finite",
        ),
        ({"scale_factor": -1.0}, r"scale_factor must be non-negative"),
        ({"profile_r_factor": -0.1}, r"R factors must be non-negative"),
        ({"weighted_profile_r_factor": -0.1}, r"R factors must be non-negative"),
        ({"correlation_coefficient": 1.5}, r"Correlation coefficient must lie in \[-1, 1\]"),
        ({"correlation_coefficient": -1.5}, r"Correlation coefficient must lie in \[-1, 1\]"),
        ({"weight_model": "poisson"}, r"weight model is not recognized"),
    ],
)
def test_a_comparison_refuses(changes: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _comparison(**changes)


def test_a_comparison_reports_its_arrays_before_its_statistics() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        _comparison(two_theta_deg=[22.0, 21.0, 20.0], weight_model="poisson", scale_factor=-1.0)


def test_a_comparison_reports_a_non_finite_statistic_before_a_range() -> None:
    # The scale is range-checked only once every statistic is known to be finite.
    with pytest.raises(ValueError, match="correlation_coefficient must be finite"):
        _comparison(correlation_coefficient=np.nan, scale_factor=-1.0)
