"""``HarmonicODFReconstructionReport`` refuses statistics no reconstruction can produce.

The report is the evidence a reader judges a pole-figure inversion by, so a negative residual, an
empty basis or a negative-density share outside [0, 1] is a construction-time error, not a number
to explain later. Each case below changes one field of a real report and names the check it
trips. ``test_harmonic_odf.py`` covers the reports the inversion builds.
"""

from __future__ import annotations

import dataclasses
from functools import cache
from typing import Any

import numpy as np
import pytest

from pytex.core import CrystalPlane, MillerIndex
from pytex.texture import HarmonicODF, HarmonicODFReconstructionReport
from tests.unit.test_harmonic_odf import make_measurement_grid, make_synthetic_harmonic_odf


@cache
def _report() -> HarmonicODFReconstructionReport:
    harmonic_odf = make_synthetic_harmonic_odf()
    phase = harmonic_odf.phase
    assert phase is not None
    pole = CrystalPlane(miller=MillerIndex([1, 0, 0], phase=phase), phase=phase)
    figure = harmonic_odf.reconstruct_pole_figure(
        pole,
        sample_directions=make_measurement_grid(),
        include_symmetry_family=True,
        antipodal=True,
    )
    return HarmonicODF.invert_pole_figures(
        (figure,),
        degree_bandlimit=2,
        regularization=1e-8,
        include_symmetry_family=True,
        pole_kernel=harmonic_odf.pole_kernel,
        specimen_symmetry=harmonic_odf.specimen_symmetry,
        phi1_step_deg=60.0,
        big_phi_step_deg=60.0,
        phi2_step_deg=60.0,
        basis_tolerance=1e-10,
    )


def test_a_real_report_survives_being_rebuilt_unchanged() -> None:
    report = _report()
    rebuilt = dataclasses.replace(report)
    assert rebuilt.observation_count == report.observation_count
    assert np.array_equal(rebuilt.predicted_intensities, report.predicted_intensities)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"residual_norm": -1.0}, r"^residual_norm must be non-negative"),
        ({"relative_residual_norm": -1.0}, r"^relative_residual_norm must be non-negative"),
        ({"mean_absolute_error": -1.0}, r"^mean_absolute_error must be non-negative"),
        ({"max_absolute_error": -1.0}, r"^max_absolute_error must be non-negative"),
        ({"regularization": -1.0}, r"^regularization must be non-negative"),
        ({"basis_size": 0}, r"^basis_size must be strictly positive"),
        ({"raw_basis_size": 0}, r"^raw_basis_size must be at least as large as basis_size"),
        ({"quadrature_size": 0}, r"^quadrature_size must be strictly positive"),
        ({"degree_bandlimit": -1}, r"^degree_bandlimit must be non-negative"),
        ({"matrix_rank": 0}, r"^matrix_rank must be strictly positive"),
        ({"crystal_symmetry_order": 0}, r"^crystal_symmetry_order must be strictly positive"),
        ({"specimen_symmetry_order": 0}, r"^specimen_symmetry_order must be strictly positive"),
        ({"coefficient_l2_norm": -1.0}, r"^coefficient_l2_norm must be non-negative"),
        ({"coefficient_max_abs": -1.0}, r"^coefficient_max_abs must be non-negative"),
        ({"negative_density_fraction": 1.5}, r"^negative_density_fraction must lie in \[0, 1\]"),
        ({"negative_density_fraction": -0.1}, r"^negative_density_fraction must lie in \[0, 1\]"),
    ],
)
def test_the_report_refuses_an_impossible_statistic(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        dataclasses.replace(_report(), **changes)


def test_the_predicted_intensities_must_number_the_observations() -> None:
    report = _report()
    with pytest.raises(ValueError):
        dataclasses.replace(report, predicted_intensities=report.predicted_intensities[:-1])


def test_a_report_on_no_observations_is_refused() -> None:
    # With no observations the predicted intensities are empty too, so the shape check passes
    # and the count check is the one that refuses.
    with pytest.raises(ValueError, match=r"^observation_count must be strictly positive"):
        dataclasses.replace(_report(), observation_count=0, predicted_intensities=np.zeros(0))
