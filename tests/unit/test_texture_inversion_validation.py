"""The refusals of the pole-figure inversions that no other test reaches.

The discrete inversion's report is the evidence a reader judges the fit by, so a negative
residual or an empty dictionary is a construction-time error; each case changes one field of
a real report. The harmonic inversion checks its figures before it builds anything: at least
one, all of one phase in one specimen frame, a non-negative weight, and a sample symmetry in
that frame. The fit statistics are checked before the problem's counts.
"""

from __future__ import annotations

import dataclasses
from functools import cache
from typing import Any

import numpy as np
import pytest

from pytex.core import CrystalPlane, MillerIndex
from pytex.core.frames import ReferenceFrame
from pytex.texture import ODF, HarmonicODF, KernelSpec, ODFInversionReport, PoleFigure
from tests.unit.test_harmonic_odf import make_measurement_grid, make_synthetic_harmonic_odf
from tests.unit.test_texture import make_orientation_set

# -- the discrete inversion's report -------------------------------------------------------


@cache
def _report() -> ODFInversionReport:
    orientations, phase = make_orientation_set()
    kernel = KernelSpec(name="von_mises_fisher", halfwidth_deg=8.0)
    true_odf = ODF.from_orientations(orientations, weights=[3.0, 1.0], kernel=kernel)
    pole = CrystalPlane(miller=MillerIndex([1, 0, 0], phase=phase), phase=phase)
    directions = np.asarray(make_measurement_grid())
    figure = PoleFigure(
        pole=pole,
        sample_directions=directions,
        intensities=np.asarray(
            true_odf.evaluate_pole_density(pole, directions, include_symmetry_family=False)
        ),
        specimen_frame=orientations.specimen_frame,
        antipodal=True,
        sampling="sampled_density",
    )
    return ODF.invert_pole_figures(
        (figure,),
        orientation_dictionary=orientations,
        kernel=kernel,
        include_symmetry_family=False,
        max_iterations=50,
    )


def test_a_real_discrete_report_survives_being_rebuilt_unchanged() -> None:
    report = _report()
    assert dataclasses.replace(report).observation_count == report.observation_count


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"residual_norm": -1.0}, r"ODFInversionReport\.residual_norm must be non-negative"),
        (
            {"relative_residual_norm": -1.0},
            r"ODFInversionReport\.relative_residual_norm must be non-negative",
        ),
        (
            {"mean_absolute_error": -1.0},
            r"ODFInversionReport\.mean_absolute_error must be non-negative",
        ),
        (
            {"max_absolute_error": -1.0},
            r"ODFInversionReport\.max_absolute_error must be non-negative",
        ),
        ({"iterations": 0}, r"ODFInversionReport\.iterations must be strictly positive"),
        ({"regularization": -1.0}, r"ODFInversionReport\.regularization must be non-negative"),
        (
            {"observation_count": 0, "predicted_intensities": np.zeros(0)},
            r"ODFInversionReport\.observation_count must be strictly positive",
        ),
        ({"dictionary_size": 0}, r"ODFInversionReport\.dictionary_size must be strictly"),
        (
            {"dictionary_coverage_ratio": 0.0},
            r"ODFInversionReport\.dictionary_coverage_ratio must be positive",
        ),
    ],
)
def test_the_discrete_report_refuses(changes: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        dataclasses.replace(_report(), **changes)


def test_the_discrete_report_reports_a_fit_statistic_before_a_count() -> None:
    with pytest.raises(ValueError, match="max_absolute_error"):
        dataclasses.replace(_report(), max_absolute_error=-1.0, iterations=0)


# -- the harmonic inversion ----------------------------------------------------------------


@cache
def _figure() -> PoleFigure:
    harmonic_odf = make_synthetic_harmonic_odf()
    phase = harmonic_odf.phase
    assert phase is not None
    pole = CrystalPlane(miller=MillerIndex([1, 0, 0], phase=phase), phase=phase)
    return harmonic_odf.reconstruct_pole_figure(
        pole,
        sample_directions=make_measurement_grid(),
        include_symmetry_family=True,
        antipodal=True,
    )


def _invert(figures: tuple[PoleFigure, ...], **changes: Any) -> Any:
    request: dict[str, Any] = {
        "degree_bandlimit": 2,
        "regularization": 1e-8,
        "phi1_step_deg": 60.0,
        "big_phi_step_deg": 60.0,
        "phi2_step_deg": 60.0,
    }
    request.update(changes)
    return HarmonicODF.invert_pole_figures(figures, **request)


def _other_specimen_frame(frame: ReferenceFrame) -> ReferenceFrame:
    return ReferenceFrame(
        name="other specimen", domain=frame.domain, axes=frame.axes, handedness=frame.handedness
    )


def test_the_harmonic_inversion_needs_a_figure() -> None:
    with pytest.raises(ValueError, match="requires at least one PoleFigure"):
        _invert(())


def test_the_harmonic_inversion_refuses_a_negative_regularization() -> None:
    with pytest.raises(ValueError, match="regularization must be non-negative"):
        _invert((_figure(),), regularization=-1.0)


def test_the_harmonic_inversion_refuses_figures_in_two_specimen_frames() -> None:
    figure = _figure()
    elsewhere = dataclasses.replace(
        figure,
        specimen_frame=_other_specimen_frame(figure.specimen_frame),
        sample_symmetry=None,
    )
    with pytest.raises(ValueError, match="share the same specimen frame"):
        _invert((figure, elsewhere))


def test_the_harmonic_inversion_refuses_figures_of_two_phases() -> None:
    figure = _figure()
    phase = figure.pole.phase
    other_phase = dataclasses.replace(phase, name="another phase")
    pole = CrystalPlane(miller=MillerIndex([1, 0, 0], phase=other_phase), phase=other_phase)
    with pytest.raises(ValueError, match="reference the same phase"):
        _invert((figure, dataclasses.replace(figure, pole=pole)))


def test_the_harmonic_inversion_refuses_a_sample_symmetry_of_another_frame() -> None:
    figure = _figure()
    symmetry = figure.sample_symmetry
    assert symmetry is not None
    elsewhere = dataclasses.replace(
        symmetry, reference_frame=_other_specimen_frame(figure.specimen_frame)
    )
    with pytest.raises(ValueError, match=r"specimen_symmetry\.reference_frame must match"):
        _invert((figure,), specimen_symmetry=elsewhere)


def test_figures_with_different_sample_symmetries_impose_none() -> None:
    figure = _figure()
    assert figure.sample_symmetry is not None
    report = _invert((figure, dataclasses.replace(figure, sample_symmetry=None)))
    assert report.odf.specimen_symmetry is None
