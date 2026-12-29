"""Plotting refusals and drawing options that no other test reaches.

The vector stereogram takes one vector or an ``(n, 3)`` stack, with one label per vector; the
algorithm diagram needs at least one lane, a stage in every lane, and side notes that point at a
stage it has. The 3-D crystal plot can draw into given axes, look along a given direction and
show its axes; a 3-D figure specification can be drawn without a title, grid, colour bar, arrow
labels or any point.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from pytex.app.phases import builtin_phase
from pytex.plotting import plot_crystal_structure_3d
from pytex.plotting._render import (
    ArrowLayer3D,
    FigureSpec3D,
    ScatterLayer3D,
    render_figure_spec_3d,
)
from pytex.plotting.algorithm_diagrams import AlgorithmStage, SideNote, algorithm_flow_svg
from pytex.plotting.spherical import build_vector_stereogram_figure_spec

# -- stereogram and algorithm diagram ------------------------------------------------------


def test_one_vector_is_read_as_a_stack_of_one() -> None:
    single = build_vector_stereogram_figure_spec(np.array([0.0, 0.0, 1.0]), labels=["c"])
    stacked = build_vector_stereogram_figure_spec(np.array([[0.0, 0.0, 1.0]]), labels=["c"])
    assert repr(single) == repr(stacked)


def test_the_stereogram_refuses_vectors_of_the_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"vectors must have shape \(n, 3\) or \(3,\)"):
        build_vector_stereogram_figure_spec(np.ones((2, 2)))


def test_the_stereogram_refuses_a_label_count_that_differs_from_the_vectors() -> None:
    with pytest.raises(ValueError, match="labels must match the number of vectors"):
        build_vector_stereogram_figure_spec(np.eye(3), labels=["a", "b"])


def _diagram(
    lanes: list[tuple[str, list[AlgorithmStage]]], notes: tuple[SideNote, ...] = ()
) -> str:
    return algorithm_flow_svg(lanes, title="t", subtitle="s", description="d", notes=notes)


def test_the_algorithm_diagram_needs_a_lane() -> None:
    with pytest.raises(ValueError, match="requires at least one lane"):
        _diagram([])


def test_the_algorithm_diagram_needs_a_stage_in_every_lane() -> None:
    with pytest.raises(ValueError, match="Every lane must contain at least one stage"):
        _diagram([("input", [AlgorithmStage("read")]), ("empty", [])])


def test_a_side_note_must_point_at_a_stage_that_exists() -> None:
    lanes = [("input", [AlgorithmStage("read")]), ("fit", [AlgorithmStage("solve")])]
    with pytest.raises(ValueError, match=r"SideNote\.stage_index 2 exceeds the 2 stages"):
        _diagram(lanes, (SideNote(2, "limit"),))


# -- 3-D drawing options -------------------------------------------------------------------


def test_the_crystal_plot_draws_into_given_axes_along_a_direction_with_its_axes_shown() -> None:
    phase = builtin_phase("ni_fcc").to_phase()
    figure = plt.figure()
    try:
        axes = figure.add_subplot(111, projection="3d")
        drawn = plot_crystal_structure_3d(
            phase,
            ax=axes,
            view_direction=np.array([0.0, 0.0, 1.0]),
            style_overrides={"crystal": {"show_axes": True, "hide_grid": False}},
        )
        assert drawn is figure
        assert axes.elev == pytest.approx(90.0)
        assert axes.get_xlabel() == phase.crystal_frame.axes[0]
        assert axes.get_zlabel() == phase.crystal_frame.axes[2]
    finally:
        plt.close(figure)


def test_a_bare_3d_specification_draws_without_title_grid_colour_bar_or_labels() -> None:
    spec = FigureSpec3D(
        scatter_layers=(
            ScatterLayer3D(points=np.eye(3), values=np.array([0.0, 0.5, 1.0])),
        ),
        arrow_layers=(ArrowLayer3D(vectors=np.eye(3)),),
        grid=False,
    )
    figure = render_figure_spec_3d(spec)
    try:
        assert len(figure.axes) == 1  # no colour bar without its label
        axes = figure.axes[0]
        assert axes.get_title() == ""
        assert len(axes.texts) == 0  # no arrow labels
    finally:
        plt.close(figure)


def test_an_empty_3d_specification_draws_an_empty_panel() -> None:
    figure = render_figure_spec_3d(FigureSpec3D())
    try:
        assert len(figure.axes) == 1
        assert figure.axes[0].get_legend() is None
    finally:
        plt.close(figure)
