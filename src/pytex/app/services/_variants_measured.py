"""A measured parent and child grain pair: the relationship they hold and their composite.

Registers ``variants.or_from_grains`` and ``variants.measured_composite``. Private part
of :mod:`pytex.app.services.variants`, which imports it.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np

from pytex.app.errors import InvalidInputError
from pytex.app.phases import phase_from_request
from pytex.app.registry import (
    REGISTRY,
    BooleanParameter,
    ChoiceParameter,
    IntegerParameter,
    NumberParameter,
)
from pytex.app.results import AppResult, Column, ResultTable
from pytex.app.services._variants_composite import _PLACEMENTS, _child_translation, _world_extent
from pytex.app.services._variants_poles import (
    _CANONICAL_CHILD,
    _CANONICAL_PARENT,
    _CITATION_BUNGE,
    _CITATION_MORITO,
)
from pytex.app.services.calculator import (
    phase_parameter,
    relationship_name,
)
from pytex.app.services.crystal import (
    _EULER_CONVENTIONS,
    _euler_convention,
    scene_payload,
)
from pytex.app.services.orientation_figures import catalog_distance_figure
from pytex.core._angles import (
    rotation_angle_from_matrix_rad,
)

#: The four angles this panel puts on one screen, and what each one measures.
#:
#: They are four different quantities, and calling them all "deviation" would be
#: stating something false about three of them. The table's help text and the
#: summary both use these words.
_ANGLE_MEANINGS: dict[str, str] = {
    "residual": (
        "Scatter of the measurement: how far each measured pair sits from the single rotation "
        "fitted to all of them. Zero for one pair, by construction."
    ),
    "catalog": (
        "Distance from the fitted rotation to a named relationship, symmetry-reduced. This is "
        "what identifies the relationship."
    ),
    "rationalization": (
        "Price of writing the fitted rotation with integer indices: the symmetry-reduced angle "
        "between the integer statement and the fit. Compare it against the scatter."
    ),
    "clause": (
        "Per-clause rationalization residual: how far the exact image of the parent object sits "
        "from the integer child indices reported."
    ),
}


def _euler_angles(request: dict[str, Any], prefix: str) -> tuple[float, float, float]:
    values = [float(request[f"{prefix}_angle{index}"]) for index in (1, 2, 3)]
    if not all(math.isfinite(value) for value in values):
        raise InvalidInputError(
            "Euler angles must be finite numbers in degrees.",
            field=f"{prefix}_angle1",
        )
    return (values[0], values[1], values[2])


def _orientation_from_euler(
    angles: tuple[float, float, float],
    *,
    phase: Any,
    convention: str,
    frame: Any,
) -> Any:
    from pytex.core.orientation import Orientation

    return Orientation.from_euler(
        angles[0],
        angles[1],
        angles[2],
        specimen_frame=frame,
        symmetry=phase.symmetry,
        phase=phase,
        convention=convention,
        degrees=True,
    )


#: The parameters of every measured-pair operation.
#:
#: Two operations read the same two grains -- one answers in numbers, the
#: other draws them -- and a user switching between them must not meet two
#: different forms for the same input. One definition also means the six
#: angle defaults, which are an exact Burgers pair -- a beta grain at
#: (30, 40, 10) and the alpha grain its first variant produces -- cannot
#: drift apart between the views that demonstrate them.
_MEASURED_PAIR_PARAMETERS: tuple[Any, ...] = (
    phase_parameter(
        label="Parent phase",
        help_text="The phase of the first grain — the one that transformed.",
        builtin=_CANONICAL_PARENT,
    ),
    phase_parameter(
        name="child_phase",
        label="Child phase",
        help_text="The phase of the second grain — the product.",
        builtin=_CANONICAL_CHILD,
    ),
    ChoiceParameter(
        name="euler_convention",
        label="Euler convention",
        help_text=(
            "Which axis sequence the six angles below name. Both grains are read in the "
            "same convention, because they came from one indexing run."
        ),
        options=_EULER_CONVENTIONS,
        default="bunge",
    ),
    *(
        NumberParameter(
            name=f"parent_angle{index}",
            label=f"{ordinal} Euler angle",
            help_text=f"{ordinal} Euler angle of the parent grain, in degrees.",
            units="deg",
            default=default,
            minimum=-360.0,
            maximum=720.0,
            group="Parent grain",
            # One line for the triple. No symbol: which symbol these are is
            # decided by `euler_convention` above, and a control labelled with
            # the wrong one is worse than a control labelled with a word.
            row="Parent grain",
            field_width="short",
        )
        for index, ordinal, default in (
            (1, "First", 30.0),
            (2, "Second", 40.0),
            (3, "Third", 10.0),
        )
    ),
    *(
        NumberParameter(
            name=f"child_angle{index}",
            label=f"{ordinal} Euler angle",
            help_text=f"{ordinal} Euler angle of the child grain, in degrees.",
            units="deg",
            default=default,
            minimum=-360.0,
            maximum=720.0,
            group="Child grain",
            # One line for the triple. No symbol: which symbol these are is
            # decided by `euler_convention` above, and a control labelled with
            # the wrong one is worse than a control labelled with a word.
            row="Child grain",
            field_width="short",
        )
        for index, ordinal, default in (
            (1, "First", 167.5709),
            (2, "Second", 58.2280),
            (3, "Third", 0.9653),
        )
    ),
    NumberParameter(
        name="catalog_tolerance_deg",
        label="Naming tolerance",
        help_text=(
            "How close the fit must sit to a catalogued relationship before it is named. "
            "Three degrees is the working figure: above the orientation noise of a "
            "well-calibrated map, below the 5.26 degrees separating Kurdjumov-Sachs from "
            "Nishiyama-Wassermann."
        ),
        units="deg",
        default=3.0,
        minimum=0.1,
        maximum=15.0,
        advanced=True,
    ),
    IntegerParameter(
        name="max_index",
        label="Largest index in the statement",
        help_text=(
            "Bound on the integers the statement may use. Two gives the tidiest statement "
            "and the largest cost; raising it buys a closer one with untidier indices."
        ),
        default=3,
        minimum=1,
        maximum=6,
        advanced=True,
    ),
)


@REGISTRY.operation(
    "variants.or_from_grains",
    title="Relationship between two measured grains",
    summary="Two orientations in, a named relationship and its integer statement out.",
    help_text=(
        "The everyday EBSD question, answered end to end: two grains were indexed, one of each "
        "phase, and what is wanted is the orientation relationship between them — named if it is "
        "a known one, and written the way a paper writes it.\n\n"
        "Enter the two orientations as Euler angles in the convention your software exports "
        "(Bunge unless you know otherwise) and pick the two phases. What comes back is the "
        "rotation fitted to the pair, its distance from every relationship in the catalogue, a "
        "conclusive-or-not verdict, and the relationship restated in integers.\n\n"
        "**Four different angles appear here, and they are not interchangeable.** The *scatter* "
        "is how far the measured pairs sit from one fitted rotation — zero for a single pair, by "
        "construction, which is why one pair can never be contradicted by its own residual. The "
        "*catalogue distance* is how far the fit sits from a named relationship, and it is what "
        "identifies it. The *rationalization cost* is what writing the fit in integers costs. "
        "The *clause deviation* is how far one index pair sits from the exact image. Each is "
        "labelled where it appears.\n\n"
        "**The integer statement is an idealization, and its price is reported beside it.** "
        "Greninger-Troiano held to low indices comes out as the Kurdjumov-Sachs statement at a "
        "cost of 2.40 degrees, which is the separation between them; returned without that "
        "number it would read as a measurement of Kurdjumov-Sachs. Raise the index bound to buy "
        "a closer statement with untidier indices, and watch the cost fall."
    ),
    parameters=_MEASURED_PAIR_PARAMETERS,
    returns=(
        "The catalogue ranking as the table; the fit, the verdict and the integer statement "
        "with its cost under `data`."
    ),
    panel="variants",
    citations=(_CITATION_MORITO, _CITATION_BUNGE),
    tags=(
        "orientation relationship",
        "OR",
        "EBSD",
        "measured",
        "grain",
        "Euler",
        "rationalization",
        "variant",
    ),
)
def _or_from_grains(request: dict[str, Any]) -> dict[str, Any]:
    from pytex.core.frame_catalog import specimen_frame
    from pytex.core.orientation import OrientationSet
    from pytex.core.transformation import characterize_orientation_relationship

    parent_spec, parent_phase = phase_from_request(request["phase"])
    child_spec, child_phase = phase_from_request(request["child_phase"])
    convention = _euler_convention(request["euler_convention"])
    frame = specimen_frame()
    parent_angles = _euler_angles(request, "parent")
    child_angles = _euler_angles(request, "child")
    parent_orientation = _orientation_from_euler(
        parent_angles, phase=parent_phase, convention=convention, frame=frame
    )
    child_orientation = _orientation_from_euler(
        child_angles, phase=child_phase, convention=convention, frame=frame
    )
    tolerance = float(request["catalog_tolerance_deg"])
    try:
        report = characterize_orientation_relationship(
            OrientationSet.from_orientations([parent_orientation]),
            OrientationSet.from_orientations([child_orientation]),
            catalog_tolerance_deg=tolerance,
        )
    except ValueError as error:
        raise InvalidInputError(
            f"These two grains cannot be characterized: {error}",
            field="phase",
            hint=(
                "The relationship is defined between two distinct phases; choose a parent and a "
                "child that are not the same phase."
            ),
        ) from error

    order = np.argsort(np.asarray(report.catalog_deviations_deg, dtype=float))
    rows = [
        {
            "relationship": relationship_name(report.catalog_names[int(index)]),
            "deviation_deg": float(report.catalog_deviations_deg[int(index)]),
            "within_tolerance": (
                "yes" if report.catalog_deviations_deg[int(index)] <= tolerance else "no"
            ),
        }
        for index in order
    ]

    max_index = int(request["max_index"])
    statement: dict[str, Any] | None = None
    statement_note: str | None = None
    try:
        rationalized = report.as_rational_relationship(max_index=max_index, tolerance_deg=tolerance)
    except ValueError as error:
        # Not an input error: a rotation with no low-index statement is a real
        # answer, and the panel says so rather than failing the whole run.
        statement_note = str(error)
    else:
        statement = {
            "text": rationalized.statement,
            "plane": {
                "parent": rationalized.plane_statement.parent_label,
                "child": rationalized.plane_statement.child_label,
                "deviation_deg": float(rationalized.plane_statement.deviation_deg),
            },
            "direction": {
                "parent": rationalized.direction_statement.parent_label,
                "child": rationalized.direction_statement.child_label,
                "deviation_deg": float(rationalized.direction_statement.deviation_deg),
            },
            "rationalization_cost_deg": float(rationalized.residual_rotation_deg),
            "zone_law_deviation_deg": float(rationalized.zone_law_deviation_deg),
            "max_index": rationalized.max_index,
            "describe": rationalized.describe(),
        }

    misorientation = report.relationship.misorientation()
    verdict = (
        f"{relationship_name(report.best_catalog_name)} within "
        f"{report.best_catalog_deviation_deg:.2f} deg"
        if report.is_conclusive and report.best_catalog_name is not None
        else "no conclusive match"
    )
    statement_text = (
        f" The integer statement is {statement['text']}, which costs "
        f"{statement['rationalization_cost_deg']:.2f} deg to write."
        if statement is not None
        else " No integer statement was found within the index bound; the rotation stands alone."
    )
    result = AppResult(
        title=f"{parent_spec.name} to {child_spec.name}: relationship between two grains",
        summary=(
            f"One measured pair. The relationship is a {misorientation.angle_deg:.2f} deg "
            "disorientation; the nearest catalogued relationship is "
            f"{relationship_name(report.catalog_names[int(order[0])])} at "
            f"{float(report.catalog_deviations_deg[int(order[0])]):.2f} deg, and the verdict is "
            f"{verdict}." + statement_text + " A single pair has no scatter to contradict it, so "
            "the residual column is identically zero and says nothing about the measurement."
        ),
        table=ResultTable(
            columns=(
                Column("relationship", "Relationship"),
                Column(
                    "deviation_deg",
                    "Catalogue distance",
                    units="°",
                    numeric=True,
                    digits=3,
                    help_text=_ANGLE_MEANINGS["catalog"],
                ),
                Column(
                    "within_tolerance",
                    "Within tolerance",
                    help_text="Whether this relationship is close enough to be named.",
                ),
            ),
            rows=tuple(rows),
            caption=(
                "Every catalogued relationship, ordered by how far the fitted rotation sits from "
                "it. A conclusive naming needs the winner to lead the runner-up by more than the "
                "scatter and its own misfit."
            ),
        ),
        data={
            "fit": {
                "angle_deg": float(misorientation.angle_deg),
                "axis": [float(value) for value in misorientation.rotation.axis],
                "matrix": [
                    [float(value) for value in row]
                    for row in report.relationship.parent_to_child_rotation.as_matrix()
                ],
                "mean_residual_deg": float(report.mean_residual_deg),
                "pair_count": int(report.pair_count),
                "converged": bool(report.converged),
            },
            "naming": {
                "best": report.best_catalog_name,
                "best_label": (
                    None
                    if report.best_catalog_name is None
                    else relationship_name(report.best_catalog_name)
                ),
                "best_deviation_deg": float(report.best_catalog_deviation_deg),
                "margin_deg": float(report.margin_deg),
                "is_conclusive": bool(report.is_conclusive),
                "tolerance_deg": tolerance,
            },
            "statement": statement,
            "statement_note": statement_note,
            "angle_meanings": dict(_ANGLE_MEANINGS),
            "euler_convention": convention,
        },
        inputs={
            "phase": parent_spec.to_json(),
            "child_phase": child_spec.to_json(),
            "euler_convention": convention,
            "parent_angle1": parent_angles[0],
            "parent_angle2": parent_angles[1],
            "parent_angle3": parent_angles[2],
            "child_angle1": child_angles[0],
            "child_angle2": child_angles[1],
            "child_angle3": child_angles[2],
            "catalog_tolerance_deg": tolerance,
            "max_index": max_index,
        },
        citations=(_CITATION_MORITO, _CITATION_BUNGE),
    )
    result = replace(
        result, figures=(catalog_distance_figure(rows, tolerance_deg=tolerance),)
    )
    return result.to_json()


#: The specimen axes, as the world triad of a measured composite.
#:
#: The catalogue views draw the world frame as the *parent crystal* frame and
#: label its triad a, b, c. Here the world frame is the specimen frame the EBSD
#: data arrived in, and a triad still labelled a, b, c would invite the picture
#: to be read in the wrong frame entirely.
_SPECIMEN_AXES: tuple[dict[str, Any], ...] = (
    {"label": "RD", "vector": [1.0, 0.0, 0.0]},
    {"label": "TD", "vector": [0.0, 1.0, 0.0]},
    {"label": "ND", "vector": [0.0, 0.0, 1.0]},
)


def _catalog_label(name: str | None) -> str:
    """The display name of the winning relationship, or an honest absence.

    A characterization run against an empty catalogue names nothing, and
    "None" printed into a sentence would read as a relationship called None.
    """

    return "no catalogued relationship" if name is None else relationship_name(name)


def _measured_overlays(
    report: Any,
    *,
    parent_matrix: np.ndarray,
    child_matrix: np.ndarray,
    parent_phase: Any,
    child_phase: Any,
    parent_translation: Any = (0.0, 0.0, 0.0),
    child_translation: Any = (0.0, 0.0, 0.0),
    repeats: int = 1,
    hexagonal_prism: bool = True,
    length: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Both sides of every measured parallelism, drawn separately, each in its cell.

    A catalogue relationship holds its objects parallel exactly, so one patch
    says everything. A *measured* pair does not: the parent-side object and the
    child-side object are a clause deviation apart, and drawing one of them
    would show a parallelism the measurement does not have. Both are drawn, in
    the specimen frame, so the gap between them **is** the deviation — a guide
    that is honest about being approximate.

    Each side is clipped to its own crystal's cell and placed where that
    crystal is, by the same rule the catalogue views follow: a plane overlay
    belongs to a lattice, so it is drawn inside the lattice it belongs to. Two
    origin-centred squares — which is what these were — sit where neither
    crystal is and hang outside both.
    """

    from pytex.core.lattice import CrystalDirection, CrystalPlane, MillerIndex
    from pytex.plotting.crystal3d import has_hexagonal_axes, prism_region_for
    from pytex.plotting.primitives import (
        crystal_plane_patch,
        segment_in_cell,
        segment_in_polygon,
    )

    def _region(phase: Any) -> Any:
        if not hexagonal_prism or not has_hexagonal_axes(phase):
            return None
        return prism_region_for(phase, (repeats,) * 3)

    arrows: list[dict[str, Any]] = []
    patches: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    #: The drawn polygon of each side, so its direction can be a chord of it.
    polygons: dict[str, np.ndarray] = {}

    def _place(points: np.ndarray, matrix: np.ndarray, translation: Any) -> np.ndarray:
        placed: np.ndarray = points @ np.asarray(matrix, dtype=float).T + np.asarray(
            translation, dtype=float
        )
        return placed

    def _emit_patch(
        plane: Any,
        phase: Any,
        matrix: np.ndarray,
        translation: Any,
        color: str,
        label: str,
        side: str,
    ) -> None:
        patch = crystal_plane_patch(
            plane,
            cell_repeats=(repeats,) * 3,
            cell_region_override=_region(phase),
            extent=0.6 * length,
            color=color,
        )
        vertices = _place(np.asarray(patch.vertices, dtype=float), matrix, translation)
        normal = np.asarray(matrix, dtype=float) @ np.asarray(patch.normal, dtype=float)
        polygons[side] = vertices
        patches.append(
            {
                "vertices": [[float(v) for v in vertex] for vertex in vertices],
                "normal": [float(v) for v in normal],
                "color": color,
                "alpha": 0.16,
                "label": label,
            }
        )

    for statement in report.plane_statements[:1]:
        parent_plane = CrystalPlane(
            MillerIndex(np.asarray(statement.parent_indices, dtype=np.int64), phase=parent_phase),
            phase=parent_phase,
        )
        child_plane = CrystalPlane(
            MillerIndex(np.asarray(statement.child_indices, dtype=np.int64), phase=child_phase),
            phase=child_phase,
        )
        _emit_patch(
            parent_plane,
            parent_phase,
            parent_matrix,
            parent_translation,
            _PARENT_OVERLAY,
            statement.parent_label,
            "parent",
        )
        _emit_patch(
            child_plane,
            child_phase,
            child_matrix,
            child_translation,
            _CHILD_OVERLAY,
            statement.child_label,
            "child",
        )
        rows.append(
            {
                "kind": "plane",
                "parent": statement.parent_label,
                "child": statement.child_label,
                "deviation_deg": float(statement.deviation_deg),
            }
        )

    for statement in report.direction_statements[:1]:
        parent_direction = CrystalDirection(
            np.asarray(statement.parent_indices, dtype=np.float64), phase=parent_phase
        )
        child_direction = CrystalDirection(
            np.asarray(statement.child_indices, dtype=np.float64), phase=child_phase
        )
        for direction, phase, matrix, translation, color, label, side in (
            (
                parent_direction,
                parent_phase,
                parent_matrix,
                parent_translation,
                _PARENT_OVERLAY,
                statement.parent_label,
                "parent",
            ),
            (
                child_direction,
                child_phase,
                child_matrix,
                child_translation,
                _CHILD_OVERLAY,
                statement.child_label,
                "child",
            ),
        ):
            world = np.asarray(matrix, dtype=float) @ np.asarray(direction.unit_vector, dtype=float)
            world = world / np.linalg.norm(world)
            chord = segment_in_polygon(polygons[side], world) if side in polygons else None
            if chord is None:
                # No plane to lie in — the deviation put it out of the drawn
                # one, or no plane statement was found. Clip it to the cell
                # instead, so it still stays inside the crystal.
                local_tail, local_head = segment_in_cell(
                    phase,
                    np.asarray(direction.unit_vector, dtype=float),
                    repeats=(repeats,) * 3,
                    region=_region(phase),
                )
                chord = (
                    _place(np.asarray([local_tail]), matrix, translation)[0],
                    _place(np.asarray([local_head]), matrix, translation)[0],
                )
            arrows.append(
                {
                    "tail": [float(v) for v in chord[0]],
                    "head": [float(v) for v in chord[1]],
                    "color": color,
                    "role": "direction",
                    "label": label,
                }
            )
        rows.append(
            {
                "kind": "direction",
                "parent": statement.parent_label,
                "child": statement.child_label,
                "deviation_deg": float(statement.deviation_deg),
            }
        )
    return {"arrows": arrows, "patches": patches}, rows


#: Overlay colours: the parent side and the child side of a measured pair.
#:
#: They must differ, because the whole content of the figure is the *gap*
#: between them. One colour would show a parallelism the measurement does not
#: have.
_PARENT_OVERLAY = "#5b7fa6"


_CHILD_OVERLAY = "#d97706"


@REGISTRY.operation(
    "variants.measured_composite",
    title="Both measured grains, in the specimen frame",
    summary=(
        "Two indexed grains drawn where the measurement puts them, with what they hold parallel."
    ),
    help_text=(
        "The picture of the answer the measured-pair view gives in numbers. Both crystals are "
        "placed by their **measured** orientations, so the world frame here is the specimen "
        "frame the EBSD data arrived in — RD right, TD up, ND out of the screen — and not the "
        "parent crystal frame the catalogue views use. One camera turns both, and for a stronger "
        "reason than in those views: the relative placement is fixed by the measurement, so there "
        "is nothing to lock.\n\n"
        "**The overlays are drawn twice on purpose.** A catalogue relationship holds its plane "
        "and direction parallel exactly, so one patch says everything. A measured pair does not: "
        "the parent-side object and the child-side object sit a clause deviation apart. Both are "
        "drawn, in their own colours, so the visible gap between them *is* the deviation. Drawing "
        "one would show a parallelism the measurement does not have.\n\n"
        "**The idealization is a toggle, not a substitute.** `show_idealized` adds the child as "
        "the integer statement would place it, so the cost of writing the relationship in tidy "
        "indices is visible as a rotation of the crystal rather than only as a number in a table."
    ),
    parameters=(
        *_MEASURED_PAIR_PARAMETERS,
        IntegerParameter(
            name="repeats",
            label="Cells along each axis",
            help_text="How many unit cells of each crystal to build, in every direction.",
            default=1,
            minimum=1,
            maximum=3,
            group="Extent",
        ),
        ChoiceParameter(
            name="placement",
            label="Placement",
            help_text="Whether the two crystals share an origin or stand apart.",
            options=_PLACEMENTS,
            default="interpenetrating",
            group="Extent",
        ),
        BooleanParameter(
            name="show_idealized",
            label="Also place the idealized child",
            help_text=(
                "Adds the child where the integer statement would put it. The angle between it "
                "and the measured child is the cost of the idealization, seen rather than read."
            ),
            default=True,
            group="Overlays",
        ),
        BooleanParameter(
            name="show_bonds",
            label="Draw bonds",
            help_text=(
                "Bonds are inferred from covalent radii plus a tolerance, so they aid reading "
                "rather than assert chemistry."
            ),
            default=True,
            advanced=True,
            group="Overlays",
        ),
        BooleanParameter(
            name="show_unit_cells",
            label="Outline every cell",
            help_text="Draw the edges of each repeated cell, not only the outer box.",
            default=True,
            advanced=True,
            group="Overlays",
        ),
    ),
    returns=(
        "Both placed scenes under `data.parent.scene` and `data.child.scene` in the specimen "
        "frame, the measured overlays under `data.primitives`, and the idealized child's "
        "placement under `data.idealized`; the parallelisms and their deviations as the table."
    ),
    panel="variants",
    citations=(_CITATION_MORITO, _CITATION_BUNGE),
    tags=(
        "orientation relationship",
        "OR",
        "EBSD",
        "measured",
        "composite",
        "3D",
        "specimen frame",
        "variant",
    ),
)
def _measured_composite(request: dict[str, Any]) -> dict[str, Any]:
    from pytex.core.frame_catalog import specimen_frame
    from pytex.core.orientation import OrientationSet
    from pytex.core.transformation import characterize_orientation_relationship
    from pytex.plotting.crystal3d import build_crystal_scene

    parent_spec, parent_phase = phase_from_request(request["phase"])
    child_spec, child_phase = phase_from_request(request["child_phase"])
    for spec in (parent_spec, child_spec):
        if not spec.has_structure:
            raise InvalidInputError(
                f"{spec.name} carries no atomic basis, so there is nothing to draw.",
                field="phase" if spec is parent_spec else "child_phase",
                hint="Choose a built-in phase, or add atomic sites to the phase description.",
            )
    convention = _euler_convention(request["euler_convention"])
    frame = specimen_frame()
    parent_angles = _euler_angles(request, "parent")
    child_angles = _euler_angles(request, "child")
    parent_orientation = _orientation_from_euler(
        parent_angles, phase=parent_phase, convention=convention, frame=frame
    )
    child_orientation = _orientation_from_euler(
        child_angles, phase=child_phase, convention=convention, frame=frame
    )
    tolerance = float(request["catalog_tolerance_deg"])
    try:
        report = characterize_orientation_relationship(
            OrientationSet.from_orientations([parent_orientation]),
            OrientationSet.from_orientations([child_orientation]),
            catalog_tolerance_deg=tolerance,
        )
    except ValueError as error:
        raise InvalidInputError(
            f"These two grains cannot be characterized: {error}",
            field="phase",
            hint="Choose a parent and a child that are not the same phase.",
        ) from error

    repeats = int(request["repeats"])
    build_kwargs: dict[str, Any] = {
        "show_bonds": bool(request["show_bonds"]),
        "show_unit_cells": bool(request["show_unit_cells"]),
        "hexagonal_prism": bool(request.get("hexagonal_prism", True)),
    }
    parent_scene = build_crystal_scene(parent_phase, repeats=(repeats,) * 3, **build_kwargs)
    child_scene = build_crystal_scene(child_phase, repeats=(repeats,) * 3, **build_kwargs)
    translation = _child_translation(str(request["placement"]), parent_scene, child_scene)

    # Crystal-to-specimen, straight from the measurement: this is the whole of
    # the placement, and there is no relationship in it.
    parent_matrix = np.asarray(parent_orientation.as_matrix(), dtype=float)
    child_matrix = np.asarray(child_orientation.as_matrix(), dtype=float)
    reference_length = (
        float(np.max(np.linalg.norm(parent_phase.lattice.direct_basis().matrix, axis=0)))
        * repeats
        * 1.05
    )
    primitives, rows = _measured_overlays(
        report,
        parent_matrix=parent_matrix,
        child_matrix=child_matrix,
        parent_phase=parent_phase,
        child_phase=child_phase,
        parent_translation=(0.0, 0.0, 0.0),
        child_translation=translation,
        repeats=repeats,
        hexagonal_prism=bool(request.get("hexagonal_prism", True)),
        length=reference_length,
    )

    idealized: dict[str, Any] | None = None
    max_index = int(request["max_index"])
    if bool(request["show_idealized"]):
        idealized = _idealized_placement(
            report,
            parent_matrix=parent_matrix,
            child_matrix=child_matrix,
            translation=translation,
            max_index=max_index,
            tolerance_deg=tolerance,
        )

    # Both structures go once, in their own crystal frames, with one placement
    # matrix each -- the shape the contact sheet established, and the reason the
    # idealized child costs a matrix rather than a second copy of the crystal.
    def _corners(scene: Any) -> np.ndarray:
        bounds = np.asarray(scene.bounds(), dtype=float)
        return np.array(
            [
                [bounds[i, 0], bounds[j, 1], bounds[k, 2]]
                for i in (0, 1)
                for j in (0, 1)
                for k in (0, 1)
            ],
            dtype=float,
        )

    parent_corners = _corners(parent_scene)
    child_corners = _corners(child_scene)
    offset = np.asarray(translation, dtype=float)
    cloud = [
        parent_corners @ parent_matrix.T,
        (child_corners @ child_matrix.T) + offset,
    ]
    if idealized is not None:
        cloud.append(
            (child_corners @ np.asarray(idealized["child_matrix"], dtype=float).T) + offset
        )
    extent = _world_extent(np.vstack(cloud))

    deviation_text = ", ".join(
        f"{row['parent']} to {row['child']} by {row['deviation_deg']:.2f} deg" for row in rows
    )
    result = AppResult(
        title=f"{parent_spec.name} and {child_spec.name}: the measured pair",
        summary=(
            f"Both grains placed by their measured orientations in the specimen frame (RD, TD, "
            f"ND). The nearest catalogued relationship is "
            f"{_catalog_label(report.best_catalog_name)} at "
            f"{report.best_catalog_deviation_deg:.2f} deg. The overlays are drawn on both sides, "
            "so the visible gap between a parent object and its child partner is the clause "
            f"deviation: {deviation_text or 'no clause was found'}."
            + (
                f" The idealized child is placed too, {idealized['cost_deg']:.2f} deg from the "
                "measured one — the cost of the integer statement, seen rather than read."
                if idealized is not None
                else ""
            )
        ),
        table=ResultTable(
            columns=(
                Column("kind", "Kind"),
                Column("parent", f"{parent_spec.name}"),
                Column("child", f"{child_spec.name}"),
                Column(
                    "deviation_deg",
                    "Clause deviation",
                    units="°",
                    numeric=True,
                    digits=4,
                    help_text=_ANGLE_MEANINGS["clause"],
                ),
            ),
            rows=tuple(rows),
            caption=(
                "What the two measured grains hold parallel, and how nearly. These are the "
                "measurement's own clauses, not a catalogue relationship's."
            ),
        ),
        data={
            "world": extent,
            "frame": "specimen",
            "world_axes": [dict(axis) for axis in _SPECIMEN_AXES],
            "frames": "own_crystal_frame",
            "parent": {
                "label": parent_spec.name,
                "scene": scene_payload(parent_scene, spec=parent_spec),
                "matrix": [[float(v) for v in row] for row in parent_matrix],
                "translation": [0.0, 0.0, 0.0],
            },
            "child": {
                "label": child_spec.name,
                "scene": scene_payload(child_scene, spec=child_spec),
                "matrix": [[float(v) for v in row] for row in child_matrix],
                "translation": [float(value) for value in translation],
            },
            "primitives": primitives,
            "parallelisms": rows,
            "idealized": idealized,
            "naming": {
                "best": report.best_catalog_name,
                "best_label": (
                    None
                    if report.best_catalog_name is None
                    else relationship_name(report.best_catalog_name)
                ),
                "best_deviation_deg": float(report.best_catalog_deviation_deg),
                "is_conclusive": bool(report.is_conclusive),
            },
            "angle_meanings": dict(_ANGLE_MEANINGS),
        },
        inputs={
            "phase": parent_spec.to_json(),
            "child_phase": child_spec.to_json(),
            "euler_convention": convention,
            "parent_angle1": parent_angles[0],
            "parent_angle2": parent_angles[1],
            "parent_angle3": parent_angles[2],
            "child_angle1": child_angles[0],
            "child_angle2": child_angles[1],
            "child_angle3": child_angles[2],
            "catalog_tolerance_deg": tolerance,
            "max_index": max_index,
            "repeats": repeats,
            "placement": request["placement"],
            "show_idealized": bool(request["show_idealized"]),
            "show_bonds": bool(request["show_bonds"]),
            "show_unit_cells": bool(request["show_unit_cells"]),
        },
        citations=(_CITATION_MORITO, _CITATION_BUNGE),
    )
    return result.to_json()


def _idealized_placement(
    report: Any,
    *,
    parent_matrix: np.ndarray,
    child_matrix: np.ndarray,
    translation: list[float],
    max_index: int,
    tolerance_deg: float,
) -> dict[str, Any] | None:
    """Where the integer statement would put the child, and what that costs.

    The idealized relationship generates a family of variants; the one drawn is
    whichever sits closest to the *measured* child, because the question the
    toggle answers is "how far would this crystal have to turn for the tidy
    statement to be true", and any other variant answers a different question.
    """

    try:
        rationalized = report.as_rational_relationship(
            max_index=max_index, tolerance_deg=tolerance_deg
        )
    except ValueError:
        return None
    # A child orientation is only defined up to the child point group: C and C S
    # place the same atoms. Searching variants alone would pick a placement 21
    # degrees from a child it actually coincides with, and report that as the
    # cost of the idealization. The symmetry operators are part of the search.
    child_symmetry = rationalized.relationship.child_phase.symmetry
    child_operators = (
        np.asarray(child_symmetry.operators, dtype=float)
        if child_symmetry is not None
        else np.eye(3, dtype=float)[None, :, :]
    )
    best_matrix: np.ndarray | None = None
    best_angle = float("inf")
    for variant in rationalized.relationship.generate_variants():
        base = (
            parent_matrix @ np.asarray(variant.parent_to_child_rotation.as_matrix(), dtype=float).T
        )
        for operator in child_operators:
            candidate = base @ operator
            relative = candidate.T @ child_matrix
            angle = float(np.degrees(rotation_angle_from_matrix_rad(relative)))
            if angle < best_angle:
                best_angle = angle
                best_matrix = candidate
    if best_matrix is None:  # pragma: no cover - a relationship always has variants
        return None
    return {
        "child_matrix": [[float(value) for value in row] for row in best_matrix],
        "translation": [float(value) for value in translation],
        "cost_deg": float(rationalized.residual_rotation_deg),
        "statement": rationalized.statement,
        "turn_deg": best_angle,
    }
