"""Angles between planes, between directions, and between a plane and a direction.

Registers ``calc.plane_angles``, ``calc.direction_angles`` and
``calc.plane_direction_angles``.
Private part of :mod:`pytex.app.services.calculator`, which imports it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pytex.app.errors import InvalidInputError
from pytex.app.phases import phase_from_request
from pytex.app.registry import (
    REGISTRY,
    BooleanParameter,
    IndicesListParameter,
)
from pytex.app.results import AppResult, Column, ResultTable
from pytex.app.services._calculator_labels import (
    _ANGLE_DIGITS,
    _CITATION_CULLITY,
    _CITATION_ITA,
    _angle_columns,
    _direction_set,
    _matrix_payload,
    _pair_rows,
    _plane_set,
    _require_rows,
    direction_label,
    phase_parameter,
    plane_label,
)
from pytex.core.miller import (
    angle_dir_plane_inclination_rad,
    angle_dir_plane_normal_rad,
)

# --------------------------------------------------------------------------
# Angles
# --------------------------------------------------------------------------


@REGISTRY.operation(
    "calc.plane_angles",
    title="Interplanar angles",
    summary="Angles between plane normals, with interplanar spacings.",
    help_text=(
        "Enter any number of planes; the result is the full angle matrix between them, plus "
        "one row per pair for export.\n\n"
        "The angle reported is the angle between plane **normals**, evaluated through the "
        "reciprocal metric tensor, with antipodal equivalence — a normal and its opposite "
        "describe the same plane — so every value lies in [0°, 90°]. For a cubic phase the "
        "(100)/(110) angle is exactly 45° whatever the lattice parameter, which makes it a "
        "quick check that the phase is set up as intended."
    ),
    parameters=(
        phase_parameter(),
        IndicesListParameter(
            name="planes",
            label="Planes (hkl)",
            help_text=(
                "One plane per row, for example '1 1 1'. Use plain minus signs for negative "
                "indices; the labels come back with overbars."
            ),
            default=((1, 0, 0), (1, 1, 0), (1, 1, 1)),
        ),
        IndicesListParameter(
            name="against",
            label="Against planes (optional)",
            help_text=(
                "Leave empty to get the angles among the planes above. Fill it in to get a "
                "rectangular matrix of the first set against this one."
            ),
            required=False,
        ),
    ),
    returns="Pairwise angle rows; the full matrix under `data.matrix`.",
    panel="calculator",
    citations=(_CITATION_ITA, _CITATION_CULLITY),
    tags=("angle", "interplanar", "plane", "normal", "hkl"),
)
def _plane_angles(request: dict[str, Any]) -> dict[str, Any]:
    spec, phase = phase_from_request(request["phase"])
    left_rows = _require_rows(request["planes"], field="planes", what="plane")
    right_rows = request.get("against") or left_rows
    left = _plane_set(phase, left_rows)
    right = _plane_set(phase, right_rows)
    angles_deg = np.degrees(np.asarray(left.angle_matrix_rad(right), dtype=float))
    left_d = np.asarray(left.d_spacings_angstrom(), dtype=float)
    right_d = np.asarray(right.d_spacings_angstrom(), dtype=float)
    symmetric = request.get("against") is None
    rows = _pair_rows(
        left_rows,
        right_rows,
        angles_deg,
        spec=spec,
        other_spec=None if symmetric else spec,
        family="plane",
        left_extra=left_d,
        right_extra=right_d,
    )
    if not rows:
        raise InvalidInputError(
            "Give at least two planes, or a second set to compare against.",
            field="planes",
            hint="One plane on its own has no angle to report.",
        )
    smallest = min(rows, key=lambda row: row["angle_deg"])
    result = AppResult(
        title=f"Interplanar angles in {spec.name}",
        summary=(
            f"{len(rows)} plane pairs in {spec.name} ({spec.crystal_system}, "
            f"{spec.point_group}). Angles are between plane normals through the reciprocal "
            "metric, with antipodal equivalence, so they lie in [0°, 90°]. The closest pair is "
            f"{smallest['left']} to {smallest['right']} at {smallest['angle_deg']:.4f}°."
        ),
        table=ResultTable(
            columns=_angle_columns(family="plane", with_spacing=True),
            rows=rows,
            caption=f"Interplanar angles in {spec.name}.",
        ),
        data={
            "matrix": _matrix_payload(
                left_rows,
                right_rows,
                angles_deg,
                spec=spec,
                other_spec=None,
                family="plane",
            ),
            "d_spacings_angstrom": {
                "left": left_d.tolist(),
                "right": right_d.tolist(),
            },
        },
        inputs={
            "phase": spec.to_json(),
            "planes": [list(row) for row in left_rows],
            "against": None if symmetric else [list(row) for row in right_rows],
        },
        citations=(_CITATION_ITA, _CITATION_CULLITY),
    )
    return result.to_json()


@REGISTRY.operation(
    "calc.direction_angles",
    title="Interdirection angles",
    summary="Angles between lattice directions, through the direct metric.",
    help_text=(
        "Enter any number of directions; the result is the full angle matrix between them.\n\n"
        "Angles are evaluated through the **direct** metric tensor, which is what makes this "
        "different from the interplanar case: in a non-cubic crystal the angle between [uvw] "
        "and [u'v'w'] is not the angle between the planes with the same indices. Antipodal "
        "equivalence is on by default, because [110] and its reverse are the same line; turn it "
        "off when the sense of the direction matters, as it does for a Burgers vector."
    ),
    parameters=(
        phase_parameter(),
        IndicesListParameter(
            name="directions",
            label="Directions [uvw]",
            help_text="One direction per row, for example '1 1 1'.",
            default=((1, 0, 0), (1, 1, 0), (1, 1, 1)),
        ),
        IndicesListParameter(
            name="against",
            label="Against directions (optional)",
            help_text="Leave empty for angles among the directions above.",
            required=False,
        ),
        BooleanParameter(
            name="antipodal",
            label="Treat reversed directions as equal",
            help_text=(
                "On: angles lie in [0°, 90°] and [uvw] equals [-u-v-w]. Off: angles lie in "
                "[0°, 180°] and the sense of the direction is kept."
            ),
            default=True,
            advanced=True,
        ),
    ),
    returns="Pairwise angle rows; the full matrix under `data.matrix`.",
    panel="calculator",
    citations=(_CITATION_ITA,),
    tags=("angle", "direction", "uvw", "zone"),
)
def _direction_angles(request: dict[str, Any]) -> dict[str, Any]:
    spec, phase = phase_from_request(request["phase"])
    left_rows = _require_rows(request["directions"], field="directions", what="direction")
    right_rows = request.get("against") or left_rows
    antipodal = bool(request["antipodal"])
    left = _direction_set(phase, left_rows)
    right = _direction_set(phase, right_rows)
    angles_deg = np.degrees(
        np.asarray(left.angle_matrix_rad(right, antipodal=antipodal), dtype=float)
    )
    symmetric = request.get("against") is None
    rows = _pair_rows(
        left_rows,
        right_rows,
        angles_deg,
        spec=spec,
        other_spec=None if symmetric else spec,
        family="direction",
    )
    if not rows:
        raise InvalidInputError(
            "Give at least two directions, or a second set to compare against.",
            field="directions",
            hint="One direction on its own has no angle to report.",
        )
    result = AppResult(
        title=f"Interdirection angles in {spec.name}",
        summary=(
            f"{len(rows)} direction pairs in {spec.name} ({spec.crystal_system}). Angles are "
            "evaluated through the direct metric tensor"
            + (
                ", with antipodal equivalence, so they lie in [0°, 90°]."
                if antipodal
                else ", keeping the sense of each direction, so they lie in [0°, 180°]."
            )
        ),
        table=ResultTable(
            columns=_angle_columns(family="direction", with_spacing=False),
            rows=rows,
            caption=f"Interdirection angles in {spec.name}.",
        ),
        data={
            "matrix": _matrix_payload(
                left_rows,
                right_rows,
                angles_deg,
                spec=spec,
                other_spec=None,
                family="direction",
            ),
            "antipodal": antipodal,
        },
        inputs={
            "phase": spec.to_json(),
            "directions": [list(row) for row in left_rows],
            "against": None if symmetric else [list(row) for row in right_rows],
            "antipodal": antipodal,
        },
        citations=(_CITATION_ITA,),
    )
    return result.to_json()


@REGISTRY.operation(
    "calc.plane_direction_angles",
    title="Plane and direction geometry",
    summary="Angle to the plane normal, inclination to the plane, and zone membership.",
    help_text=(
        "For every direction against every plane, three related numbers:\n\n"
        "- the angle to the plane **normal**;\n"
        "- the **inclination** to the plane itself, which is 90° minus the first;\n"
        "- the zone-law value h·u + k·v + l·w, which is zero exactly when the direction lies "
        "in the plane.\n\n"
        "The zone-law column is the one to read when checking whether a direction is a valid "
        "zone axis for a set of reflections: an integer zero is exact, not approximate, so it "
        "settles the question that a rounded angle cannot."
    ),
    parameters=(
        phase_parameter(),
        IndicesListParameter(
            name="planes",
            label="Planes (hkl)",
            help_text="One plane per row.",
            default=((1, 1, 1),),
        ),
        IndicesListParameter(
            name="directions",
            label="Directions [uvw]",
            help_text="One direction per row.",
            default=((1, 1, 0), (1, -1, 0)),
        ),
    ),
    returns="One row per plane-direction pair.",
    panel="calculator",
    citations=(_CITATION_ITA,),
    tags=("zone law", "inclination", "plane", "direction", "Weiss"),
)
def _plane_direction_angles(request: dict[str, Any]) -> dict[str, Any]:
    spec, phase = phase_from_request(request["phase"])
    plane_rows = _require_rows(request["planes"], field="planes", what="plane")
    direction_rows = _require_rows(request["directions"], field="directions", what="direction")
    rows: list[dict[str, Any]] = []
    in_zone = 0
    for plane_indices in plane_rows:
        planes = _plane_set(phase, [plane_indices] * len(direction_rows))
        directions = _direction_set(phase, direction_rows)
        normal_angles = np.degrees(
            np.asarray(angle_dir_plane_normal_rad(directions, planes), dtype=float)
        )
        inclinations = np.degrees(
            np.asarray(angle_dir_plane_inclination_rad(directions, planes), dtype=float)
        )
        for index, direction_indices in enumerate(direction_rows):
            zone_value = int(np.dot(np.asarray(plane_indices), np.asarray(direction_indices)))
            in_zone += int(zone_value == 0)
            rows.append(
                {
                    "plane": plane_label(plane_indices, spec=spec),
                    "direction": direction_label(direction_indices, spec=spec),
                    "normal_angle_deg": float(normal_angles[index]),
                    "inclination_deg": float(inclinations[index]),
                    "zone_law": zone_value,
                    "in_zone": zone_value == 0,
                }
            )
    result = AppResult(
        title=f"Plane and direction geometry in {spec.name}",
        summary=(
            f"{len(rows)} plane-direction pairs in {spec.name}. {in_zone} of them satisfy the "
            "zone law h·u + k·v + l·w = 0 exactly, meaning the direction lies in the plane and "
            "the plane belongs to that zone. The normal angle and the inclination are "
            "complementary by construction."
        ),
        table=ResultTable(
            columns=(
                Column("plane", "Plane"),
                Column("direction", "Direction"),
                Column(
                    "normal_angle_deg",
                    "Angle to normal",
                    units="°",
                    numeric=True,
                    digits=_ANGLE_DIGITS,
                ),
                Column(
                    "inclination_deg",
                    "Inclination to plane",
                    units="°",
                    numeric=True,
                    digits=_ANGLE_DIGITS,
                    help_text="90° minus the angle to the normal.",
                ),
                Column(
                    "zone_law",
                    "h·u + k·v + l·w",
                    numeric=True,
                    help_text="Exactly zero when the direction lies in the plane.",
                ),
                Column("in_zone", "In zone"),
            ),
            rows=tuple(rows),
        ),
        data={"in_zone_count": in_zone},
        inputs={
            "phase": spec.to_json(),
            "planes": [list(row) for row in plane_rows],
            "directions": [list(row) for row in direction_rows],
        },
        citations=(_CITATION_ITA,),
    )
    return result.to_json()
