"""Angles between a plane or direction of one phase and one of another.

Registers ``calc.interphase_angles``.
Private part of :mod:`pytex.app.services.calculator`, which imports it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pytex.app.phases import phase_from_request
from pytex.app.registry import (
    REGISTRY,
    ChoiceParameter,
    IndicesListParameter,
)
from pytex.app.results import AppResult, Column, ResultTable
from pytex.app.services._calculator_labels import (
    _ANGLE_DIGITS,
    _CITATION_ITA,
    KS_VARIANT_ANGLE_DEG,
    KS_VARIANT_AXIS,
    _direction_set,
    _plane_set,
    _require_rows,
    _rotation_from_request,
    _rotation_parameters,
    _second_phase_parameter,
    direction_label,
    phase_parameter,
    plane_label,
)

# --------------------------------------------------------------------------
# Between two phases
# --------------------------------------------------------------------------


@REGISTRY.operation(
    "calc.interphase_angles",
    title="Angles between two phases",
    summary="Plane or direction angles across a stated orientation relationship.",
    help_text=(
        "Angles *between* two crystals are only defined once their relative orientation is "
        "stated — the indices alone say nothing, because they are components in two different "
        "bases. State the relationship as Bunge Euler angles or as an axis and angle, and this "
        "operation carries the second crystal's vectors into the first crystal's Cartesian "
        "frame before measuring.\n\n"
        "The natural use is checking a proposed orientation relationship: a Kurdjumov-Sachs "
        "relationship, for instance, should put a {111} of the parent within a fraction of a "
        "degree of a {110} of the product. Rows near 0° are the parallelisms the relationship "
        "asserts."
    ),
    parameters=(
        phase_parameter(
            help_text="The reference crystal. Its Cartesian frame is the one used.",
            builtin="austenite_fcc",
        ),
        _second_phase_parameter(builtin="fe_bcc"),
        ChoiceParameter(
            name="family",
            label="Compare",
            help_text="Whether to compare plane normals or lattice directions.",
            options=(
                ("plane", "Planes", "Angles between plane normals across the two crystals."),
                ("direction", "Directions", "Angles between lattice directions."),
            ),
            default="plane",
        ),
        IndicesListParameter(
            name="first_indices",
            label="Indices in phase 1",
            help_text="One row per plane or direction of the first crystal.",
            default=((1, 1, 1), (2, 0, 0)),
        ),
        IndicesListParameter(
            name="second_indices",
            label="Indices in phase 2",
            help_text="One row per plane or direction of the second crystal.",
            default=((0, 1, 1), (0, 0, 2)),
        ),
        *_rotation_parameters(
            convention="axis_angle",
            components=KS_VARIANT_AXIS,
            angle_deg=KS_VARIANT_ANGLE_DEG,
        ),
    ),
    returns="One row per cross-phase pair, sorted by increasing angle.",
    panel="calculator",
    citations=(
        _CITATION_ITA,
        "Bunge, Texture Analysis in Materials Science (1982), chapter 2.",
    ),
    tags=("orientation relationship", "interphase", "parallelism", "misorientation", "OR"),
)
def _interphase_angles(request: dict[str, Any]) -> dict[str, Any]:
    spec, phase = phase_from_request(request["phase"])
    other_payload = request.get("other_phase")
    other_spec, other_phase = (
        phase_from_request(other_payload) if other_payload is not None else (spec, phase)
    )
    family = str(request["family"])
    first_rows = _require_rows(
        request["first_indices"], field="first_indices", what="plane or direction"
    )
    second_rows = _require_rows(
        request["second_indices"], field="second_indices", what="plane or direction"
    )
    rotation = _rotation_from_request(
        str(request["rotation_convention"]),
        (
            float(request["rotation_1"]),
            float(request["rotation_2"]),
            float(request["rotation_3"]),
        ),
        float(request["rotation_angle_deg"]),
    )
    if family == "plane":
        first_vectors = np.asarray(_plane_set(phase, first_rows).normals_cartesian(), dtype=float)
        second_vectors = np.asarray(
            _plane_set(other_phase, second_rows).normals_cartesian(), dtype=float
        )
    else:
        first_vectors = np.asarray(
            _direction_set(phase, first_rows).unit_vectors_cartesian(), dtype=float
        )
        second_vectors = np.asarray(
            _direction_set(other_phase, second_rows).unit_vectors_cartesian(), dtype=float
        )
    rotated = np.asarray(rotation.apply(second_vectors), dtype=float)
    cosines = np.clip(first_vectors @ rotated.T, -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(np.abs(cosines)))
    labeller = plane_label if family == "plane" else direction_label
    entries: list[dict[str, Any]] = [
        {
            "first": labeller(first, spec=spec),
            "second": labeller(second, spec=other_spec),
            "angle_deg": float(angles_deg[i, j]),
        }
        for i, first in enumerate(first_rows)
        for j, second in enumerate(second_rows)
    ]
    rows = sorted(entries, key=lambda entry: float(entry["angle_deg"]))
    closest = rows[0]
    closest_angle = float(closest["angle_deg"])
    result = AppResult(
        title=f"{spec.name} against {other_spec.name}",
        summary=(
            f"{len(rows)} cross-phase pairs, measured after carrying {other_spec.name} into the "
            f"Cartesian crystal frame of {spec.name} through a rotation of "
            f"{rotation.angle_deg:.4f}°. Angles use antipodal equivalence and lie in [0°, 90°]. "
            f"The closest pair is {closest['first']} to {closest['second']} at "
            f"{closest_angle:.4f}°"
            + (
                ", which is a parallelism to within the tolerance normally quoted for an "
                "orientation relationship."
                if closest_angle < 1.0
                else "."
            )
        ),
        table=ResultTable(
            columns=(
                Column("first", f"In {spec.name}"),
                Column("second", f"In {other_spec.name}"),
                Column("angle_deg", "Angle", units="°", numeric=True, digits=_ANGLE_DIGITS),
            ),
            rows=tuple(rows),
            caption=f"Cross-phase angles, {spec.name} to {other_spec.name}.",
        ),
        data={
            "rotation_matrix": np.asarray(rotation.as_matrix(), dtype=float).tolist(),
            "rotation_angle_deg": float(rotation.angle_deg),
            "rotation_axis": [float(value) for value in np.asarray(rotation.axis, dtype=float)],
            "matrix": {
                "row_labels": [labeller(row, spec=spec) for row in first_rows],
                "column_labels": [labeller(row, spec=other_spec) for row in second_rows],
                "values_deg": [[float(value) for value in row] for row in angles_deg],
            },
        },
        inputs={
            "phase": spec.to_json(),
            "other_phase": other_spec.to_json(),
            "family": family,
            "first_indices": [list(row) for row in first_rows],
            "second_indices": [list(row) for row in second_rows],
            "rotation_convention": request["rotation_convention"],
            "rotation_values": [
                float(request["rotation_1"]),
                float(request["rotation_2"]),
                float(request["rotation_3"]),
            ],
            "rotation_angle_deg": float(request["rotation_angle_deg"]),
        },
        citations=(_CITATION_ITA,),
    )
    return result.to_json()
