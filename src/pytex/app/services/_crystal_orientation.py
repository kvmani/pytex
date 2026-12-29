"""A crystal turned to an orientation, with its poles and sectors.

Registers ``crystal.orientation``.
Private part of :mod:`pytex.app.services.crystal`, which imports it.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from pytex.app.errors import InvalidInputError
from pytex.app.phases import phase_from_request
from pytex.app.registry import (
    REGISTRY,
    ChoiceParameter,
    IndicesListParameter,
    NumberParameter,
    TextParameter,
)
from pytex.app.results import AppResult, Column, ResultTable
from pytex.app.services._crystal_appearance import _plane_overlay
from pytex.app.services._crystal_camera import (
    _CITATION_BUNGE,
    _CITATION_RANDLE,
    _DEFAULT_POLE_FAMILIES,
    _EULER_CONVENTIONS,
    _POLE_FAMILIES,
    _READOUT_INDEX_BOUND,
    _VIEWER_SPECIMEN_AXES,
    _euler_convention,
    _sector_outline,
    _symmetry_orbit,
    camera_matrix_from_euler,
    euler_from_camera_matrix,
)
from pytex.app.services.calculator import (
    direction_label,
    family_label,
    phase_parameter,
)
from pytex.core.sphere import project_directions


@REGISTRY.operation(
    "crystal.orientation",
    title="Orientation of the view",
    summary="Euler angles, poles, and the crystal direction along each specimen axis.",
    help_text=(
        "The crystal viewer's camera is an orientation. Turning the structure by hand and "
        "setting it by Euler angles are the same act, and this operation is the conversion "
        "between them — in both directions, in one place, so the picture and the numbers "
        "cannot describe different orientations.\n\n"
        "**The frame.** The screen is the specimen frame: RD points right, TD points up, and "
        "ND points out of the screen towards you. That is a right-handed triad, and the "
        "returned camera matrix `C` satisfies `v_specimen = C v_crystal`, PyTex's "
        "crystal-to-specimen convention throughout.\n\n"
        "**A deviation, stated.** Pole figures are conventionally drawn with RD at the top. "
        "Here RD is to the right, because the pole figure beside the structure is the *same "
        "view* of the *same crystal* — turning the structure turns the pole figure with it — "
        "and rotating the projection by ninety degrees would break exactly the correspondence "
        "the figure exists to show. The texture panel draws its pole figures the same way.\n\n"
        "**What comes back.** The angle triple in both offered conventions, the misorientation "
        "from the identity as an axis and angle, where each requested pole family sits in the "
        "specimen frame, and — the table — which crystal direction lies along RD, TD and ND. "
        "That last is the inverse pole figure written out: the direction is folded into the "
        "fundamental sector and labelled with the nearest low-index direction, with the "
        "angular residual of that label stated rather than hidden."
    ),
    parameters=(
        phase_parameter(),
        ChoiceParameter(
            name="euler_convention",
            label="Euler convention",
            help_text="Which axis sequence the three angles name.",
            options=_EULER_CONVENTIONS,
            default="bunge",
        ),
        NumberParameter(
            name="angle1",
            label="First Euler angle",
            help_text="First Euler angle, in degrees.",
            units="deg",
            default=0.0,
            minimum=-360.0,
            maximum=720.0,
            row="Euler angles",
        ),
        NumberParameter(
            name="angle2",
            label="Second Euler angle",
            help_text="Second Euler angle, in degrees.",
            units="deg",
            default=0.0,
            minimum=-360.0,
            maximum=720.0,
            row="Euler angles",
        ),
        NumberParameter(
            name="angle3",
            label="Third Euler angle",
            help_text="Third Euler angle, in degrees.",
            units="deg",
            default=0.0,
            minimum=-360.0,
            maximum=720.0,
            row="Euler angles",
        ),
        TextParameter(
            name="camera_matrix",
            label="Camera matrix",
            help_text=(
                "Nine numbers, row-major, for the rotation the viewer currently holds. Sent by "
                "the viewer as you turn the structure; when it is given it wins, and the three "
                "angles are outputs rather than inputs. Leave empty to build the orientation "
                "from the angles."
            ),
            required=False,
            default="",
            advanced=True,
        ),
        IndicesListParameter(
            name="poles",
            label="Poles to locate (hkl)",
            help_text=(
                "One plane per row. Each is expanded over the point group and reported in the "
                "specimen frame. Leave empty to use the conventional families for the crystal "
                "system."
            ),
            required=False,
            group="Poles",
        ),
        ChoiceParameter(
            name="projection",
            label="Projection",
            help_text="How the sphere is flattened onto the page.",
            options=(
                (
                    "stereographic",
                    "Stereographic (Wulff)",
                    "Conformal: angles and circles are preserved. What the viewer draws.",
                ),
                (
                    "equal_area",
                    "Equal area (Schmidt)",
                    "Area is proportional to solid angle. The right choice for densities.",
                ),
            ),
            default="stereographic",
        ),
    ),
    returns=(
        "The crystal direction along each specimen axis as the table; the camera matrix, both "
        "angle triples, and the projected poles under `data`."
    ),
    panel="crystal",
    citations=(_CITATION_BUNGE, _CITATION_RANDLE),
    tags=(
        "crystal",
        "orientation",
        "Euler angles",
        "Bunge",
        "pole figure",
        "inverse pole figure",
        "stereographic",
    ),
)
def _crystal_orientation(request: dict[str, Any]) -> dict[str, Any]:
    from pytex.core.miller import nearest_low_index_direction

    spec, phase = phase_from_request(request["phase"])
    convention = _euler_convention(request["euler_convention"])
    method = str(request["projection"])
    matrix_text = str(request.get("camera_matrix") or "").strip()

    if matrix_text:
        values = _camera_matrix_values(matrix_text)
        angles = euler_from_camera_matrix(values, convention=convention)
        camera = [float(value) for value in np.asarray(values, dtype=float).reshape(-1)]
        # Round-trip through the conversion just applied, so the reported matrix
        # is the rotation the reported angles name rather than the drifted one
        # the drag accumulated. The two differ by parts in 1e-12; reporting both
        # would invite a reader to wonder which is authoritative.
        camera = camera_matrix_from_euler(*angles, convention=convention)
        source = "the camera"
    else:
        angles = (
            float(request["angle1"]),
            float(request["angle2"]),
            float(request["angle3"]),
        )
        camera = camera_matrix_from_euler(*angles, convention=convention)
        angles = euler_from_camera_matrix(camera, convention=convention)
        source = "the angles entered"

    rotation_matrix = np.asarray(camera, dtype=float).reshape(3, 3)
    operators = np.asarray(phase.symmetry.operators, dtype=float)
    sector = phase.symmetry.fundamental_sector(antipodal=True)

    pole_rows = tuple(request.get("poles") or ()) or _POLE_FAMILIES.get(
        spec.crystal_system.lower(), _DEFAULT_POLE_FAMILIES
    )
    pole_points: list[dict[str, Any]] = []
    for indices in pole_rows:
        normal = np.asarray(_plane_overlay(tuple(indices), phase).normal, dtype=float)
        orbit = _symmetry_orbit(operators, normal)
        specimen = orbit @ rotation_matrix.T
        upper = specimen[specimen[:, 2] >= -1e-12]
        projected = (
            np.asarray(project_directions(upper, method=method), dtype=float)
            if upper.shape[0]
            else np.zeros((0, 2))
        )
        pole_points.append(
            {
                "label": family_label(indices, spec=spec, family="plane"),
                "indices": [int(value) for value in indices],
                "points": [
                    {
                        "x": float(projected[index, 0]),
                        "y": float(projected[index, 1]),
                        "specimen": [float(value) for value in upper[index]],
                    }
                    for index in range(upper.shape[0])
                ],
            }
        )

    rows: list[dict[str, Any]] = []
    ipf_points: list[dict[str, Any]] = []
    for key, label, vector, _help_text in _VIEWER_SPECIMEN_AXES:
        axis = np.asarray(vector, dtype=float)
        # The specimen axis in crystal coordinates: C maps crystal to specimen,
        # so its transpose brings the specimen axis home to the crystal.
        crystal = rotation_matrix.T @ axis
        reduced = np.asarray(
            phase.symmetry.reduce_vectors_to_fundamental_sector(crystal[None, :], antipodal=True),
            dtype=float,
        ).reshape(3)
        axis_indices, residual_deg = nearest_low_index_direction(
            reduced, phase=phase, max_index=_READOUT_INDEX_BOUND
        )
        projected = np.asarray(
            project_directions(reduced[None, :], method=method), dtype=float
        ).reshape(2)
        polar_deg = float(np.degrees(np.arccos(np.clip(reduced[2], -1.0, 1.0))))
        # On the pole itself the azimuth is undefined, and arctan2 of two
        # rounding errors reports it with a straight face. Say zero instead.
        azimuth_deg = (
            0.0
            if min(polar_deg, 180.0 - polar_deg) < 1e-6
            else float(np.degrees(np.arctan2(reduced[1], reduced[0]))) % 360.0
        )
        rows.append(
            {
                "axis": label,
                "direction": direction_label(
                    tuple(int(value) for value in axis_indices), spec=spec
                ),
                "residual_deg": float(residual_deg),
                "u": float(reduced[0]),
                "v": float(reduced[1]),
                "w": float(reduced[2]),
                "polar_deg": polar_deg,
                "azimuth_deg": azimuth_deg,
            }
        )
        ipf_points.append(
            {
                "key": key,
                "label": label,
                "direction": rows[-1]["direction"],
                "residual_deg": float(residual_deg),
                "crystal": [float(value) for value in reduced],
                "x": float(projected[0]),
                "y": float(projected[1]),
            }
        )

    from pytex.core.orientation import Rotation

    rotation = Rotation.from_matrix(rotation_matrix)
    axis_vector = rotation.axis
    angle_deg = rotation.angle_deg
    other = "matthies" if convention == "bunge" else "bunge"
    other_angles = euler_from_camera_matrix(camera, convention=other)
    angle_names = (
        ("phi1", "Phi", "phi2") if convention == "bunge" else ("alpha", "beta", "gamma")
    )
    angle_text = ", ".join(
        f"{name} = {value:.2f} deg" for name, value in zip(angle_names, angles, strict=True)
    )

    columns: tuple[Column, ...] = (
        Column("axis", "Specimen axis"),
        Column(
            "direction",
            "Crystal direction",
            help_text="Nearest low-index direction to the specimen axis, in the standard triangle.",
        ),
        Column(
            "residual_deg",
            "Label residual",
            units="deg",
            numeric=True,
            digits=2,
            help_text=(
                "Angle between the true direction and the label; zero means the label is exact."
            ),
        ),
        Column("u", "u", numeric=True, digits=5),
        Column("v", "v", numeric=True, digits=5),
        Column("w", "w", numeric=True, digits=5),
        Column(
            "polar_deg",
            "From c",
            units="deg",
            numeric=True,
            digits=2,
            help_text="Angle between the specimen axis and the crystal c axis.",
        ),
        Column("azimuth_deg", "Azimuth", units="deg", numeric=True, digits=2),
    )

    result = AppResult(
        title=f"{spec.name}: orientation of the view",
        summary=(
            f"From {source}: {angle_text} in the "
            f"{'Bunge' if convention == 'bunge' else 'Matthies'} convention, equivalently a "
            f"rotation of {angle_deg:.2f} deg about "
            f"[{axis_vector[0]:.3f} {axis_vector[1]:.3f} {axis_vector[2]:.3f}] in the specimen "
            "frame. The screen is the specimen frame — RD right, TD up, ND out of the screen — "
            f"so the camera matrix C satisfies v_specimen = C v_crystal. The table gives the "
            f"crystal direction along each specimen axis, folded into the {spec.point_group} "
            "fundamental sector; that is the inverse pole figure, one point per axis."
        ),
        table=ResultTable(
            columns=columns,
            rows=tuple(rows),
            caption=f"Crystal direction along each specimen axis for this view of {spec.name}.",
        ),
        data={
            "camera_matrix": camera,
            "euler": {
                "convention": convention,
                "angles_deg": [float(value) for value in angles],
                "names": list(angle_names),
            },
            "euler_other": {
                "convention": other,
                "angles_deg": [float(value) for value in other_angles],
            },
            # Bunge is stated unconditionally, whichever convention was asked
            # for. It is the convention every EBSD file, every ODF section and
            # every published orientation is written in, so a reader who has
            # switched the picker to Matthies still needs it in front of them —
            # and having it only in whichever of the two slots above happens to
            # hold it makes every consumer decode the pair to find it.
            "euler_bunge": {
                "convention": "bunge",
                "angles_deg": [
                    float(value)
                    for value in (
                        angles if convention == "bunge" else other_angles
                    )
                ],
                "names": ["phi1", "Phi", "phi2"],
            },
            "axis_angle": {
                "axis": [float(value) for value in axis_vector],
                "angle_deg": float(angle_deg),
            },
            "poles": pole_points,
            "ipf_points": ipf_points,
            "projection": method,
            "sector_outline": _sector_outline(
                np.asarray(sector.vertices, dtype=float), method=method
            ),
            "columns": [column.to_json() for column in columns],
        },
        inputs={
            "phase": spec.to_json(),
            "euler_convention": convention,
            "angle1": float(angles[0]),
            "angle2": float(angles[1]),
            "angle3": float(angles[2]),
            "camera_matrix": " ".join(f"{value!r}" for value in camera),
            "poles": [list(row) for row in pole_rows],
            "projection": method,
        },
        notes=(
            "RD is screen right and TD is screen up, so the pole figure is the same view as the "
            "structure beside it. Pole figures elsewhere in the literature are usually drawn "
            "with RD at the top; the ninety-degree difference is deliberate and is stated here "
            "rather than left for the reader to discover.",
            "The crystal direction along each axis is folded into the fundamental sector, so it "
            "is one of a symmetry-equivalent set rather than a unique answer. The label is the "
            "nearest low-index direction and its angular residual is given beside it.",
        ),
        citations=(_CITATION_BUNGE, _CITATION_RANDLE),
    )
    return result.to_json()


def _camera_matrix_values(text: str) -> list[float]:
    """Parse the nine numbers of a camera matrix out of one text field.

    Accepts whitespace, commas, or both, because the viewer sends
    space-separated numbers and a person typing a matrix by hand will not.
    """

    parts = [part for part in re.split(r"[,\s]+", text.strip()) if part]
    try:
        values = [float(part) for part in parts]
    except ValueError as error:
        raise InvalidInputError(
            "The camera matrix must be nine numbers separated by spaces or commas.",
            field="camera_matrix",
            hint="Leave it empty to use the Euler angles instead.",
        ) from error
    if len(values) != 9:
        raise InvalidInputError(
            f"The camera matrix needs nine numbers; got {len(values)}.",
            field="camera_matrix",
            hint="Leave it empty to use the Euler angles instead.",
        )
    return values
