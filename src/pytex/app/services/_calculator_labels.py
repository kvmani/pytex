"""The calculator's citations, phase inputs and index labels, and the rotation a
request names.

Private part of :mod:`pytex.app.services.calculator`, which imports it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from pytex.app.errors import InvalidInputError
from pytex.app.phases import PhaseSpec
from pytex.app.registry import (
    ChoiceParameter,
    NumberParameter,
    ObjectParameter,
    Parameter,
)
from pytex.app.results import Column
from pytex.core.lattice import Phase
from pytex.core.miller import (
    MillerDirectionSet,
    MillerPlaneSet,
)
from pytex.core.notation import format_miller_indices
from pytex.core.orientation import Rotation

_CITATION_ITA = "International Tables for Crystallography, Volume A (Space-Group Symmetry), 6th ed."


_CITATION_CULLITY = "Cullity & Stock, Elements of X-Ray Diffraction, 3rd ed., Appendix 3."


_CITATION_FRANK = (
    "Frank, Acta Crystallogr. 18 (1965) 862 (Miller-Bravais indices as four-dimensional vectors)."
)


_CITATION_OTTE_CROCKER = (
    "Otte & Crocker, Phys. Status Solidi 9 (1965) 441 "
    "(crystallographic formulae for hexagonal lattices)."
)


# --------------------------------------------------------------------------
# Shared parameters and labelling
# --------------------------------------------------------------------------


def phase_parameter(
    name: str = "phase",
    *,
    label: str = "Phase",
    help_text: str | None = None,
    builtin: str | None = None,
) -> ObjectParameter:
    """Return the standard phase-selection parameter.

    Every operation that needs a material takes exactly this parameter, so the
    frontend renders one phase picker everywhere and a phase chosen in one tab
    can be carried into another without translation.

    ``builtin`` names the phase the picker should start on. Give it wherever the
    operation relates two phases: the picker otherwise starts both on the first
    entry in the catalogue, and an operation that needs two *different* phases
    then refuses the very first press of its own button.
    """

    phase_help = help_text or (
        "Choose a built-in phase or enter six cell parameters and a point group. "
        "The point group sets the symmetry; the space-group symbol, if given, sets "
        "which reflections are systematically absent."
    )
    phase_help += (
        " You may instead load a .cif file; PyTex imports its lattice, symmetry, space group "
        "and atomic sites through the canonical CIF phase constructor."
    )
    return ObjectParameter(
        name=name,
        label=label,
        help_text=phase_help,
        editor="phase",
        default=None if builtin is None else {"builtin": builtin},
    )


def _second_phase_parameter(builtin: str | None = None) -> ObjectParameter:
    return ObjectParameter(
        name="other_phase",
        label="Second phase",
        help_text=(
            "The other crystal. Angles between two phases are only defined once their "
            "relative orientation is stated, which is what the rotation below does."
        ),
        editor="phase",
        required=False,
        default=None if builtin is None else {"builtin": builtin},
    )


_ANGLE_DIGITS = 4


def _four_index(spec: PhaseSpec) -> bool:
    return spec.uses_miller_bravais


def plane_label(indices: Sequence[int], *, spec: PhaseSpec, style: str = "plain") -> str:
    """Render one plane in the notation natural to its phase.

    Hexagonal and trigonal phases get four-index Miller-Bravais labels, because
    that is what the literature and every hexagonal-symmetry argument uses; all
    other systems get three.
    """

    from pytex.core.miller import plane_hkl_to_hkil_array

    values = tuple(int(value) for value in indices)
    if _four_index(spec):
        values = tuple(int(value) for value in plane_hkl_to_hkil_array(np.asarray(values))[0])
    return format_miller_indices(values, family="plane", style=style, scope="specific")


def direction_label(indices: Sequence[int], *, spec: PhaseSpec, style: str = "plain") -> str:
    """Render one direction in the notation natural to its phase."""

    from pytex.core.miller import direction_uvw_to_uvtw_array

    values = tuple(int(value) for value in indices)
    if _four_index(spec):
        values = tuple(int(value) for value in direction_uvw_to_uvtw_array(np.asarray(values))[0])
    return format_miller_indices(values, family="direction", style=style, scope="specific")


def family_label(indices: Sequence[int], *, spec: PhaseSpec, family: str) -> str:
    """Render one symmetry family in the notation natural to its phase.

    ``family`` is ``"plane"`` for ``{hkl}`` or ``"direction"`` for
    ``<uvw>``. Hexagonal and trigonal phases get four-index labels, matching
    :func:`plane_label` and :func:`direction_label` for the specific forms.
    """

    from pytex.core.miller import direction_uvw_to_uvtw_array, plane_hkl_to_hkil_array

    values = tuple(int(value) for value in indices)
    if _four_index(spec):
        converter = plane_hkl_to_hkil_array if family == "plane" else direction_uvw_to_uvtw_array
        values = tuple(int(value) for value in converter(np.asarray(values))[0])
    return format_miller_indices(values, family=family, style="plain", scope="family")


def _require_rows(
    rows: tuple[tuple[int, ...], ...] | None, *, field: str, what: str
) -> tuple[tuple[int, ...], ...]:
    if not rows:
        raise InvalidInputError(
            f"Give at least one {what}.",
            field=field,
            hint=f"Enter one {what} per row, for example '1 1 1'.",
        )
    return rows


def _plane_set(phase: Phase, rows: Sequence[Sequence[int]] | np.ndarray) -> MillerPlaneSet:
    return MillerPlaneSet.from_hkl(np.asarray(rows, dtype=int), phase=phase)


def _direction_set(phase: Phase, rows: Sequence[Sequence[int]] | np.ndarray) -> MillerDirectionSet:
    return MillerDirectionSet.from_uvw(np.asarray(rows, dtype=int), phase=phase)


def _plane_family_representatives(phase: Phase, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Group index rows into symmetry families, vectorized over the whole grid.

    Returns one representative row per input and the size of that input's
    antipodal orbit. Two subtleties are handled here rather than left to the
    caller:

    - The library's orbit enumeration reduces indices to lowest terms, so the
      orbit of (222) is reported as the orbit of (111). A d-spacing table must
      keep those apart, because their spacings differ by a factor of two, so the
      common divisor is stripped before grouping and multiplied back afterwards.
    - The representative is the orbit member with the largest packed key, which
      is a deterministic choice that lands on the conventional form — (311)
      rather than (1 -1 3) — without a special case per crystal system.
    """

    indices = np.asarray(rows, dtype=int)
    divisors = np.gcd.reduce(np.abs(indices), axis=1)
    divisors[divisors == 0] = 1
    reduced = indices // divisors[:, np.newaxis]
    members, mask = _plane_set(phase, reduced).symmetry_equivalent_indices()
    members = np.asarray(members, dtype=int)
    valid = np.asarray(mask, dtype=bool)
    span = int(np.abs(members).max(initial=1)) + 1
    packed = ((members[..., 0] + span) * (2 * span) + (members[..., 1] + span)) * (2 * span) + (
        members[..., 2] + span
    )
    packed = np.where(valid, packed, -1)
    chosen = np.argmax(packed, axis=1)
    representatives = members[np.arange(members.shape[0]), chosen]
    return representatives * divisors[:, np.newaxis], valid.sum(axis=1)


def _pair_rows(
    left_rows: Sequence[Sequence[int]],
    right_rows: Sequence[Sequence[int]],
    angles_deg: np.ndarray,
    *,
    spec: PhaseSpec,
    other_spec: PhaseSpec | None,
    family: str,
    left_extra: np.ndarray | None = None,
    right_extra: np.ndarray | None = None,
) -> tuple[dict[str, Any], ...]:
    """Flatten an angle matrix into one row per pair, skipping the diagonal.

    A matrix is what a user wants to *look* at; one row per pair is what a user
    wants to *export*. Both come from the same array, so they cannot disagree.
    """

    labeller = plane_label if family == "plane" else direction_label
    right_spec = other_spec or spec
    rows: list[dict[str, Any]] = []
    for i, left in enumerate(left_rows):
        for j, right in enumerate(right_rows):
            if other_spec is None and j <= i:
                continue
            entry: dict[str, Any] = {
                "left": labeller(left, spec=spec),
                "right": labeller(right, spec=right_spec),
                "angle_deg": float(angles_deg[i, j]),
            }
            if left_extra is not None:
                entry["left_d_angstrom"] = float(left_extra[i])
            if right_extra is not None:
                entry["right_d_angstrom"] = float(right_extra[j])
            rows.append(entry)
    return tuple(rows)


def _angle_columns(*, family: str, with_spacing: bool) -> tuple[Column, ...]:
    what = "Plane" if family == "plane" else "Direction"
    columns = [
        Column("left", f"{what} 1"),
        Column("right", f"{what} 2"),
        Column("angle_deg", "Angle", units="°", numeric=True, digits=_ANGLE_DIGITS),
    ]
    if with_spacing:
        columns.extend(
            [
                Column(
                    "left_d_angstrom",
                    "d₁",
                    units="Å",
                    numeric=True,
                    digits=5,
                    help_text="Interplanar spacing of the first plane.",
                ),
                Column("right_d_angstrom", "d₂", units="Å", numeric=True, digits=5),
            ]
        )
    return tuple(columns)


def _matrix_payload(
    left_rows: Sequence[Sequence[int]],
    right_rows: Sequence[Sequence[int]],
    angles_deg: np.ndarray,
    *,
    spec: PhaseSpec,
    other_spec: PhaseSpec | None,
    family: str,
) -> dict[str, Any]:
    labeller = plane_label if family == "plane" else direction_label
    right_spec = other_spec or spec
    return {
        "row_labels": [labeller(row, spec=spec) for row in left_rows],
        "column_labels": [labeller(row, spec=right_spec) for row in right_rows],
        "values_deg": [[float(value) for value in row] for row in angles_deg],
    }


def _rotation_from_request(
    convention: str, values: tuple[float, float, float], angle_deg: float
) -> Rotation:
    """Build the rotation that carries the second crystal into the first.

    Two conventions are offered because researchers hold relative orientations
    in two different ways: Bunge Euler angles, which is how an OR arrives from
    EBSD software, and an axis with an angle, which is how one arrives from a
    misorientation table.
    """

    if convention == "bunge":
        return Rotation.from_bunge_euler(values[0], values[1], values[2], degrees=True)
    axis = np.asarray(values, dtype=float)
    if not np.any(axis):
        raise InvalidInputError(
            "The rotation axis must not be the zero vector.",
            field="rotation_values",
            hint="Give a direction such as 1 1 1.",
        )
    return Rotation.from_axis_angle(axis, math.radians(angle_deg))


#: The first Kurdjumov-Sachs variant, as the rotation this operation consumes.
#:
#: It is the opening state of the cross-phase angle operation, so that the first
#: press of the button answers the question the help text poses — does this
#: relationship really put a {111} of the parent on a {110} of the product —
#: instead of comparing a phase with itself through a null rotation. It does:
#: the top row of that first table is austenite (111) against ferrite (011) at 0°.
#:
#: Two conventions are folded in and both matter. The operation carries the
#: *second* crystal into the first, so the rotation wanted here is the inverse of
#: the variant's parent-to-child rotation; the inverse is written by negating the
#: axis rather than the angle, because a negative angle in a form field reads as
#: a mistake. And a variant rotation is used rather than the disorientation,
#: because the disorientation is a symmetry-reduced representative that need not
#: map (111) onto (011) — it maps *some* member of each family onto the other,
#: which is the right answer to a different question.
#:
#: The numbers are not transcribed from the literature: they are what
#: :meth:`OrientationRelationship.from_kurdjumov_sachs_correspondence` computes
#: for austenite and ferrite, and
#: ``test_app_calculator.py::test_kurdjumov_sachs_default_matches_the_computed_relationship``
#: recomputes them and fails if the two ever part company.
KS_VARIANT_AXIS: tuple[float, float, float] = (-0.177620, 0.177620, -0.967937)


KS_VARIANT_ANGLE_DEG: float = 42.847760


def _rotation_parameters(
    *,
    convention: str = "bunge",
    components: tuple[float, float, float] = (0.0, 0.0, 0.0),
    angle_deg: float = 0.0,
) -> tuple[Parameter, ...]:
    """Return the relative-orientation parameter group.

    The defaults are per-operation because "no rotation" is a sensible opening
    state for some cross-phase questions and a meaningless one for others.
    """

    return (
        ChoiceParameter(
            name="rotation_convention",
            label="Relative orientation",
            help_text=(
                "How the rotation carrying the second crystal into the first is stated. "
                "Bunge Euler angles are what EBSD software reports; axis and angle is what "
                "a misorientation or orientation-relationship table reports."
            ),
            options=(
                ("bunge", "Bunge Euler (φ₁, Φ, φ₂)", "Three ZXZ Euler angles in degrees."),
                ("axis_angle", "Axis and angle", "A rotation axis in crystal 1, plus an angle."),
            ),
            default=convention,
            group="Relative orientation",
        ),
        NumberParameter(
            name="rotation_1",
            label="First angle, or the axis x component",
            help_text="First Euler angle in degrees, or the x component of the rotation axis.",
            default=components[0],
            group="Relative orientation",
            row="Relative orientation",
            field_width="short",
        ),
        NumberParameter(
            name="rotation_2",
            label="Second angle, or the axis y component",
            help_text="Second Euler angle in degrees, or the y component of the rotation axis.",
            default=components[1],
            group="Relative orientation",
            row="Relative orientation",
            field_width="short",
        ),
        NumberParameter(
            name="rotation_3",
            label="Third angle, or the axis z component",
            help_text="Third Euler angle in degrees, or the z component of the rotation axis.",
            default=components[2],
            group="Relative orientation",
            row="Relative orientation",
            field_width="short",
        ),
        NumberParameter(
            name="rotation_angle_deg",
            label="Rotation angle",
            help_text=(
                "Rotation angle for the axis-and-angle convention. Ignored for Euler angles."
            ),
            units="°",
            default=angle_deg,
            group="Relative orientation",
            symbol="omega",
            field_width="short",
        ),
    )
