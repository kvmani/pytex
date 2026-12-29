"""Named and user-defined orientation relationships.

Registers ``calc.orientation_relationship``.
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
    ChoiceParameter,
    IndicesParameter,
    ObjectParameter,
    Parameter,
)
from pytex.app.results import AppResult, Column, ResultTable
from pytex.app.services._calculator_labels import direction_label, phase_parameter, plane_label

# --------------------------------------------------------------------------
# Named orientation relationships
# --------------------------------------------------------------------------

#: The named relationships the calculator offers, as choice options.
#:
#: Names and defining parallelisms follow the literature they are attributed to;
#: the constructors live in :mod:`pytex.core.transformation`, so the application
#: never re-derives a relationship it can look up.
#: The identifier of the user-defined relationship.
#:
#: Not a constructor on :class:`OrientationRelationship` but a *statement* the
#: user makes -- a parent plane parallel to a child plane, a parent direction
#: parallel to a child direction -- which is what every named relationship in
#: the table below also is. It is resolved by :func:`resolve_relationship`
#: through the same ``from_parallel_plane_direction`` constructor the named ones
#: use, so a custom relationship is not a second class of object: variants,
#: packets, intervariant boundaries and composite diffraction all work on it
#: unchanged.
CUSTOM_RELATIONSHIP = "custom"


_RELATIONSHIPS: tuple[tuple[str, str, str], ...] = (
    (
        "kurdjumov_sachs",
        "Kurdjumov-Sachs (fcc to bcc)",
        "{111}γ ∥ {110}α with ⟨110⟩γ ∥ ⟨111⟩α; 24 variants.",
    ),
    (
        "nishiyama_wassermann",
        "Nishiyama-Wassermann (fcc to bcc)",
        "{111}γ ∥ {110}α with ⟨112⟩γ ∥ ⟨110⟩α; 12 variants.",
    ),
    ("bain", "Bain (fcc to bcc)", "The pure strain path; 3 variants, no shear."),
    (
        "greninger_troiano",
        "Greninger-Troiano (fcc to bcc)",
        "An irrational relationship lying between Kurdjumov-Sachs and Nishiyama-Wassermann.",
    ),
    ("pitsch", "Pitsch (fcc to bcc)", "{100}γ ∥ {110}α with ⟨110⟩γ ∥ ⟨111⟩α."),
    (
        "burgers",
        "Burgers (bcc to hcp)",
        "{110}β ∥ {0001}α with ⟨111⟩β ∥ ⟨11-20⟩α; the titanium and zirconium relationship.",
    ),
    (
        "cube_on_cube",
        "Cube-on-cube (cubic to cubic)",
        "(001) ∥ (001) with [100] ∥ [100]; parallel axes, the identity rotation; 1 variant.",
    ),
    (
        "fcc_twin",
        "Coherent twin (fcc, Σ3)",
        "(111) ∥ (111) with [1-10] ∥ [-110]; 60° about ⟨111⟩ after reduction; 4 variants.",
    ),
    (
        CUSTOM_RELATIONSHIP,
        "Custom — your own parallelisms",
        "State a plane pair and a direction pair yourself; everything else is derived from them.",
    ),
)


#: How each relationship is written in prose and in a title.
#:
#: The identifier is a slug (``kurdjumov_sachs``) and the choice label carries a
#: parenthetical the picker needs but a sentence does not
#: (``Kurdjumov-Sachs (fcc to bcc)``). Titles and prose take the name alone, from
#: here, so that no surface has to reconstruct it — and so that a heading never
#: reads ``kurdjumov-sachs``, which is a variable name, not a pair of surnames.
RELATIONSHIP_NAMES: dict[str, str] = {
    identifier: label.split(" (")[0] for identifier, label, _ in _RELATIONSHIPS
} | {
    # A sentence says "the custom relationship", not "the Custom - your own
    # parallelisms relationship". The picker needs the longer label to explain
    # itself; prose needs the noun.
    CUSTOM_RELATIONSHIP: "custom",
    # Catalogued for comparison but not offered as a construction, so it has no
    # entry among the options above. It still reaches the screen: every
    # characterization of a bcc-to-hcp pair ranks it as the runner-up to
    # Burgers, and without a display name it printed as "shoji-nishiyama"
    # beside properly cased names.
    "shoji_nishiyama": "Shoji-Nishiyama",
}


def relationship_name(identifier: str) -> str:
    """Return the human-readable name of a relationship identifier."""

    return RELATIONSHIP_NAMES.get(identifier, identifier.replace("_", "-"))


#: Constructor name on :class:`OrientationRelationship` for each option.
_RELATIONSHIP_CONSTRUCTORS = {
    "kurdjumov_sachs": "from_kurdjumov_sachs_correspondence",
    "nishiyama_wassermann": "from_nishiyama_wassermann_correspondence",
    "bain": "from_bain_correspondence",
    "greninger_troiano": "from_greninger_troiano_correspondence",
    "pitsch": "from_pitsch_correspondence",
    "burgers": "from_burgers_correspondence",
    "cube_on_cube": "from_cube_on_cube_correspondence",
    "fcc_twin": "from_fcc_twin_correspondence",
}


def custom_relationship_parameters(
    *, group: str = "Custom relationship", collapsed: bool = True
) -> tuple[Parameter, ...]:
    """The four index rows that define a relationship the user states themselves.

    Purpose
    -------
    A published orientation relationship is a pair of parallelisms, and the
    named entries in :data:`_RELATIONSHIPS` are nothing more than those pairs
    written down once. These parameters let a user write down a pair that is not
    on the list -- one from a paper, one they have just fitted, or one they want
    to test a hypothesis with -- and get the same treatment: the misorientation,
    every crystallographically distinct variant, the packet grouping, the
    intervariant boundaries, and the composite diffraction pattern.

    Declared once and shared by every operation that offers the relationship
    picker, so a custom relationship means the same thing in the variant table
    as it does in the composite pattern.

    When to use
    -----------
    On an operation whose ``relationship`` picker offers *Custom*, where they
    apply only to that choice: they are ignored otherwise, and grouped behind
    their own disclosure so they cost nothing on screen while the relationship
    is a named one. On an operation that is *about* a user-stated relationship
    -- ``variants.custom_relationship`` -- they are the subject rather than a
    fallback, so it passes its own heading and ``collapsed=False`` and they open
    with the panel.

    Parameters
    ----------
    group : str
        Control-panel section the four rows are gathered under.
    collapsed : bool
        Whether that section starts closed.

    Returns
    -------
    tuple of Parameter
        Parent plane, child plane, parent direction, child direction.
    """

    return (
        IndicesParameter(
            name="custom_parent_plane",
            label="Parent plane (hkl)",
            help_text=(
                "The parent plane held parallel to the child plane. With the direction pair "
                "below, this is the whole statement of the relationship: Kurdjumov-Sachs is "
                "(111) here, (011) as the child plane, [-101] and [-1-11] as the directions."
            ),
            default=(1, 1, 1),
            group=group,
            group_collapsed=collapsed,
        ),
        IndicesParameter(
            name="custom_child_plane",
            label="Child plane (hkl)",
            help_text="The child plane brought parallel to the parent plane above.",
            default=(0, 1, 1),
            group=group,
            group_collapsed=collapsed,
        ),
        IndicesParameter(
            name="custom_parent_direction",
            label="Parent direction [uvw]",
            help_text=(
                "The parent direction held parallel to the child direction, fixing the rotation "
                "that remains about the common plane normal. It need not lie exactly in the "
                "plane: the normal component is removed, so a literature statement that is only "
                "approximately consistent still yields a proper rotation."
            ),
            default=(-1, 0, 1),
            group=group,
            group_collapsed=collapsed,
        ),
        IndicesParameter(
            name="custom_child_direction",
            label="Child direction [uvw]",
            help_text="The child direction brought parallel to the parent direction above.",
            default=(-1, -1, 1),
            group=group,
            group_collapsed=collapsed,
        ),
    )


def custom_relationship_request(request: dict[str, Any]) -> dict[str, Any]:
    """The ``custom_*`` fields of a request, ready to forward to a sub-request.

    Purpose
    -------
    Some operations compute by calling another operation's handler with a
    hand-built request -- the variant figure draws from the variant pole figure
    rather than reimplementing it -- and a hand-built request lists its keys.
    A custom relationship adds four more, and a forwarder that does not know
    about them turns "Custom" into a missing field at the far end.

    Returning them as a mapping to splat in means a forwarder cannot list three
    of the four, and a fifth added later reaches every forwarder at once.
    """

    return {
        parameter.name: request[parameter.name]
        for parameter in custom_relationship_parameters()
        if parameter.name in request
    }


def resolve_relationship(
    request: dict[str, Any],
    parent_phase: Any,
    child_phase: Any,
    *,
    name: str | None = None,
    custom_name: str | None = None,
) -> Any:
    """Build the relationship an operation was asked for, named or custom.

    Purpose
    -------
    The one place that turns the ``relationship`` choice into an
    :class:`~pytex.core.transformation.OrientationRelationship`. Three services
    offer the same picker -- the calculator, the variant tools, and composite
    diffraction -- and each used to carry its own copy of the lookup, which is
    three places for an option to go missing from.

    Parameters
    ----------
    request : dict
        The validated request. Read for ``relationship`` unless ``name`` says
        otherwise, and for the ``custom_*`` index rows when the choice is
        ``"custom"``.
    parent_phase, child_phase : Phase
        The two phases the relationship is built between.
    name : str, optional
        Use this identifier instead of the one in the request.
    custom_name : str, optional
        The name a user-stated relationship is built under, and therefore the
        name it carries into ``describe()``, reports and figures. Ignored for a
        named relationship, whose name is its own. Defaults to ``"custom"``.

    Returns
    -------
    OrientationRelationship

    Raises
    ------
    InvalidInputError
        When a named relationship does not apply to these phases, or when a
        custom statement does not define a rotation. Both name ``relationship``
        so the message lands on the control the user chose from.
    """

    from pytex.core.lattice import CrystalDirection, CrystalPlane, MillerIndex
    from pytex.core.transformation import OrientationRelationship

    identifier = str(name if name is not None else request["relationship"])
    if identifier != CUSTOM_RELATIONSHIP:
        constructor = getattr(OrientationRelationship, _RELATIONSHIP_CONSTRUCTORS[identifier])
        try:
            return constructor(parent_phase=parent_phase, child_phase=child_phase)
        except (ValueError, TypeError) as error:
            raise InvalidInputError(
                f"The {relationship_name(identifier)} relationship does not apply to these "
                f"phases: {error}",
                field="relationship",
                hint=(
                    "The fcc-to-bcc relationships, cube-on-cube and the coherent twin need a "
                    "cubic parent and a cubic child; Burgers needs a cubic parent and a "
                    "hexagonal child. Choose Custom to state a relationship these two phases "
                    "can actually carry."
                ),
            ) from error

    def _row(field: str) -> list[float]:
        row = request.get(field)
        if row is None:
            raise InvalidInputError(
                "A custom relationship needs all four index rows.",
                field=field,
                hint=(
                    "Choose a named relationship, or fill in the parent and child plane and "
                    "the parent and child direction."
                ),
            )
        return [float(value) for value in row]

    def _plane(field: str, phase: Any) -> Any:
        indices = np.asarray([int(value) for value in _row(field)], dtype=np.int64)
        return CrystalPlane(MillerIndex(indices=indices, phase=phase), phase=phase)

    def _direction(field: str, phase: Any) -> Any:
        return CrystalDirection(np.asarray(_row(field), dtype=np.float64), phase=phase)

    try:
        return OrientationRelationship.from_parallel_plane_direction(
            name=custom_name or CUSTOM_RELATIONSHIP,
            parent_plane=_plane("custom_parent_plane", parent_phase),
            child_plane=_plane("custom_child_plane", child_phase),
            parent_direction=_direction("custom_parent_direction", parent_phase),
            child_direction=_direction("custom_child_direction", child_phase),
        )
    except (ValueError, TypeError, np.linalg.LinAlgError) as error:
        raise InvalidInputError(
            f"Those parallelisms do not define a rotation: {error}",
            field="relationship",
            hint=(
                "The direction must not be parallel to its own plane normal — with nothing "
                "left lying in the plane there is no rotation about the normal to fix. "
                "Kurdjumov-Sachs is the worked shape: parent (111) with [-101], child (011) "
                "with [-1-11]."
            ),
        ) from error


@REGISTRY.operation(
    "calc.orientation_relationship",
    title="Named orientation relationship",
    summary="Parallelisms, misorientation, and variants of a classical OR.",
    help_text=(
        "Builds one of the classical orientation relationships between the two phases and "
        "reports what it actually asserts: the defining plane and direction parallelisms, the "
        "misorientation angle and axis, and every crystallographically distinct variant.\n\n"
        "The variant table is the reason to run this rather than to quote a number. One parent "
        "grain transforming under Kurdjumov-Sachs produces 24 child orientations, not one, and "
        "that multiplicity is what makes packets and blocks visible in an EBSD map.\n\n"
        "Bain is included for contrast: 3 variants and no shear, so it is the reference against "
        "which the shear-carrying relationships are understood."
    ),
    parameters=(
        phase_parameter(
            label="Parent phase",
            help_text=(
                "The phase that transforms — austenite for the fcc-to-bcc relationships, beta "
                "for Burgers."
            ),
            builtin="austenite_fcc",
        ),
        ObjectParameter(
            name="child_phase",
            label="Child phase",
            help_text="The product phase — ferrite or martensite, or alpha for Burgers.",
            editor="phase",
            default={"builtin": "fe_bcc"},
        ),
        ChoiceParameter(
            name="relationship",
            label="Relationship",
            help_text=(
                "Which relationship to build. **Custom** takes the parallelisms from the boxes "
                "below instead of from this list, and everything else — the misorientation, the "
                "variants, the parallelism table — is derived from them exactly as it is for a "
                "named relationship."
            ),
            options=_RELATIONSHIPS,
            default="kurdjumov_sachs",
        ),
        *custom_relationship_parameters(),
        BooleanParameter(
            name="reduce_by_child_symmetry",
            label="Reduce variants by child symmetry",
            help_text=(
                "On, the list holds one entry per crystallographically distinct child "
                "orientation, which is the count quoted in the literature. Off lists every "
                "symmetry image, which is longer and rarely what is wanted."
            ),
            default=True,
            advanced=True,
        ),
    ),
    returns="One row per variant, with the parallelisms and the OR prose under `data`.",
    panel="calculator",
    citations=(
        "Kurdjumov & Sachs, Z. Phys. 64 (1930) 325.",
        "Nishiyama, Sci. Rep. Tohoku Univ. 23 (1934) 637.",
        "Burgers, Physica 1 (1934) 561.",
        "Morito et al., Acta Mater. 51 (2003) 1789 (variant numbering).",
    ),
    tags=("orientation relationship", "variant", "martensite", "Bain", "Burgers", "OR"),
)
def _orientation_relationship(request: dict[str, Any]) -> dict[str, Any]:
    parent_spec, parent_phase = phase_from_request(request["phase"])
    child_spec, child_phase = phase_from_request(request["child_phase"])
    name = str(request["relationship"])
    relationship = resolve_relationship(request, parent_phase, child_phase, name=name)
    variants = relationship.generate_variants(
        reduce_by_child_symmetry=bool(request["reduce_by_child_symmetry"])
    )
    representative = relationship.misorientation()
    rows: list[dict[str, Any]] = []
    for variant in variants:
        rotation = variant.parent_to_child_rotation
        variant_axis = np.asarray(rotation.axis, dtype=float)
        rows.append(
            {
                "variant": int(variant.variant_index),
                "angle_deg": float(rotation.angle_deg),
                "axis_x": float(variant_axis[0]),
                "axis_y": float(variant_axis[1]),
                "axis_z": float(variant_axis[2]),
            }
        )
    plane_pairs = [
        {
            "parent": plane_label(
                tuple(int(value) for value in parent.miller.as_array()), spec=parent_spec
            ),
            "child": plane_label(
                tuple(int(value) for value in child.miller.as_array()), spec=child_spec
            ),
        }
        for parent, child in relationship.parallel_planes
    ]
    direction_pairs = [
        {
            "parent": direction_label(
                tuple(round(value) for value in parent.coordinates), spec=parent_spec
            ),
            "child": direction_label(
                tuple(round(value) for value in child.coordinates), spec=child_spec
            ),
        }
        for parent, child in relationship.parallel_directions
    ]
    axis = np.asarray(representative.rotation.axis, dtype=float)
    label = relationship_name(name)
    result = AppResult(
        title=f"{label}: {parent_spec.name} to {child_spec.name}",
        summary=(
            f"The {label} relationship carries {parent_spec.name} into {child_spec.name} with "
            + (
                f"{plane_pairs[0]['parent']} ∥ {plane_pairs[0]['child']}"
                if plane_pairs
                else "no defining plane parallelism"
            )
            + (
                f" and {direction_pairs[0]['parent']} ∥ {direction_pairs[0]['child']}"
                if direction_pairs
                else ""
            )
            + f". The representative misorientation is {representative.angle_deg:.2f}° about "
            f"[{axis[0]:.3f} {axis[1]:.3f} {axis[2]:.3f}], and one parent grain produces "
            f"{len(rows)} crystallographically distinct child orientations."
        ),
        table=ResultTable(
            columns=(
                Column("variant", "Variant", numeric=True),
                Column("angle_deg", "Angle", units="°", numeric=True, digits=4),
                Column("axis_x", "Axis x", numeric=True, digits=5),
                Column("axis_y", "Axis y", numeric=True, digits=5),
                Column("axis_z", "Axis z", numeric=True, digits=5),
            ),
            rows=tuple(rows),
            caption=f"Variants of the {label} relationship.",
        ),
        data={
            "relationship": name,
            "variant_count": len(rows),
            "misorientation_angle_deg": float(representative.angle_deg),
            "misorientation_axis": [float(value) for value in axis],
            "parallel_planes": plane_pairs,
            "parallel_directions": direction_pairs,
            "description": relationship.describe(),
        },
        inputs={
            "phase": parent_spec.to_json(),
            "child_phase": child_spec.to_json(),
            "relationship": name,
            "reduce_by_child_symmetry": bool(request["reduce_by_child_symmetry"]),
        },
        citations=("Morito et al., Acta Mater. 51 (2003) 1789.",),
    )
    return result.to_json()
