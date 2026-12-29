"""Parent and child crystals drawn together: the composite scene and the contact sheet.

Registers ``variants.composite_scene`` and ``variants.contact_sheet``. Private part of
:mod:`pytex.app.services.variants`, which imports it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pytex.app.errors import InvalidInputError
from pytex.app.phases import PhaseSpec, phase_from_request
from pytex.app.registry import (
    REGISTRY,
    BooleanParameter,
    ChoiceParameter,
    IndicesParameter,
    IntegerParameter,
)
from pytex.app.results import AppResult, Column, ResultTable
from pytex.app.services._variants_poles import (
    _CANONICAL_CHILD,
    _CANONICAL_PACKET_PLANE,
    _CANONICAL_PARENT,
    _CANONICAL_RELATIONSHIP,
    _CITATION_MORITO,
    _nearest_axis,
    _packet_labels,
)
from pytex.app.services.calculator import (
    _RELATIONSHIPS,
    custom_relationship_parameters,
    direction_label,
    phase_parameter,
    plane_label,
    relationship_name,
    resolve_relationship,
)
from pytex.app.services.crystal import (
    scene_payload,
)
from pytex.core.miller import canonicalize_sign

#: Placement modes for the two crystals of a composite scene.
_PLACEMENTS: tuple[tuple[str, str, str], ...] = (
    (
        "interpenetrating",
        "Interpenetrating",
        "Both crystals share one origin. This is the placement in which the parallelism is "
        "visible, because the parallel plane and direction physically coincide.",
    ),
    (
        "side_by_side",
        "Side by side",
        "The child is translated clear of the parent along the world x axis. Easier to read "
        "each structure, at the cost of the coincidence being implied rather than seen.",
    ),
)


def _canonical_plane(values: Any) -> tuple[int, int, int]:
    """A plane's index triple under the repository's one sign rule.

    A plane has no sign, and which of ``(1 1 -1)`` and ``(-1 -1 1)`` a symmetry
    image comes back as is an artefact. ``canonicalize_sign`` is that rule, and
    it is deliberately *not* applied to directions, where the two spellings are
    opposite directions.
    """

    canonical = canonicalize_sign(_index_triple(values))[0]
    return (int(canonical[0]), int(canonical[1]), int(canonical[2]))


def _index_triple(values: Any) -> tuple[int, int, int]:
    """An index triple as three plain ints, rounded from float coordinates."""

    rounded = [round(float(value)) for value in np.asarray(values).reshape(-1)]
    if len(rounded) != 3:
        raise InvalidInputError("Expected a three-index triple.", field="relationship")
    return (rounded[0], rounded[1], rounded[2])


def _composite_relationship(request: dict[str, Any]) -> tuple[Any, Any, Any, Any, Any]:
    """Resolve both phases and the relationship, refusing phases with no atoms."""

    parent_spec, parent_phase = phase_from_request(request["phase"])
    child_spec, child_phase = phase_from_request(request["child_phase"])
    for spec in (parent_spec, child_spec):
        if not spec.has_structure:
            raise InvalidInputError(
                f"{spec.name} carries no atomic basis, so there is nothing to draw.",
                field="phase" if spec is parent_spec else "child_phase",
                hint=(
                    "Choose a built-in phase, or add atomic sites to the phase description. "
                    "Lattice geometry alone supports the calculator but not the viewer."
                ),
            )
    relationship = resolve_relationship(request, parent_phase, child_phase)
    return parent_spec, parent_phase, child_spec, child_phase, relationship


def _resolved_variants(relationship: Any) -> tuple[Any, ...]:
    variants = relationship.generate_variants()
    if not variants:  # pragma: no cover - a relationship always has at least one
        raise InvalidInputError("This relationship generates no variants.", field="relationship")
    return tuple(variants)


def _variant_at(relationship: Any, index: int) -> Any:
    """The one-based variant, or an error naming the field the user can fix."""

    variants = _resolved_variants(relationship)
    if not 1 <= index <= len(variants):
        raise InvalidInputError(
            f"This relationship has {len(variants)} variants, so variant {index} does not exist.",
            field="variant",
            hint=(
                f"Choose a variant between 1 and {len(variants)}. Kurdjumov-Sachs and "
                "Greninger-Troiano have 24; Nishiyama-Wassermann, Pitsch and Burgers have 12; "
                "Bain has 3."
            ),
        )
    return variants[index - 1]


def _child_translation(placement: str, parent_scene: Any, child_scene: Any) -> list[float]:
    """Where the child sits relative to the parent, for the chosen placement."""

    if placement != "side_by_side":
        return [0.0, 0.0, 0.0]
    parent_bounds = np.asarray(parent_scene.bounds(), dtype=float)
    child_bounds = np.asarray(child_scene.bounds(), dtype=float)
    span = float(parent_bounds[1][0] - parent_bounds[0][0])
    span += float(child_bounds[1][0] - child_bounds[0][0])
    return [0.65 * span, 0.0, 0.0]


def _primitive_payload(primitives: Any, rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """The world-frame OR primitives as JSON the browser can draw directly.

    Everything is in Cartesian angstrom in the world frame — which is the parent
    crystal frame — so the browser applies the camera rotation and nothing else.

    Every object is emitted **as the scene built it**, both crystals' copies
    included. The browser used to be handed one copy of each and told to make
    the second by translating it, which was right only while the overlays were
    origin-centred squares: clipped to their own cells, the parent's plane and
    the child's plane have different outlines and neither is a translation of
    the other.

    ``rows`` relabels each object with the **pair** it stands for, taken from
    the same parallelism rows the table and the caption use, in the phases' own
    notation. Only the objects the scene labelled are relabelled — one copy of
    each statement, on the parent — so the second copy stays silent instead of
    printing the pair twice over one figure. A normal's label is rebuilt rather
    than translated, and its length *is* the interplanar spacing, so the number
    beside it is measured off the geometry rather than copied from a string.
    """

    plane_rows = [row for row in rows or [] if row["kind"] == "plane"]
    direction_rows = [row for row in rows or [] if row["kind"] == "direction"]
    plane_cursor = 0
    normal_cursor = 0
    direction_cursor = 0

    def _pair_text(candidates: list[dict[str, Any]], index: int, fallback: Any) -> Any:
        if index < len(candidates):
            row = candidates[index]
            return f"{row['parent']} \u2225 {row['child']}"
        return fallback

    patches: list[dict[str, Any]] = []
    for patch in primitives.patches:
        labelled = bool(patch.label)
        patch_label: Any = patch.label
        if labelled and plane_rows:
            patch_label = _pair_text(plane_rows, plane_cursor, patch.label)
            plane_cursor += 1
        patches.append(
            {
                "vertices": [[float(value) for value in vertex] for vertex in patch.vertices],
                "normal": [float(value) for value in patch.normal],
                "color": str(patch.color),
                "alpha": float(patch.alpha),
                "label": patch_label or None,
            }
        )

    arrows: list[dict[str, Any]] = []
    for arrow in primitives.arrows:
        role = str(getattr(arrow, "role", "direction"))
        labelled = bool(arrow.label)
        label: Any = arrow.label
        if labelled and role == "normal":
            spacing = float(np.linalg.norm(np.asarray(arrow.head) - np.asarray(arrow.tail)))
            plane = (
                plane_rows[normal_cursor]["parent"] if normal_cursor < len(plane_rows) else "plane"
            )
            label = f"n {plane} \u00b7 d = {spacing:.3f} \u00c5"
            normal_cursor += 1
        elif labelled and direction_rows:
            label = _pair_text(direction_rows, direction_cursor, arrow.label)
            direction_cursor += 1
        arrows.append(
            {
                "tail": [float(value) for value in arrow.tail],
                "head": [float(value) for value in arrow.head],
                "color": str(arrow.color),
                "role": role,
                "label": label or None,
            }
        )

    return {"arrows": arrows, "patches": patches}


def _parallelism_rows(
    variant: Any, *, parent_spec: PhaseSpec, child_spec: PhaseSpec
) -> list[dict[str, Any]]:
    """What *this* variant holds parallel, labelled with its own indices.

    Read from ``TransformationVariant.parallel_planes`` / ``.parallel_directions``
    rather than from the relationship: under variant k the parent-side objects
    are the symmetry images under that variant's operator, so quoting the
    relationship's nominal pair would label the figure with another variant's
    indices.
    """

    rows: list[dict[str, Any]] = []
    for parent_plane, child_plane in variant.parallel_planes:
        # A plane has no sign: (111) and (-1-1-1) name the same plane. Left
        # unsigned, the 24 Kurdjumov-Sachs variants appear to name eight parent
        # planes where they name four, and the packet column stops agreeing
        # with the plane column beside it.
        parent_indices = _canonical_plane(parent_plane.miller.indices)
        child_indices = _canonical_plane(child_plane.miller.indices)
        rows.append(
            {
                "kind": "plane",
                "parent": plane_label(parent_indices, spec=parent_spec),
                "child": plane_label(child_indices, spec=child_spec),
                "parent_indices": list(parent_indices),
                "child_indices": list(child_indices),
            }
        )
    for parent_direction, child_direction in variant.parallel_directions:
        parent_indices = _index_triple(parent_direction.coordinates)
        child_indices = _index_triple(child_direction.coordinates)
        rows.append(
            {
                "kind": "direction",
                "parent": direction_label(parent_indices, spec=parent_spec),
                "child": direction_label(child_indices, spec=child_spec),
                "parent_indices": list(parent_indices),
                "child_indices": list(child_indices),
            }
        )
    return rows


def _axis_in_basis(axis_cartesian: Any, phase: Any, spec: PhaseSpec) -> dict[str, Any]:
    """One rotation axis, named in one phase's own indices.

    The Cartesian components are the same in both crystal frames — the axis is
    the fixed vector of the map between them — so what changes from the parent
    row to the child row is only how the vector is *indexed*: a three-index
    ``[uvw]`` against the cubic basis, a four-index ``[uvtw]`` against the
    hexagonal one. Both are reported because a Burgers axis quoted only in the
    bcc basis is unusable to anyone working in the alpha phase, and the other
    way about.

    The residual travels with the label: these axes are not in general rational
    in either basis, and a label with no error beside it would claim they were.
    """

    axis = np.asarray(axis_cartesian, dtype=float)
    label, deviation = _nearest_axis(axis, phase, spec)
    return {
        "label": label,
        "deviation_deg": float(deviation),
        "cartesian": [float(value) for value in axis],
    }


def _crystal_axes(phase: Any, spec: PhaseSpec, matrix: Any = None) -> list[dict[str, Any]]:
    """A crystal's own axes as world vectors, labelled the way that phase is indexed.

    Every panel of the wall draws two of these, one per phase, because the whole
    claim being made is about the relative orientation of two *crystals* and a
    picture with one triad in it can only say where one of them points. The
    hexagonal child is labelled ``a1, a2, c`` rather than ``a, b, c``: calling
    the hexagonal axes a and b next to a four-index plane label would be a
    quiet contradiction of the notation the label uses.

    ``matrix`` is the placement that carries the crystal into the world frame;
    omitted, the crystal frame is the world frame, which is true of the parent.
    """

    basis = np.asarray(phase.lattice.direct_basis().matrix, dtype=float)
    if matrix is not None:
        basis = np.asarray(matrix, dtype=float) @ basis
    labels = ("a1", "a2", "c") if spec.uses_miller_bravais else ("a", "b", "c")
    return [
        {"label": labels[index], "vector": [float(value) for value in basis[:, index]]}
        for index in range(3)
    ]


def _variant_facts(
    variant: Any,
    *,
    parent_spec: PhaseSpec,
    parent_phase: Any,
    child_spec: PhaseSpec,
    child_phase: Any,
    child_matrix: Any,
    parallelisms: list[dict[str, Any]],
) -> dict[str, Any]:
    """Everything a variant panel states in words, computed once, in Python.

    A panel of the wall is a picture plus a caption, and the caption is the part
    that can be checked: the variant's index, the Euler angles that placed it,
    the angle and axis of its rotation in *both* crystal bases, and the specific
    plane and direction this variant — not the relationship, not variant 1 —
    holds parallel. All of it is derived from the same rotation that placed the
    crystal in the picture, so the caption cannot drift from the geometry.
    """

    rotation = variant.parent_to_child_rotation
    axis = np.asarray(rotation.axis, dtype=float)
    phi1, phi, phi2 = rotation.to_bunge_euler(degrees=True)
    planes = [row for row in parallelisms if row["kind"] == "plane"]
    directions = [row for row in parallelisms if row["kind"] == "direction"]
    return {
        "euler_deg": [float(phi1), float(phi), float(phi2)],
        "rotation": {
            "angle_deg": float(rotation.angle_deg),
            "axis_parent": _axis_in_basis(axis, parent_phase, parent_spec),
            "axis_child": _axis_in_basis(axis, child_phase, child_spec),
        },
        "frames": {
            "parent": _crystal_axes(parent_phase, parent_spec),
            "child": _crystal_axes(child_phase, child_spec, child_matrix),
        },
        "correspondence": {
            "planes": [f"{row['parent']} ∥ {row['child']}" for row in planes],
            "directions": [f"{row['parent']} ∥ {row['child']}" for row in directions],
        },
    }


def _world_extent(points: np.ndarray) -> dict[str, Any]:
    """Centre and radius of a point cloud, for a camera that must frame both crystals."""

    lower = np.min(points, axis=0)
    upper = np.max(points, axis=0)
    centre = 0.5 * (lower + upper)
    radius = float(np.linalg.norm(upper - lower) / 2.0) or 1.0
    return {
        "centre": [float(value) for value in centre],
        "radius": radius,
        "bounds": [[float(v) for v in lower], [float(v) for v in upper]],
    }


_COMPOSITE_PARAMETERS = (
    phase_parameter(
        label="Parent phase",
        help_text="The phase that transforms. The world frame is its crystal frame.",
        builtin=_CANONICAL_PARENT,
    ),
    phase_parameter(
        name="child_phase",
        label="Child phase",
        help_text="The product phase, placed by the variant's rotation.",
        builtin=_CANONICAL_CHILD,
    ),
    ChoiceParameter(
        name="relationship",
        label="Orientation relationship",
        help_text=(
            "Which relationship generates the variants. **Custom** takes the "
            "parallelisms from the boxes below instead of from this list; everything "
            "downstream — the variants, the packets, the boundaries, the composite "
            "pattern — is derived from them exactly as it is for a named relationship."
        ),
        options=_RELATIONSHIPS,
        default=_CANONICAL_RELATIONSHIP,
    ),
    *custom_relationship_parameters(),
    IntegerParameter(
        name="repeats",
        label="Cells along each axis",
        help_text=(
            "How many unit cells of each crystal to build, in every direction. Two crystals "
            "are drawn at once, so this costs roughly twice what the single-crystal viewer does."
        ),
        default=1,
        minimum=1,
        maximum=3,
        group="Extent",
    ),
    BooleanParameter(
        name="hexagonal_prism",
        label="Draw hexagonal phases as the prism",
        help_text=(
            "Draw a hexagonal phase as its **hexagonal prism** — three rhombic cells "
            "about one atomic column — rather than as the single 120-degree rhombus the "
            "lattice is written on. The prism is the figure every textbook draws, and it is "
            "the one in which the sixfold symmetry is visible at all; the rhombus shows a "
            "third of it.\n\n"
            "Overlays follow the cell that is drawn: a basal plane is clipped to the hexagon, "
            "not to the rhombus inside it. Ignored for phases that are not on hexagonal axes, "
            "where there is no prism to draw."
        ),
        default=True,
        group="Extent",
    ),
    ChoiceParameter(
        name="placement",
        label="Placement",
        help_text=(
            "Whether the two crystals share an origin or stand apart. Side by side is the "
            "default here: the overlay is drawn on *both* crystals, so standing them apart "
            "shows one plane twice rather than one plane once inside a thicket of atoms."
        ),
        options=_PLACEMENTS,
        default="side_by_side",
        group="Extent",
    ),
    BooleanParameter(
        name="show_parallel_planes",
        label="Draw the parallel planes",
        help_text=(
            "The variant's own parallel planes, as translucent patches in the world frame. "
            "Under the relationship they coincide exactly, which is the statement being made."
        ),
        default=True,
        group="Overlays",
    ),
    BooleanParameter(
        name="show_parallel_directions",
        label="Draw the parallel directions",
        help_text=(
            "The variant's own parallel directions, drawn as a chord of the plane each one "
            "lies in — which is the claim being made — so the arrow is inside the cell and "
            "visibly in its plane rather than starting at the origin and running past the "
            "crystal."
        ),
        default=True,
        group="Overlays",
    ),
    BooleanParameter(
        name="show_plane_normals",
        label="Draw the plane normals",
        help_text=(
            "An arrow from the centre of each parallel plane, along its normal, exactly one "
            "interplanar spacing long — so it says where the next plane of the family sits "
            "rather than pointing an arbitrary distance. Off by default: the normal is a "
            "second object per plane, and the plane itself is usually the subject."
        ),
        default=False,
        group="Overlays",
    ),
    BooleanParameter(
        name="show_bonds",
        label="Draw bonds",
        help_text=(
            "Bonds are inferred from covalent radii plus a tolerance, not read from a file, "
            "so they aid reading rather than assert chemistry."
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
)


@REGISTRY.operation(
    "variants.composite_scene",
    title="Parent and one variant",
    summary="Parent and product structures in one world frame, with the parallelism drawn on them.",
    help_text=(
        "Builds the two-crystal scene of a single transformation variant: the parent crystal in "
        "the world frame, the child placed by that variant's rotation, and the planes and "
        "directions the relationship holds parallel drawn across both. It is the picture behind "
        "the parallelism statement — instead of reading that (111) of austenite is parallel to "
        "(011) of ferrite, you see one plane through two lattices.\n\n"
        "**The variant matters, and so do its indices.** A relationship is realized by a family "
        "of variants — 24 for Kurdjumov-Sachs, 12 for Nishiyama-Wassermann and Burgers — and "
        "each one holds a *different* member of the parent family parallel. The overlay is "
        "labelled with the chosen variant's own indices, not with variant 1's, because drawing "
        "the nominal pair on variant 17 gives a picture that looks right and is wrong.\n\n"
        "**Everything crossing the wire is already placed.** Both structures come back in "
        "Cartesian angstrom in one world frame, so a viewer applies a camera rotation and "
        "nothing else; no crystallography happens in the browser, and one camera cannot drift "
        "between the two crystals."
    ),
    parameters=(
        *_COMPOSITE_PARAMETERS[:3],
        IntegerParameter(
            name="variant",
            label="Variant",
            help_text=(
                "Which variant to place, numbered as `generate_variants()` orders them. "
                "Variant 1 is the relationship exactly as it is written."
            ),
            default=1,
            minimum=1,
            maximum=24,
        ),
        *_COMPOSITE_PARAMETERS[3:],
    ),
    returns=(
        "Both placed scenes under `data.parent.scene` and `data.child.scene`, the world-frame "
        "overlays under `data.primitives`, and the variant's rotation under `data.variant`; "
        "the parallelisms it realizes as the table."
    ),
    panel="variants",
    citations=(_CITATION_MORITO,),
    tags=(
        "variant",
        "composite",
        "3D",
        "viewer",
        "orientation relationship",
        "OR",
        "parallel plane",
        "martensite",
    ),
)
def _variant_composite_scene(request: dict[str, Any]) -> dict[str, Any]:
    from pytex.plotting.primitives import Transform3D
    from pytex.plotting.scene3d import WorldScene3D

    parent_spec, parent_phase, child_spec, child_phase, relationship = _composite_relationship(
        request
    )
    variants = _resolved_variants(relationship)
    variant = _variant_at(relationship, int(request["variant"]))
    repeats = int(request["repeats"])
    build_kwargs: dict[str, Any] = {
        "show_bonds": bool(request["show_bonds"]),
        "show_unit_cells": bool(request["show_unit_cells"]),
        "hexagonal_prism": bool(request.get("hexagonal_prism", True)),
    }

    # The translation is measured from the two unplaced scenes, so a
    # side-by-side offset does not depend on which variant is showing and the
    # crystals do not jump as the user steps through the family.
    from pytex.plotting.crystal3d import build_crystal_scene

    parent_reference = build_crystal_scene(parent_phase, repeats=(repeats,) * 3, **build_kwargs)
    child_reference = build_crystal_scene(child_phase, repeats=(repeats,) * 3, **build_kwargs)
    translation = _child_translation(str(request["placement"]), parent_reference, child_reference)

    world = WorldScene3D.from_orientation_relationship(
        relationship,
        variant=variant,
        repeats=(repeats,) * 3,
        child_translation=translation,
        show_parallel_planes=bool(request["show_parallel_planes"]),
        show_parallel_directions=bool(request["show_parallel_directions"]),
        show_plane_normals=bool(request["show_plane_normals"]),
        hexagonal_prism=bool(request["hexagonal_prism"]),
        parent_build_kwargs=build_kwargs,
        child_build_kwargs=build_kwargs,
    )
    parent_placed, child_placed = world.placed_scenes()
    parent_payload = scene_payload(parent_placed, spec=parent_spec)
    child_payload = scene_payload(child_placed, spec=child_spec)
    bounds = np.asarray(world.bounds(), dtype=float)
    extent = _world_extent(bounds)

    rows = _parallelism_rows(variant, parent_spec=parent_spec, child_spec=child_spec)
    child_transform: Transform3D = world.crystals[1].transform
    misorientation = relationship.misorientation()

    result = AppResult(
        title=f"{parent_spec.name} and {child_spec.name}: variant {variant.variant_index}",
        summary=(
            f"Variant {variant.variant_index} of {len(variants)} under "
            f"{relationship_name(str(request['relationship']))}: "
            f"{len(parent_payload['atoms'])} parent atoms and "
            f"{len(child_payload['atoms'])} child atoms in one world frame, with "
            f"{len(rows)} parallelism(s) drawn across both. Both structures are already placed, "
            "in Cartesian angstrom in the parent crystal frame, so one camera drives them both. "
            "The overlay carries this variant's own indices, which are not variant 1's."
        ),
        table=ResultTable(
            columns=(
                Column("kind", "Kind", help_text="Whether the pair is a plane or a direction."),
                Column("parent", f"{parent_spec.name}"),
                Column("child", f"{child_spec.name}"),
            ),
            rows=tuple(
                {"kind": row["kind"], "parent": row["parent"], "child": row["child"]}
                for row in rows
            ),
            caption=(
                f"What variant {variant.variant_index} holds parallel. These are the variant's "
                "own symmetry images of the defining pair, not the relationship's nominal pair."
            ),
        ),
        data={
            "world": extent,
            "parent": {"label": parent_spec.name, "scene": parent_payload},
            "child": {"label": child_spec.name, "scene": child_payload},
            "primitives": _primitive_payload(world.primitives, rows),
            "parallelisms": rows,
            "variant": {
                "index": int(variant.variant_index),
                "count": len(variants),
                "child_matrix": [[float(value) for value in row] for row in child_transform.matrix],
                "translation": [float(value) for value in translation],
                "parent_to_child_matrix": [
                    [float(value) for value in row]
                    for row in variant.parent_to_child_rotation.as_matrix()
                ],
                **_variant_facts(
                    variant,
                    parent_spec=parent_spec,
                    parent_phase=parent_phase,
                    child_spec=child_spec,
                    child_phase=child_phase,
                    child_matrix=child_transform.matrix,
                    parallelisms=rows,
                ),
            },
            "relationship": {
                "name": relationship_name(str(request["relationship"])),
                "angle_deg": float(misorientation.angle_deg),
                "parent": parent_spec.name,
                "child": child_spec.name,
                "disorientation_deg": float(misorientation.angle_deg),
                "parent_frame_labels": [
                    axis["label"] for axis in _crystal_axes(parent_phase, parent_spec)
                ],
                "child_frame_labels": [
                    axis["label"] for axis in _crystal_axes(child_phase, child_spec)
                ],
            },
        },
        inputs={
            "phase": parent_spec.to_json(),
            "child_phase": child_spec.to_json(),
            "relationship": request["relationship"],
            "variant": int(variant.variant_index),
            "repeats": repeats,
            "placement": request["placement"],
            "show_parallel_planes": bool(request["show_parallel_planes"]),
            "show_parallel_directions": bool(request["show_parallel_directions"]),
            "show_plane_normals": bool(request["show_plane_normals"]),
            "hexagonal_prism": bool(request["hexagonal_prism"]),
            "show_bonds": bool(request["show_bonds"]),
            "show_unit_cells": bool(request["show_unit_cells"]),
        },
        citations=(_CITATION_MORITO,),
    )
    return result.to_json()


@REGISTRY.operation(
    "variants.contact_sheet",
    title="Parent and every variant",
    summary=(
        "The parent, and every variant beside it, at one locked camera: a placement matrix, "
        "a parallelism, both crystal frames and the rotation in both bases, per variant."
    ),
    help_text=(
        "The wall behind the one-up viewer: the same two structures, and the placement of the "
        "child for every variant of the relationship. Seeing twelve panels of one parent with "
        "twelve differently oriented children is what makes 'twelve variants' mean "
        "something.\n\n"
        "**Each panel is a pair, not a thumbnail.** The parent stands in every panel beside its "
        "variant, and the plane and direction the relationship holds parallel are drawn on "
        "*both* crystals — which is exact rather than decorative, since a parallel object is "
        "unchanged by the translation that separates them. Both crystal frames are drawn too, "
        "each in its own phase's notation, because a single triad in a two-crystal figure will "
        "be read as belonging to whichever crystal the reader is looking at.\n\n"
        "**Every panel carries its own arithmetic.** The variant's Euler angles, with the "
        "parent at zero; the angle and axis of its rotation, named against the parent basis "
        "*and* the child basis with the residual of each label; and the specific plane and "
        "direction that variant holds parallel. The symmetry-reduced disorientation is stated "
        "once for the whole wall, because it is the same for every variant and repeating it "
        "per panel would suggest otherwise.\n\n"
        "**Two scenes, N matrices.** The structures are sent once, each in its own crystal "
        "frame, together with one 3x3 placement matrix per variant. Sending 24 fully placed "
        "copies of both crystals would be tens of megabytes for information a matrix multiply "
        "reproduces exactly. Every matrix is computed here in Python; applying one is the same "
        "arithmetic the camera already does, so no crystallography moves into the browser.\n\n"
        "**Each panel carries its own parallelism.** Every variant holds a different member of "
        "the parent family parallel, and its row says which. Variants sharing that member form "
        "a packet — 4 packets of 6 under Kurdjumov-Sachs, 6 of 2 under Burgers — which is the "
        "structure a lath martensite micrograph shows as a block."
    ),
    parameters=(
        *_COMPOSITE_PARAMETERS,
        IndicesParameter(
            name="packet_plane",
            label="Parent plane defining packets",
            help_text=(
                "The parent family whose members the variants are grouped by. Use the family "
                "the relationship is built on: (110) for Burgers, (111) for the fcc-to-bcc "
                "relationships."
            ),
            default=_CANONICAL_PACKET_PLANE,
            advanced=True,
        ),
    ),
    returns=(
        "The two structures under `data.parent.scene` and `data.child.scene`, each in its own "
        "crystal frame, and one entry per variant under `data.variants` carrying its placement "
        "matrix, its overlays and its packet; the same variants as the table."
    ),
    panel="variants",
    citations=(_CITATION_MORITO,),
    tags=(
        "variant",
        "contact sheet",
        "composite",
        "3D",
        "orientation relationship",
        "OR",
        "packet",
        "martensite",
    ),
)
def _variant_contact_sheet(request: dict[str, Any]) -> dict[str, Any]:
    from pytex.plotting.crystal3d import build_crystal_scene
    from pytex.plotting.scene3d import WorldScene3D

    parent_spec, parent_phase, child_spec, child_phase, relationship = _composite_relationship(
        request
    )
    variants = _resolved_variants(relationship)
    repeats = int(request["repeats"])
    build_kwargs: dict[str, Any] = {
        "show_bonds": bool(request["show_bonds"]),
        "show_unit_cells": bool(request["show_unit_cells"]),
        "hexagonal_prism": bool(request.get("hexagonal_prism", True)),
    }
    parent_scene = build_crystal_scene(parent_phase, repeats=(repeats,) * 3, **build_kwargs)
    child_scene = build_crystal_scene(child_phase, repeats=(repeats,) * 3, **build_kwargs)
    translation = _child_translation(str(request["placement"]), parent_scene, child_scene)
    packets = _packet_labels(
        relationship, parent_spec, tuple(int(v) for v in request["packet_plane"])
    )

    entries: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    cloud = [np.asarray(parent_scene.bounds(), dtype=float)]
    # All eight corners of the child box, not the two of its bounds array: a
    # rotated box is not bounded by the images of its min and max corners, so
    # taking only those would frame the sheet too tightly and clip variants.
    child_bounds = np.asarray(child_scene.bounds(), dtype=float)
    child_corners = np.array(
        [
            [child_bounds[i, 0], child_bounds[j, 1], child_bounds[k, 2]]
            for i in (0, 1)
            for j in (0, 1)
            for k in (0, 1)
        ],
        dtype=float,
    )
    for variant, packet in zip(variants, packets, strict=True):
        world = WorldScene3D.from_orientation_relationship(
            relationship,
            variant=variant,
            repeats=(repeats,) * 3,
            child_translation=translation,
            show_parallel_planes=bool(request["show_parallel_planes"]),
            show_parallel_directions=bool(request["show_parallel_directions"]),
            show_plane_normals=bool(request["show_plane_normals"]),
            hexagonal_prism=bool(request["hexagonal_prism"]),
            parent_build_kwargs=build_kwargs,
            child_build_kwargs=build_kwargs,
        )
        matrix = np.asarray(world.crystals[1].transform.matrix, dtype=float)
        parallelisms = _parallelism_rows(variant, parent_spec=parent_spec, child_spec=child_spec)
        entries.append(
            {
                "index": int(variant.variant_index),
                "packet": int(packet) + 1,
                "child_matrix": [[float(value) for value in row] for row in matrix],
                "translation": [float(value) for value in translation],
                "primitives": _primitive_payload(world.primitives, parallelisms),
                "parallelisms": parallelisms,
                **_variant_facts(
                    variant,
                    parent_spec=parent_spec,
                    parent_phase=parent_phase,
                    child_spec=child_spec,
                    child_phase=child_phase,
                    child_matrix=matrix,
                    parallelisms=parallelisms,
                ),
            }
        )
        plane_pairs = [row for row in parallelisms if row["kind"] == "plane"]
        direction_pairs = [row for row in parallelisms if row["kind"] == "direction"]
        rows.append(
            {
                "variant": int(variant.variant_index),
                "packet": int(packet) + 1,
                "planes": " ; ".join(f"{row['parent']} || {row['child']}" for row in plane_pairs),
                "directions": " ; ".join(
                    f"{row['parent']} || {row['child']}" for row in direction_pairs
                ),
            }
        )
        cloud.append((matrix @ child_corners.T).T + np.asarray(translation, dtype=float))

    extent = _world_extent(np.vstack(cloud))
    packet_count = len({entry["packet"] for entry in entries})
    result = AppResult(
        title=(
            f"{parent_spec.name} to {child_spec.name}: all "
            f"{len(variants)} {relationship_name(str(request['relationship']))} variants"
        ),
        summary=(
            f"{len(variants)} variants in {packet_count} packets. Both structures are sent once "
            f"({len(parent_scene.atoms)} parent atoms, {len(child_scene.atoms)} child atoms) in "
            "their own crystal frames, with one 3x3 placement matrix per variant; applying a "
            "matrix is the same arithmetic the camera does, so no crystallography moves into "
            "the viewer. Each variant carries its own parallel plane and direction, which are "
            "not the same indices from panel to panel."
        ),
        table=ResultTable(
            columns=(
                Column("variant", "Variant", numeric=True),
                Column(
                    "packet",
                    "Packet",
                    numeric=True,
                    help_text=(
                        "Variants sharing the parent plane they carry into exact parallelism."
                    ),
                ),
                Column("planes", "Parallel planes"),
                Column("directions", "Parallel directions"),
            ),
            rows=tuple(rows),
            caption=(
                "One row per variant. The indices are that variant's own symmetry images of the "
                "defining pair, which is why they differ down the column."
            ),
        ),
        data={
            "world": extent,
            "parent": {
                "label": parent_spec.name,
                "scene": scene_payload(parent_scene, spec=parent_spec),
            },
            "child": {
                "label": child_spec.name,
                "scene": scene_payload(child_scene, spec=child_spec),
            },
            "variants": entries,
            "variant_count": len(variants),
            "packet_count": packet_count,
            "frames": "own_crystal_frame",
            "relationship": {
                "name": relationship_name(str(request["relationship"])),
                "parent": parent_spec.name,
                "child": child_spec.name,
                # The symmetry-reduced angle is a property of the relationship,
                # not of a variant: every variant is the same disorientation.
                # It sits here, once, rather than being repeated on twelve
                # panels as if the panels disagreed about it.
                "disorientation_deg": float(relationship.misorientation().angle_deg),
                "parent_frame_labels": [
                    axis["label"] for axis in _crystal_axes(parent_phase, parent_spec)
                ],
                "child_frame_labels": [
                    axis["label"] for axis in _crystal_axes(child_phase, child_spec)
                ],
            },
        },
        inputs={
            "phase": parent_spec.to_json(),
            "child_phase": child_spec.to_json(),
            "relationship": request["relationship"],
            "repeats": repeats,
            "placement": request["placement"],
            "packet_plane": [int(v) for v in request["packet_plane"]],
            "show_parallel_planes": bool(request["show_parallel_planes"]),
            "show_parallel_directions": bool(request["show_parallel_directions"]),
            "show_plane_normals": bool(request["show_plane_normals"]),
            "hexagonal_prism": bool(request["hexagonal_prism"]),
            "show_bonds": bool(request["show_bonds"]),
            "show_unit_cells": bool(request["show_unit_cells"]),
        },
        citations=(_CITATION_MORITO,),
    )
    return result.to_json()
