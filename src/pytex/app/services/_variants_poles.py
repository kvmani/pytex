"""The panel's defaults and citations, the variant pole figure and the intervariant spectrum.

Registers ``variants.pole_figure`` and ``variants.intervariant_misorientations``.
Private part of :mod:`pytex.app.services.variants`, which imports it.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from pytex.app.errors import InvalidInputError
from pytex.app.phases import PhaseSpec, phase_from_request
from pytex.app.registry import (
    REGISTRY,
    BooleanParameter,
    ChoiceParameter,
    IndicesParameter,
)
from pytex.app.results import AppResult, Column, ResultTable
from pytex.app.services.calculator import (
    _RELATIONSHIPS,
    custom_relationship_parameters,
    direction_label,
    phase_parameter,
    plane_label,
    relationship_name,
    resolve_relationship,
)
from pytex.core._angles import (
    acute_angle_between_unit_vectors_rad,
)

#: The canonical case, used as the default everywhere in this panel.
#:
#: Burgers bcc-to-hcp in zirconium, rather than an fcc-to-bcc martensite. Three
#: reasons, and the third is the one that matters for the pictures:
#:
#: - It is the transformation zirconium alloys are made and used through, so the
#:   default answers a question somebody has.
#: - Its two phases have *different* crystal systems, so every surface that
#:   silently assumed cubic-to-cubic is exercised by the default rather than by
#:   an example nobody runs: four-index Miller-Bravais labels, a hexagonal
#:   child frame, and a packet family that is not {111}.
#: - Twelve variants in six packets of two fit on one screen at a size where
#:   the planes drawn on them can actually be seen; twenty-four cannot.
_CANONICAL_PARENT = "zr_bcc_beta"


_CANONICAL_CHILD = "zr_hcp"


_CANONICAL_RELATIONSHIP = "burgers"


#: The parent family Burgers is built on: {110}_bcc, which carries the packets.
_CANONICAL_PACKET_PLANE = (1, 1, 0)


#: The child plane the canonical case is read on: the basal plane, as (0001).
_CANONICAL_CHILD_POLE = (0, 0, 1)


#: The pair this one sub-tool opens on, which is *not* the panel's canonical
#: Burgers pair.
#:
#: The shared parallelism defaults from `custom_relationship_parameters` are the
#: Kurdjumov-Sachs statement, so pairing them with austenite and ferrite means
#: the untouched form reproduces a relationship whose answer is published: 24
#: variants in 4 packets of 6, and the ten Morito disorientations. A default
#: whose correctness the user can check is worth more here than agreement with
#: the sibling views, because this is the tool whose whole premise is that a
#: statement typed in by hand gets the treatment a catalogued one gets.
_STATED_PARENT = "austenite_fcc"


_STATED_CHILD = "fe_bcc"


_STATED_PACKET_PLANE = (1, 1, 1)


#: Heading for the two controls that shape the *report* rather than the
#: relationship. They are grouped so that they render after the parallelisms:
#: the control panel lays ungrouped fields out first and groups after, and the
#: statement being made is what a reader of this panel should meet before the
#: choices about how to present its consequences.
_REPORTING_GROUP = "Grouping and report"


_CITATION_MORITO = (
    "Morito, Tanaka, Konishi, Furuhara & Maki, Acta Mater. 51 (2003) 1789 "
    "(packet and block structure of lath martensite)."
)


_CITATION_BUNGE = "Bunge, Texture Analysis in Materials Science (1982), chapter 2."


_CITATION_RANDLE = (
    "Randle & Engler, Introduction to Texture Analysis, 2nd ed., chapter 2 (projections)."
)


#: Columns of the pole table, shared by the hover card and every export.
_POLE_COLUMNS: tuple[Column, ...] = (
    Column("variant", "Variant", numeric=True, help_text="Index in `generate_variants()` order."),
    Column(
        "packet",
        "Packet",
        numeric=True,
        help_text=(
            "Variants sharing the parent plane they carry into exact parallelism. Under "
            "Kurdjumov-Sachs and the {111} family this is the packet of lath martensite."
        ),
    ),
    Column("pole", "Child plane", help_text="The family member of the plotted child plane."),
    Column(
        "x",
        "x",
        numeric=True,
        digits=5,
        help_text="Projected coordinate in the unit disc, in the parent frame.",
    ),
    Column("y", "y", numeric=True, digits=5),
    Column(
        "polar_deg",
        "Polar angle",
        units="°",
        numeric=True,
        digits=3,
        help_text="Angle from the projection pole (the parent z axis). 0° is the centre.",
    ),
    Column(
        "azimuth_deg",
        "Azimuth",
        units="°",
        numeric=True,
        digits=3,
        help_text="Angle around the projection, measured from the parent x axis.",
    ),
)


#: Columns of the intervariant misorientation table.
_PAIR_COLUMNS: tuple[Column, ...] = (
    Column("variant_a", "Variant A", numeric=True),
    Column("variant_b", "Variant B", numeric=True),
    Column(
        "angle_deg",
        "Disorientation",
        units="°",
        numeric=True,
        digits=4,
        help_text="Minimal angle over the child point group, which is what EBSD reports.",
    ),
    Column(
        "axis",
        "Axis",
        help_text=(
            "The nearest low-index direction of the child crystal to the rotation axis of the "
            "minimal representative. These axes are not all rational, so the deviation column "
            "beside it says how far the label is from the exact axis."
        ),
    ),
    Column(
        "axis_deviation_deg",
        "Axis deviation",
        units="°",
        numeric=True,
        digits=3,
        help_text="How far the exact axis lies from the low-index label. 0 means it is exact.",
    ),
    Column(
        "axis_x",
        "Axis x",
        numeric=True,
        digits=5,
        help_text="The exact axis, in Cartesian child-crystal components, for re-plotting.",
    ),
    Column("axis_y", "Axis y", numeric=True, digits=5),
    Column("axis_z", "Axis z", numeric=True, digits=5),
    Column(
        "same_packet",
        "Same packet",
        help_text="Whether the two variants share a parent habit plane.",
    ),
)


#: Packet colours, as hex, matching `PACKET_COLORS` in `js/panels/variants.js`.
#:
#: The two lists are the same colours in two languages, which is a duplication
#: worth naming: the browser cannot read a Python constant and matplotlib cannot
#: read a CSS one. `test_app_variants.py` compares them, so a change to either
#: without the other is a test failure rather than a figure that quietly stops
#: matching the screen it was published from.
_PACKET_COLORS: tuple[str, ...] = (
    "#2c7fdd",
    "#e87917",
    "#259d71",
    "#ce3b98",
    "#8c56d2",
    "#b8a41e",
)


#: The parent's own poles: achromatic, because they are the reference.
_PARENT_COLOR = "#333333"


def _unit_from_angles(polar_deg: float, azimuth_deg: float) -> list[float]:
    """Rebuild a unit vector from the polar and azimuthal angles in a pole row.

    The figure is drawn from the table rather than from the vectors that
    produced it, so that the published figure and the exported numbers are the
    same numbers. The round trip is exact to floating point: the table stores
    the angles of the folded vector, and the projection depends on nothing else.
    """

    polar = math.radians(polar_deg)
    azimuth = math.radians(azimuth_deg)
    return [
        math.sin(polar) * math.cos(azimuth),
        math.sin(polar) * math.sin(azimuth),
        math.cos(polar),
    ]


#: Largest |u|, |v| or |w| considered when naming a disorientation axis.
#:
#: Eight rather than six because the martensite intervariant axes are quoted in
#: the literature up to ⟨5 5 7⟩ (Morito et al., Table 2), and a limit of six
#: cannot reach them: it labelled the 14.88° pair as ⟨2 5 0⟩ nearly four degrees
#: away, which is a label worse than none. Beyond eight an axis is irrational
#: for practical purposes, and the deviation column says so rather than the
#: label growing longer.
_AXIS_MAX_INDEX = 8


def _canonical_sign(triple: tuple[int, int, int]) -> tuple[int, int, int]:
    """Return the representative of an axis with its first nonzero index positive.

    A rotation axis is a line, not a ray: [1 -1 1] and [-1 1 -1] name the same
    axis, and the sign that comes out of a symmetry reduction is arbitrary.
    Without this the same physical axis appears under two labels in one table,
    and the reader is left to work out that they are the same thing.
    """

    for value in triple:
        if value != 0:
            return triple if value > 0 else (-triple[0], -triple[1], -triple[2])
    return triple


def _nearest_axis(axis_cartesian: np.ndarray, phase: Any, spec: PhaseSpec) -> tuple[str, float]:
    """Name the nearest low-index lattice direction to a Cartesian axis.

    A disorientation axis comes out of the symmetry reduction as three Cartesian
    components, and three decimals is not how anyone quotes one: the interesting
    fact about the 60° Kurdjumov-Sachs pairs is that they are about ⟨111⟩, and
    ``+0.577 +0.577 +0.577`` is that fact in a form that has to be decoded.

    The residual is returned with the label rather than hidden, because these
    axes are *not* all rational — an orientation relationship carrying a
    rational parent axis produces irrational child axes in general — and a
    label with no error attached would silently claim otherwise.

    Returns the label and the angular residual in degrees. An axis further than
    a few degrees from every candidate is reported as irrational by the caller.
    """

    from itertools import product
    from math import gcd

    # Columns of `matrix` are the Cartesian images of a, b, c, so `matrix @ uvw`
    # is the Cartesian vector of the direction [uvw].
    basis = np.asarray(phase.lattice.direct_basis().matrix, dtype=float)
    target = np.asarray(axis_cartesian, dtype=float)
    norm = float(np.linalg.norm(target))
    if norm < 1e-12:
        return "—", 180.0
    target = target / norm

    # Candidate triples, primitive and sign-canonical: an axis and its reverse
    # describe the same rotation axis once the angle's sign is fixed, and a
    # non-primitive triple names the same direction as its reduced form.
    candidates: list[tuple[int, int, int]] = []
    span = range(-_AXIS_MAX_INDEX, _AXIS_MAX_INDEX + 1)
    for triple in product(span, span, span):
        if triple == (0, 0, 0):
            continue
        if gcd(gcd(abs(triple[0]), abs(triple[1])), abs(triple[2])) != 1:
            continue
        candidates.append(triple)

    images = np.asarray(candidates, dtype=float) @ basis.T
    units = images / np.linalg.norm(images, axis=1)[:, None]
    cosines = units @ target
    best = int(np.argmax(np.abs(cosines)))
    residual = float(np.degrees(acute_angle_between_unit_vectors_rad(units[best], target)))
    return direction_label(_canonical_sign(candidates[best]), spec=spec), residual


def _packet_labels(relationship: Any, parent_spec: PhaseSpec, indices: tuple[int, ...]) -> Any:
    """Group the variants by the parent plane each carries into parallelism.

    Raises an :class:`InvalidInputError` naming the packet-plane field rather
    than letting a library ``ValueError`` reach the user as an internal message:
    choosing a plane that is not the relationship's defining family is an easy
    and reasonable thing for a user to try.
    """

    from pytex.core.lattice import CrystalPlane, MillerIndex
    from pytex.core.transformation import variant_close_packed_groups

    parent_phase = relationship.parent_phase
    plane = CrystalPlane(
        MillerIndex(np.asarray(indices, dtype=int), phase=parent_phase),
        phase=parent_phase,
    )
    try:
        return variant_close_packed_groups(relationship, plane)
    except (ValueError, TypeError) as error:
        raise InvalidInputError(
            f"Variants cannot be grouped by {plane_label(indices, spec=parent_spec)} of "
            f"{parent_spec.name}: {error}",
            field="packet_plane",
            hint=(
                "Use the family the relationship is defined on: {111} for the fcc-to-bcc "
                "relationships, {110} for Burgers."
            ),
        ) from error


def _project(normals: np.ndarray, method: str) -> np.ndarray:
    """Project unit normals onto the unit disc, whichever projection is asked for.

    :func:`pytex.texture.projections.project_directions` returns each projection
    in its own natural radius: the stereographic net reaches 1 at the equator,
    the equal-area net reaches √2. Both are correct and the difference is
    invisible until something draws them in the same circle — at which point the
    equal-area figure spills over the rim by 41%.

    Dividing by the equatorial radius makes the rim mean "90° from the
    projection axis" in both, which is what a reader assumes and what makes the
    exported x and y comparable between the two. It changes no angle and no
    relative spacing: it is a choice of unit, fixed here so that the panel, the
    CSV and any figure built from the same rows cannot disagree about it.
    """

    from pytex.texture.projections import project_directions

    projected = np.asarray(project_directions(normals, method=method), dtype=float)
    equatorial_radius = math.sqrt(2.0) if method == "equal_area" else 1.0
    return projected / equatorial_radius


def _child_family(child_phase: Any, indices: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Return the symmetry family of a child plane, as indices and unit normals.

    Both are needed and they must correspond row for row: the normals are what
    is projected, the indices are what the hover card and the CSV name.
    """

    from pytex.core.miller import MillerPlaneSet

    single = MillerPlaneSet.from_hkl(np.asarray([indices], dtype=int), phase=child_phase)
    members, mask = single.symmetry_equivalent_indices()
    valid = np.asarray(members[0])[np.asarray(mask[0], dtype=bool)]
    if valid.size == 0:
        raise InvalidInputError(
            "That plane has no symmetry family; check the indices.", field="pole"
        )
    family = MillerPlaneSet.from_hkl(np.asarray(valid, dtype=int), phase=child_phase)
    normals = np.asarray(family.normals_cartesian(), dtype=float)
    return np.asarray(valid, dtype=int), normals


@REGISTRY.operation(
    "variants.pole_figure",
    title="Variant pole figure",
    summary="Where the child poles of every transformation variant land, in the parent frame.",
    help_text=(
        "Plots the chosen child plane family of every transformation variant, projected into "
        "the parent crystal frame. This is the figure that makes a variant set legible: one "
        "parent grain under Kurdjumov-Sachs produces 24 child orientations, and asking where "
        "each one puts its {100} is the question a measured pole figure of that grain answers "
        "too, so the two are directly comparable.\n\n"
        "**Colour by packet to see the structure.** The 24 Kurdjumov-Sachs variants fall into 4 "
        "groups of 6, one per member of the parent {111} family, because each variant carries "
        "exactly one {111} into exact parallelism with a child {110}. That group is the *packet* "
        "of lath martensite, and it is what a micrograph shows as a block of parallel laths. "
        "Burgers gives 6 groups of 2 on the parent {110} family instead.\n\n"
        "**Reading the projection.** The centre of the disc is the parent z axis and the rim is "
        "the equator; poles in the lower hemisphere are folded up, which is standard for a plane "
        "normal because a plane and its opposite normal are the same plane. Equal-area is the "
        "projection to use when density matters, because it does not concentrate area toward the "
        "rim; stereographic is the one that preserves angles, and is what a Wulff net measures.\n\n"
        "**What this does not claim.** Every variant is drawn with equal weight. A real "
        "microstructure shows variant *selection* — some variants far more often than others — "
        "and that is a property of the transformation conditions, not of the crystallography. "
        "This figure is the no-selection baseline a selection argument is measured against."
    ),
    parameters=(
        phase_parameter(
            label="Parent phase",
            help_text="The phase that transforms, and the frame the figure is drawn in.",
            builtin=_CANONICAL_PARENT,
        ),
        phase_parameter(
            name="child_phase",
            label="Child phase",
            help_text="The product phase — ferrite or martensite, or alpha for Burgers.",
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
        IndicesParameter(
            name="pole",
            label="Child plane to plot",
            help_text=(
                "The child plane whose symmetry family is projected. The basal plane (0001) is "
                "the usual choice for a hexagonal product — one pole per variant, so twelve "
                "variants stay readable — and (100) the usual choice for a cubic one."
            ),
            default=_CANONICAL_CHILD_POLE,
        ),
        IndicesParameter(
            name="packet_plane",
            label="Parent plane defining packets",
            help_text=(
                "The parent family whose members the variants are grouped by. Use the family "
                "the relationship is built on: (110) for Burgers, (111) for the fcc-to-bcc "
                "relationships."
            ),
            default=_CANONICAL_PACKET_PLANE,
        ),
        ChoiceParameter(
            name="projection",
            label="Projection",
            help_text="How the sphere is flattened onto the disc.",
            options=(
                (
                    "stereographic",
                    "Stereographic",
                    "Preserves angles; what a Wulff net measures.",
                ),
                (
                    "equal_area",
                    "Equal area (Schmidt)",
                    "Preserves area; use when pole density is the point.",
                ),
            ),
            default="stereographic",
        ),
        BooleanParameter(
            name="include_parent",
            label="Include the parent's own poles",
            help_text=(
                "Draws the same indices in the parent crystal, unrotated. It gives the figure a "
                "reference frame: the parent poles are where a pole would sit with no "
                "transformation at all."
            ),
            default=True,
        ),
    ),
    returns="One row per plotted pole; per-variant and per-packet summaries under `data`.",
    panel="variants",
    citations=(_CITATION_MORITO, _CITATION_RANDLE, _CITATION_BUNGE),
    tags=(
        "variant",
        "pole figure",
        "packet",
        "martensite",
        "orientation relationship",
        "OR",
        "stereographic",
        "projection",
    ),
)
def _variant_pole_figure(request: dict[str, Any]) -> dict[str, Any]:
    parent_spec, parent_phase = phase_from_request(request["phase"])
    child_spec, child_phase = phase_from_request(request["child_phase"])
    name = str(request["relationship"])
    relationship = resolve_relationship(request, parent_phase, child_phase, name=name)
    variants = relationship.generate_variants()
    packets = _packet_labels(relationship, parent_spec, tuple(request["packet_plane"]))
    method = str(request["projection"])

    pole_indices, pole_normals = _child_family(child_phase, tuple(request["pole"]))

    # Every variant contributes the whole family at once. `parent_to_child`
    # carries a parent vector into the child frame, so its transpose is what
    # brings a child pole back into the parent frame the figure is drawn in.
    matrices = np.stack(
        [variant.parent_to_child_rotation.as_matrix() for variant in variants], axis=0
    )
    in_parent = np.einsum("vji,pj->vpi", matrices, pole_normals, optimize=True)

    flat = in_parent.reshape(-1, 3)
    projected = _project(flat, method)
    # `project_directions` folds to the upper hemisphere before projecting, and
    # the polar angle must be read from the folded vector, not the original, or
    # a pole at 175° would be reported as such while being drawn at 5°.
    folded = np.where(flat[:, 2:3] < 0.0, -flat, flat)
    polar_deg = np.degrees(np.arccos(np.clip(folded[:, 2], -1.0, 1.0)))
    azimuth_deg = np.degrees(np.arctan2(folded[:, 1], folded[:, 0])) % 360.0

    rows: list[dict[str, Any]] = []
    position = 0
    for variant_position, variant in enumerate(variants):
        for member in pole_indices:
            rows.append(
                {
                    "variant": int(variant.variant_index),
                    "packet": int(packets[variant_position]) + 1,
                    "pole": plane_label(tuple(int(value) for value in member), spec=child_spec),
                    "x": float(projected[position, 0]),
                    "y": float(projected[position, 1]),
                    "polar_deg": float(polar_deg[position]),
                    "azimuth_deg": float(azimuth_deg[position]),
                }
            )
            position += 1

    parent_rows: list[dict[str, Any]] = []
    if bool(request["include_parent"]):
        parent_indices, parent_normals = _child_family(parent_phase, tuple(request["pole"]))
        parent_projected = _project(parent_normals, method)
        parent_folded = np.where(parent_normals[:, 2:3] < 0.0, -parent_normals, parent_normals)
        for member, point, vector in zip(
            parent_indices, parent_projected, parent_folded, strict=True
        ):
            parent_rows.append(
                {
                    "variant": 0,
                    "packet": 0,
                    "pole": plane_label(tuple(int(value) for value in member), spec=parent_spec),
                    "x": float(point[0]),
                    "y": float(point[1]),
                    "polar_deg": float(np.degrees(np.arccos(np.clip(vector[2], -1.0, 1.0)))),
                    "azimuth_deg": float(np.degrees(np.arctan2(vector[1], vector[0])) % 360.0),
                }
            )

    packet_sizes: dict[int, int] = {}
    for label in packets:
        packet_sizes[int(label) + 1] = packet_sizes.get(int(label) + 1, 0) + 1
    # Uneven packets mean the chosen parent family is not the one this
    # relationship is built on — grouping Pitsch, which is defined on {100}, by
    # {111} gives 4/3/4/1 rather than four equal groups. The grouping is still
    # computed, because it is a real property of a real question; but a figure
    # whose colours mean nothing is worse than one that says so.
    uneven = len(set(packet_sizes.values())) > 1
    variant_rows = [
        {
            "variant": int(variant.variant_index),
            "packet": int(packets[position]) + 1,
            "angle_deg": float(variant.parent_to_child_rotation.angle_deg),
        }
        for position, variant in enumerate(variants)
    ]

    display = relationship_name(name)
    pole_text = plane_label(tuple(int(v) for v in request["pole"]), spec=child_spec)
    packet_text = plane_label(tuple(int(v) for v in request["packet_plane"]), spec=parent_spec)
    packet_count = len(packet_sizes)
    sizes = sorted(set(packet_sizes.values()))
    size_text = f"{sizes[0]}" if len(sizes) == 1 else "/".join(str(value) for value in sizes)
    result = AppResult(
        title=f"{display} variant pole figure: {pole_text} of {child_spec.name}",
        summary=(
            f"{len(variants)} variants of {child_spec.name} in {parent_spec.name}, each "
            f"contributing its {len(pole_indices)}-member {pole_text} family, so "
            f"{len(rows)} poles on a "
            f"{'stereographic' if method == 'stereographic' else 'equal-area'} projection. "
            f"Grouping by {packet_text} of the parent gives {packet_count} packets of "
            f"{size_text} variants."
        ),
        table=ResultTable(
            columns=_POLE_COLUMNS,
            rows=tuple(rows + parent_rows),
            caption=(
                f"{pole_text} poles of every {display} variant, projected into the "
                f"{parent_spec.name} frame."
            ),
        ),
        data={
            "poles": rows,
            "parent_poles": parent_rows,
            "variants": variant_rows,
            "packet_sizes": packet_sizes,
            "packet_count": packet_count,
            "variant_count": len(variants),
            "family_size": len(pole_indices),
            "projection": method,
            "pole_label": pole_text,
            "packet_plane_label": packet_text,
            "columns": [column.to_json() for column in _POLE_COLUMNS],
        },
        inputs={
            "phase": parent_spec.to_json(),
            "child_phase": child_spec.to_json(),
            "relationship": name,
            "pole": [int(value) for value in request["pole"]],
            "packet_plane": [int(value) for value in request["packet_plane"]],
            "projection": method,
            "include_parent": bool(request["include_parent"]),
        },
        notes=(
            (
                f"The packets are uneven ({size_text} variants), which means "
                f"{packet_text} is not the family the {display} relationship is built on. The "
                "grouping is still the nearest-parallel parent plane of each variant, but it "
                "does not carry the packet meaning it does for the defining family."
            )
            if uneven
            else (
                f"Every packet holds {size_text} variants, as it must when the grouping plane "
                "is the family the relationship is defined on."
            ),
            "Every variant is drawn with equal weight. A real microstructure shows variant "
            "selection, which is a property of the transformation conditions rather than of the "
            "crystallography; this figure is the no-selection baseline.",
            "Poles in the lower hemisphere are folded onto the upper one, because a plane and "
            "its opposite normal describe the same plane.",
        ),
        citations=(_CITATION_MORITO, _CITATION_RANDLE),
    )
    return result.to_json()


@REGISTRY.operation(
    "variants.intervariant_misorientations",
    title="Intervariant misorientation spectrum",
    summary="Every boundary two child grains of one parent can make with each other.",
    help_text=(
        "Lists the disorientation of every pair of transformation variants. Two child grains "
        "that grew from the same parent cannot meet at an arbitrary misorientation: the set of "
        "possible boundaries is fixed by the relationship and by the two point groups, and it "
        "is discrete.\n\n"
        "That is what makes this table useful rather than merely descriptive. A measured "
        "misorientation histogram from an EBSD map of prior-austenite grains should show peaks "
        "at these angles and nowhere else; peaks away from them are boundaries between "
        "*different* parent grains. It is the same reasoning parent-grain reconstruction rests "
        "on.\n\n"
        "**Same-packet pairs are the low-angle ones.** Variants sharing a parent habit plane "
        "differ by small rotations about that plane normal, so they make the sub-block "
        "boundaries a micrograph shows as faint lines within a packet. Cross-packet pairs give "
        "the high-angle boundaries that delimit blocks.\n\n"
        "**Disorientation, not misorientation.** The angle reported is the minimum over the "
        "child point group, which is the convention EBSD software reports and the only one under "
        "which a histogram is comparable between tools."
    ),
    parameters=(
        phase_parameter(
            label="Parent phase",
            help_text="The phase that transforms.",
            builtin=_CANONICAL_PARENT,
        ),
        phase_parameter(
            name="child_phase",
            label="Child phase",
            help_text="The product phase, whose symmetry reduces each misorientation.",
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
        IndicesParameter(
            name="packet_plane",
            label="Parent plane defining packets",
            help_text=(
                "Used only to label each pair as within or across a packet. (110) for Burgers, "
                "(111) for the fcc-to-bcc relationships."
            ),
            default=_CANONICAL_PACKET_PLANE,
        ),
        BooleanParameter(
            name="merge_equal_angles",
            label="Report the spectrum, not every pair",
            help_text=(
                "On, pairs at the same angle are collapsed to one row carrying the count, which "
                "is the discrete spectrum to compare a histogram against. Off lists all pairs, "
                "which is what is wanted when a particular pair is the question."
            ),
            default=False,
            advanced=True,
        ),
    ),
    returns="One row per variant pair, or per distinct angle; the spectrum under `data`.",
    panel="variants",
    citations=(_CITATION_MORITO, _CITATION_BUNGE),
    tags=(
        "variant",
        "misorientation",
        "disorientation",
        "boundary",
        "packet",
        "block",
        "EBSD",
        "parent reconstruction",
    ),
)
def _intervariant_misorientations(request: dict[str, Any]) -> dict[str, Any]:
    from pytex.core.transformation import intervariant_misorientations

    parent_spec, parent_phase = phase_from_request(request["phase"])
    child_spec, child_phase = phase_from_request(request["child_phase"])
    name = str(request["relationship"])
    relationship = resolve_relationship(request, parent_phase, child_phase, name=name)
    variants = relationship.generate_variants()
    if len(variants) < 2:
        raise InvalidInputError(
            f"The {relationship_name(name)} relationship gives only {len(variants)} variant, so "
            "there are no variant pairs to report.",
            field="relationship",
            hint="Bain gives 3 variants; Kurdjumov-Sachs gives 24.",
        )
    packets = _packet_labels(relationship, parent_spec, tuple(request["packet_plane"]))
    by_variant = {
        variant.variant_index: int(packets[position]) + 1
        for position, variant in enumerate(variants)
    }

    pairs = intervariant_misorientations(relationship, variants=variants)
    rows: list[dict[str, Any]] = []
    for pair in pairs:
        axis = np.asarray(pair.axis_child_frame, dtype=float)
        same = by_variant[pair.variant_a] == by_variant[pair.variant_b]
        label, deviation = _nearest_axis(axis, child_phase, child_spec)
        rows.append(
            {
                "variant_a": int(pair.variant_a),
                "variant_b": int(pair.variant_b),
                "angle_deg": float(pair.angle_deg),
                "axis": label,
                "axis_deviation_deg": deviation,
                "axis_x": float(axis[0]),
                "axis_y": float(axis[1]),
                "axis_z": float(axis[2]),
                "same_packet": "yes" if same else "no",
            }
        )
    rows.sort(key=lambda row: float(row["angle_deg"]))

    # The spectrum: distinct angles with their multiplicity. Rounding to three
    # decimals merges representatives that differ only at the floating-point
    # floor of chained matrix products, which is the whole point of asking for
    # a spectrum rather than for a list of pairs.
    spectrum: dict[float, dict[str, Any]] = {}
    for row in rows:
        key = round(float(row["angle_deg"]), 3)
        entry = spectrum.setdefault(
            key, {"angle_deg": key, "pairs": 0, "same_packet": 0, "cross_packet": 0}
        )
        entry["pairs"] += 1
        if row["same_packet"] == "yes":
            entry["same_packet"] += 1
        else:
            entry["cross_packet"] += 1
    spectrum_rows = sorted(spectrum.values(), key=lambda entry: float(entry["angle_deg"]))

    if bool(request["merge_equal_angles"]):
        columns: tuple[Column, ...] = (
            Column("angle_deg", "Disorientation", units="°", numeric=True, digits=3),
            Column("pairs", "Pairs", numeric=True),
            Column("same_packet", "Within a packet", numeric=True),
            Column("cross_packet", "Across packets", numeric=True),
        )
        table_rows: tuple[dict[str, Any], ...] = tuple(spectrum_rows)
        caption = f"Distinct disorientations among the {len(variants)} variants."
    else:
        columns = _PAIR_COLUMNS
        table_rows = tuple(rows)
        caption = f"Disorientation of every pair of the {len(variants)} variants."

    angles = np.asarray([row["angle_deg"] for row in rows], dtype=float)
    low_angle = int(np.count_nonzero(angles < 15.0))
    low_angle_within = sum(
        1 for row in rows if float(row["angle_deg"]) < 15.0 and row["same_packet"] == "yes"
    )
    # The within-packet spectrum is the interesting subset and is smaller than
    # the whole: for Kurdjumov-Sachs it is three angles out of ten. Saying "the
    # low-angle pairs are the within-packet ones" would be the tidy sentence and
    # the wrong one — 24 of the 48 pairs below 15 degrees cross a packet.
    within = sorted(
        {entry["angle_deg"] for entry in spectrum_rows if entry["same_packet"]},
    )
    within_pairs = sum(int(entry["same_packet"]) for entry in spectrum_rows)
    within_text = (
        "no pair shares a packet under this grouping"
        if not within
        else (
            f"the {within_pairs} pairs that share a packet take only "
            + ("one disorientation, " if len(within) == 1 else f"{len(within)} of them, ")
            + ", ".join(f"{value:g}°" for value in within)
        )
    )
    display = relationship_name(name)
    result = AppResult(
        title=f"{display}: misorientations among {len(variants)} variants",
        summary=(
            f"{len(rows)} variant pairs of {child_spec.name} from one {parent_spec.name} grain, "
            f"falling at {len(spectrum_rows)} distinct disorientations between "
            f"{angles.min():.2f}° and {angles.max():.2f}° — a discrete spectrum, not a spread. "
            f"Of those, {within_text}. "
            f"{low_angle} pairs sit below 15°, of which {low_angle_within} share a packet — "
            "sharing a packet and being low-angle are related but not the same thing."
        ),
        table=ResultTable(columns=columns, rows=table_rows, caption=caption),
        data={
            "pairs": rows,
            "spectrum": spectrum_rows,
            "variant_count": len(variants),
            "pair_count": len(rows),
            "distinct_angles": len(spectrum_rows),
            "min_angle_deg": float(angles.min()),
            "max_angle_deg": float(angles.max()),
            "low_angle_pairs": low_angle,
            "packets": by_variant,
            "columns": [column.to_json() for column in columns],
        },
        inputs={
            "phase": parent_spec.to_json(),
            "child_phase": child_spec.to_json(),
            "relationship": name,
            "packet_plane": [int(value) for value in request["packet_plane"]],
            "merge_equal_angles": bool(request["merge_equal_angles"]),
        },
        notes=(
            "Angles are disorientations: the minimum over the child point group, which is the "
            "convention EBSD software reports.",
            "This is the set of boundaries variants of one parent *can* make. Which of them a "
            "microstructure actually shows depends on variant selection and on which variants "
            "happen to be neighbours.",
        ),
        citations=(_CITATION_MORITO, _CITATION_BUNGE),
    )
    return result.to_json()
