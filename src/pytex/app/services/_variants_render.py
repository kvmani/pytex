"""A user-stated orientation relationship and the three-dimensional variant render.

Registers ``variants.custom_relationship`` and ``variants.render``. Private part of
:mod:`pytex.app.services.variants`, which imports it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pytex.app.phases import phase_from_request
from pytex.app.registry import (
    REGISTRY,
    BooleanParameter,
    ChoiceParameter,
    IndicesParameter,
    IntegerParameter,
    TextParameter,
)
from pytex.app.results import AppResult, Column, ResultTable
from pytex.app.services._variants_poles import (
    _CANONICAL_CHILD,
    _CANONICAL_CHILD_POLE,
    _CANONICAL_PACKET_PLANE,
    _CANONICAL_PARENT,
    _CANONICAL_RELATIONSHIP,
    _CITATION_BUNGE,
    _CITATION_MORITO,
    _CITATION_RANDLE,
    _PACKET_COLORS,
    _PARENT_COLOR,
    _REPORTING_GROUP,
    _STATED_CHILD,
    _STATED_PACKET_PLANE,
    _STATED_PARENT,
    _packet_labels,
    _unit_from_angles,
    _variant_pole_figure,
)
from pytex.app.services.calculator import (
    _RELATIONSHIPS,
    CUSTOM_RELATIONSHIP,
    custom_relationship_parameters,
    custom_relationship_request,
    direction_label,
    phase_parameter,
    plane_label,
    resolve_relationship,
)


@REGISTRY.operation(
    "variants.custom_relationship",
    title="A relationship you state yourself",
    summary="Name two phases and two parallelisms; get the variants and their boundaries.",
    help_text=(
        "The sub-tool for an orientation relationship that is not on the list. Give the two "
        "phases — each may be a built-in, a cell you type, or a CIF you load — the plane pair "
        "and the direction pair that define the relationship, and a name to call it by. "
        "Everything the named relationships get is then derived from that statement: the "
        "misorientation it implies, every crystallographically distinct variant one parent "
        "grain produces, the packet those variants fall into, and the discrete spectrum of "
        "boundaries the variants can make with each other.\n\n"
        "**Why a name is a parameter.** The name is carried into the relationship object, so it "
        "appears in the title, in the prose, in the exported JSON and in every figure drawn from "
        "the same statement. A relationship from a paper should be reported under the paper's "
        "name, not as *custom*.\n\n"
        "**Two phases, always.** A relationship is between two orientation domains, and PyTex "
        "refuses one between a phase and itself. A twin or a coherent precipitate of the same "
        "material is therefore stated as two phases differing in name, which is not a "
        "workaround: the separate name is what lets a variant, a boundary or a diffraction "
        "report say which domain a number belongs to.\n\n"
        "**What is checked.** The plane pair fixes the common normal and the direction pair "
        "fixes the rotation left about it. The directions need not lie exactly in their planes — "
        "the normal component is removed, so a literature statement that is only approximately "
        "self-consistent still yields a proper rotation — but a direction parallel to its own "
        "plane normal leaves nothing to fix and is refused rather than guessed at.\n\n"
        "**Reading the variant count.** It is not a free number: it is the order of the parent "
        "point group divided by the number of operations that leave the stated correspondence "
        "unchanged. Kurdjumov-Sachs stated by hand gives 24, Nishiyama-Wassermann 12, "
        "cube-on-cube 1 — which is the check to run first on a relationship you have just typed "
        "in."
    ),
    parameters=(
        phase_parameter(
            label="Parent phase",
            help_text=(
                "The phase that transforms. A built-in, a cell you type, or a .cif file you "
                "load; the relationship is built against whatever lattice and point group it "
                "carries."
            ),
            builtin=_STATED_PARENT,
        ),
        phase_parameter(
            name="child_phase",
            label="Child phase",
            help_text=(
                "The product phase, whose symmetry reduces the variant list and the boundary "
                "angles. Also a built-in, a typed cell, or a loaded .cif file. It must differ "
                "from the parent by at least its name."
            ),
            builtin=_STATED_CHILD,
        ),
        TextParameter(
            name="or_name",
            label="Name for this relationship",
            help_text=(
                "What to call it. Carried into the title, the prose and the exported JSON, so a "
                "relationship taken from a paper is reported under the paper's name rather than "
                "as an anonymous custom entry."
            ),
            default="My relationship",
            max_length=60,
            placeholder="e.g. Pitsch-Schrader",
        ),
        *custom_relationship_parameters(group="The relationship you are stating", collapsed=False),
        IndicesParameter(
            name="packet_plane",
            label="Parent plane defining packets",
            help_text=(
                "The parent family the variants are grouped by. Variants that carry the same "
                "member of this family into parallelism share a packet. Use the plane the "
                "relationship is defined on — the parent plane above — unless there is a reason "
                "not to."
            ),
            default=_STATED_PACKET_PLANE,
            group=_REPORTING_GROUP,
        ),
        ChoiceParameter(
            name="report",
            label="Table",
            help_text=(
                "Which set of rows to show. Both are computed either way and both are in the "
                "exported JSON, so this chooses the view, not the calculation."
            ),
            group=_REPORTING_GROUP,
            options=(
                (
                    "variants",
                    "The variants",
                    "One row per child orientation, with its packet and its rotation.",
                ),
                (
                    "boundaries",
                    "The boundary spectrum",
                    "One row per distinct disorientation two variants can meet at.",
                ),
            ),
            default="variants",
        ),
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
    returns=(
        "The chosen table, with the variants, the packets, the misorientation and the whole "
        "intervariant spectrum under `data`."
    ),
    panel="variants",
    citations=(_CITATION_MORITO, _CITATION_BUNGE, _CITATION_RANDLE),
    tags=(
        "orientation relationship",
        "custom",
        "user-defined",
        "variant",
        "misorientation",
        "packet",
        "CIF",
        "OR",
    ),
)
def _custom_relationship(request: dict[str, Any]) -> dict[str, Any]:
    from pytex.core.transformation import intervariant_misorientations

    parent_spec, parent_phase = phase_from_request(request["phase"])
    child_spec, child_phase = phase_from_request(request["child_phase"])
    label = str(request["or_name"]).strip()
    relationship = resolve_relationship(
        request,
        parent_phase,
        child_phase,
        name=CUSTOM_RELATIONSHIP,
        custom_name=label,
    )
    variants = relationship.generate_variants(
        reduce_by_child_symmetry=bool(request["reduce_by_child_symmetry"])
    )
    representative = relationship.misorientation()
    packets = _packet_labels(relationship, parent_spec, tuple(request["packet_plane"]))
    by_variant = {
        variant.variant_index: int(packets[position]) + 1
        for position, variant in enumerate(variants)
    }

    variant_rows: list[dict[str, Any]] = []
    for variant in variants:
        rotation = variant.parent_to_child_rotation
        axis = np.asarray(rotation.axis, dtype=float)
        variant_rows.append(
            {
                "variant": int(variant.variant_index),
                "packet": by_variant[variant.variant_index],
                "angle_deg": float(rotation.angle_deg),
                "axis_x": float(axis[0]),
                "axis_y": float(axis[1]),
                "axis_z": float(axis[2]),
            }
        )

    # The boundaries the variants can make with each other. Only defined once
    # there are two variants: a one-variant relationship such as cube-on-cube is
    # a legitimate answer to the question asked, not an error, so the spectrum is
    # reported as empty rather than the whole call being refused.
    boundary_rows: list[dict[str, Any]] = []
    spectrum: dict[float, dict[str, Any]] = {}
    if len(variants) > 1:
        for pair in intervariant_misorientations(relationship, variants=variants):
            same = by_variant[pair.variant_a] == by_variant[pair.variant_b]
            key = round(float(pair.angle_deg), 3)
            entry = spectrum.setdefault(
                key, {"angle_deg": key, "pairs": 0, "same_packet": 0, "cross_packet": 0}
            )
            entry["pairs"] += 1
            if same:
                entry["same_packet"] += 1
            else:
                entry["cross_packet"] += 1
        boundary_rows = sorted(spectrum.values(), key=lambda entry: float(entry["angle_deg"]))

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
    statement = " with ".join(
        part
        for part in (
            f"{plane_pairs[0]['parent']} ∥ {plane_pairs[0]['child']}" if plane_pairs else "",
            f"{direction_pairs[0]['parent']} ∥ {direction_pairs[0]['child']}"
            if direction_pairs
            else "",
        )
        if part
    )

    counts: dict[int, int] = {}
    for packet in by_variant.values():
        counts[packet] = counts.get(packet, 0) + 1
    packet_sizes = sorted(set(counts.values()))
    packet_count = len(counts)
    packet_text = (
        f"{packet_count} packet"
        + ("" if packet_count == 1 else "s")
        + (
            f" of {packet_sizes[0]}"
            if len(packet_sizes) == 1
            else " of uneven size, so the grouping plane is not the family this relationship is "
            "built on"
        )
    )
    if boundary_rows:
        angles = [float(entry["angle_deg"]) for entry in boundary_rows]
        boundary_text = (
            f"The variants meet each other at {len(boundary_rows)} distinct disorientations "
            f"between {min(angles):.2f}° and {max(angles):.2f}° — a discrete spectrum, which is "
            "what a measured misorientation histogram is compared against."
        )
    else:
        boundary_text = (
            "With a single variant there are no variant pairs, so the boundary spectrum is empty; "
            "every child grain from one parent shares an orientation."
        )

    axis = np.asarray(representative.rotation.axis, dtype=float)
    if str(request["report"]) == "boundaries":
        columns: tuple[Column, ...] = (
            Column("angle_deg", "Disorientation", units="°", numeric=True, digits=3),
            Column("pairs", "Pairs", numeric=True),
            Column("same_packet", "Within a packet", numeric=True),
            Column("cross_packet", "Across packets", numeric=True),
        )
        table_rows: tuple[dict[str, Any], ...] = tuple(boundary_rows)
        caption = f"Distinct disorientations among the {len(variants)} variants of {label}."
    else:
        columns = (
            Column("variant", "Variant", numeric=True),
            Column("packet", "Packet", numeric=True),
            Column("angle_deg", "Angle", units="°", numeric=True, digits=4),
            Column("axis_x", "Axis x", numeric=True, digits=5),
            Column("axis_y", "Axis y", numeric=True, digits=5),
            Column("axis_z", "Axis z", numeric=True, digits=5),
        )
        table_rows = tuple(variant_rows)
        caption = f"Variants of {label}, from {parent_spec.name} to {child_spec.name}."

    result = AppResult(
        title=f"{label}: {parent_spec.name} to {child_spec.name}",
        summary=(
            f"You stated {label} as {statement or 'a pair of parallelisms'}. That statement "
            f"implies a misorientation of {representative.angle_deg:.2f}° about "
            f"[{axis[0]:.3f} {axis[1]:.3f} {axis[2]:.3f}], and one {parent_spec.name} grain "
            f"transforming under it produces {len(variants)} crystallographically distinct "
            f"{child_spec.name} orientations, falling into {packet_text}. {boundary_text}"
        ),
        table=ResultTable(columns=columns, rows=table_rows, caption=caption),
        data={
            "relationship": label,
            "variant_count": len(variants),
            "packet_count": packet_count,
            "packets": by_variant,
            "misorientation_angle_deg": float(representative.angle_deg),
            "misorientation_axis": [float(value) for value in axis],
            "variants": variant_rows,
            "intervariant_spectrum": boundary_rows,
            "parallel_planes": plane_pairs,
            "parallel_directions": direction_pairs,
            "description": relationship.describe(),
            "columns": [column.to_json() for column in columns],
        },
        inputs={
            "phase": parent_spec.to_json(),
            "child_phase": child_spec.to_json(),
            "or_name": label,
            **{key: list(value) for key, value in custom_relationship_request(request).items()},
            "packet_plane": [int(value) for value in request["packet_plane"]],
            "report": str(request["report"]),
            "reduce_by_child_symmetry": bool(request["reduce_by_child_symmetry"]),
        },
        notes=(
            "The variant count is a consequence of the statement, not a setting. Reproduce a "
            "published relationship here and it must give the published count; if it does not, "
            "the parallelisms as typed are not the ones the paper states.",
            "Boundary angles are disorientations: the minimum over the child point group, which "
            "is the convention EBSD software reports.",
            "Every variant is given equal weight. A real microstructure shows variant selection, "
            "which is a property of the transformation conditions rather than of the "
            "crystallography.",
        ),
        citations=(_CITATION_MORITO, _CITATION_BUNGE, _CITATION_RANDLE),
    )
    return result.to_json()


@REGISTRY.operation(
    "variants.render",
    title="Publication figure of the pole figure",
    summary="Render the variant pole figure through the publication renderer.",
    help_text=(
        "Draws the same poles as the interactive figure through "
        "`pytex.plotting.spherical` in the journal style, with the Wulff net, the packet "
        "colours, and the parent poles marked.\n\n"
        "The screen figure and this one are the same numbers seen through two renderers: the "
        "browser draws from the pole table, and so does this. Nothing is recomputed, so the "
        "figure cannot disagree with the CSV.\n\n"
        "**Choosing a format.** A pole figure is line art and a few dozen markers, so SVG is "
        "small, stays editable, and is the better artefact — the opposite of the crystal "
        "viewer, where a sphere mesh makes SVG the expensive choice. PNG at 600 dpi is offered "
        "for submission systems that will not take vector art."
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
            help_text="The product phase.",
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
            help_text="The child plane whose symmetry family is projected.",
            default=_CANONICAL_CHILD_POLE,
        ),
        IndicesParameter(
            name="packet_plane",
            label="Parent plane defining packets",
            help_text="The parent family the variants are grouped and coloured by.",
            default=_CANONICAL_PACKET_PLANE,
        ),
        ChoiceParameter(
            name="projection",
            label="Projection",
            help_text="How the sphere is flattened onto the disc.",
            options=(
                ("stereographic", "Stereographic", "Preserves angles."),
                ("equal_area", "Equal area (Schmidt)", "Preserves area."),
            ),
            default="stereographic",
        ),
        BooleanParameter(
            name="include_parent",
            label="Include the parent's own poles",
            help_text="Draws the same indices in the parent crystal, unrotated.",
            default=True,
        ),
        ChoiceParameter(
            name="format",
            label="Format",
            help_text="SVG for an editable vector figure; PNG for a raster one.",
            options=(
                ("svg", "SVG", "Vector, editable, and small for line art like this."),
                ("png", "PNG", "Raster, for submission systems that refuse vector art."),
            ),
            default="svg",
        ),
        IntegerParameter(
            name="dpi",
            label="Resolution",
            help_text="Pixels per inch, for PNG only.",
            default=600,
            minimum=72,
            maximum=1200,
            advanced=True,
        ),
    ),
    returns="The encoded image under `data.image`, with its format and encoding.",
    panel="variants",
    citations=(_CITATION_MORITO, _CITATION_RANDLE),
    tags=("variant", "pole figure", "figure", "export", "publication"),
)
def _variant_render(request: dict[str, Any]) -> dict[str, Any]:
    import matplotlib

    # A server process has no display, and the renderer is called from request
    # handling. `force=False` leaves an already-chosen backend alone.
    matplotlib.use("Agg", force=False)
    import base64
    import io

    import matplotlib.pyplot as plt

    from pytex.plotting.spherical import plot_stereographic_vectors

    # The figure is drawn from the same computation the table reports, called
    # here rather than reimplemented, so the published figure and the exported
    # numbers cannot describe different poles.
    computed = _variant_pole_figure(
        {
            "phase": request["phase"],
            "child_phase": request["child_phase"],
            "relationship": request["relationship"],
            **custom_relationship_request(request),
            "pole": request["pole"],
            "packet_plane": request["packet_plane"],
            "projection": request["projection"],
            "include_parent": request["include_parent"],
        }
    )
    data = computed["data"]
    image_format = str(request["format"])
    dpi = int(request["dpi"])

    vectors: list[list[float]] = []
    colors: list[str] = []
    for pole in data["poles"]:
        vectors.append(_unit_from_angles(pole["polar_deg"], pole["azimuth_deg"]))
        colors.append(_PACKET_COLORS[(int(pole["packet"]) - 1) % len(_PACKET_COLORS)])
    for pole in data["parent_poles"]:
        vectors.append(_unit_from_angles(pole["polar_deg"], pole["azimuth_deg"]))
        colors.append(_PARENT_COLOR)

    axes = plot_stereographic_vectors(
        np.asarray(vectors, dtype=float),
        colors=colors,
        method=str(request["projection"]),
        render="pole",
        include_wulff_net=True,
        title=computed["title"],
    )
    figure = axes.get_figure()
    buffer = io.BytesIO()
    try:
        figure.savefig(buffer, format=image_format, dpi=dpi, bbox_inches="tight")
    finally:
        # A leaked figure is a defect here and a memory leak in a long-running
        # server, which is the same rule the crystal renderer follows.
        plt.close(figure)
    payload = buffer.getvalue()
    image = (
        payload.decode("utf-8")
        if image_format == "svg"
        else base64.b64encode(payload).decode("ascii")
    )

    result = AppResult(
        title=f"{computed['title']}: publication figure",
        summary=(
            f"{image_format.upper()} figure of {len(vectors)} poles "
            f"({len(data['poles'])} from {data['variant_count']} variants in "
            f"{data['packet_count']} packets, {len(data['parent_poles'])} from the parent), "
            f"rendered through the journal style"
            + (f" at {dpi} dpi" if image_format == "png" else "")
            + f" ({len(payload) / 1024:.0f} kB). The poles are the same rows the table exports."
        ),
        data={
            "image": image,
            "format": image_format,
            "encoding": "text" if image_format == "svg" else "base64",
            "bytes": len(payload),
            "dpi": dpi,
            "pole_count": len(vectors),
        },
        inputs=dict(computed["inputs"], format=image_format, dpi=dpi),
        citations=(_CITATION_MORITO, _CITATION_RANDLE),
    )
    return result.to_json()
