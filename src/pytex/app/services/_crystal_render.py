"""A publication render of a crystal structure.

Registers ``crystal.render``.
Private part of :mod:`pytex.app.services.crystal`, which imports it.
"""

from __future__ import annotations

from typing import Any

from pytex.app.phases import phase_from_request
from pytex.app.registry import (
    REGISTRY,
    BooleanParameter,
    ChoiceParameter,
    IndicesListParameter,
    IntegerParameter,
    NumberParameter,
    ObjectParameter,
    TextParameter,
)
from pytex.app.results import AppResult
from pytex.app.services._crystal_appearance import (
    _CITATION_VESTA,
    _RENDER_STYLES,
    _appearance,
    _appearance_style,
    _direction_overlay,
    _plane_overlay,
    camera_angles_from_matrix,
)
from pytex.app.services.calculator import (
    phase_parameter,
)


@REGISTRY.operation(
    "crystal.render",
    title="Publication figure of the structure",
    summary="Render the current view through the publication renderer.",
    help_text=(
        "Takes the camera you set by dragging and renders the same scene through "
        "`pytex.plotting.crystal3d` in the journal style, with lit spheres and correct "
        "depth ordering.\n\n"
        "The browser view and this figure are the same geometry seen from the same direction, "
        "because the camera angles travel with the request. What you framed on screen is what "
        "the figure shows.\n\n"
        "**Choosing a format.** A lit sphere is a mesh, and a vector format must write every "
        "facet of it: an SVG of a two-cell rock-salt block runs to megabytes and will defeat "
        "most journal submission systems. PNG at 600 dpi is therefore the default, and is the "
        "better publication artefact for ball-and-stick and space-filling views. Choose SVG "
        "when the figure must stay editable, or for the stick and wireframe styles, which are "
        "line art and stay small; the sphere mesh is coarsened automatically for SVG so the "
        "file remains openable."
    ),
    parameters=(
        phase_parameter(),
        ChoiceParameter(
            name="render_style",
            label="Style",
            help_text="The visual system for atoms and bonds.",
            options=_RENDER_STYLES,
            default="ball_and_stick",
        ),
        IntegerParameter(
            name="repeat_a",
            label="Repeats along a",
            help_text="Cells along a.",
            default=1,
            minimum=1,
            maximum=6,
            group="Extent",
            symbol="a",
            row="Repeats",
        ),
        IntegerParameter(
            name="repeat_b",
            label="Repeats along b",
            help_text="Cells along b.",
            default=1,
            minimum=1,
            maximum=6,
            group="Extent",
            symbol="b",
            row="Repeats",
        ),
        IntegerParameter(
            name="repeat_c",
            label="Repeats along c",
            help_text="Cells along c.",
            default=1,
            minimum=1,
            maximum=6,
            group="Extent",
            symbol="c",
            row="Repeats",
        ),
        IndicesListParameter(
            name="planes",
            label="Planes (hkl)",
            help_text="Planes to superimpose, one per row.",
            required=False,
            group="Overlays",
        ),
        IndicesListParameter(
            name="directions",
            label="Directions [uvw]",
            help_text="Directions to superimpose, one per row.",
            required=False,
            group="Overlays",
        ),
        NumberParameter(
            name="elevation_deg",
            label="Camera elevation",
            help_text="Angle above the horizon, matching the on-screen view.",
            units="°",
            default=22.0,
            minimum=-90.0,
            maximum=90.0,
            group="Camera",
            row="Camera",
        ),
        NumberParameter(
            name="azimuth_deg",
            label="Camera azimuth",
            help_text="Rotation about the vertical, matching the on-screen view.",
            units="°",
            default=34.0,
            group="Camera",
            row="Camera",
            field_width="short",
        ),
        BooleanParameter(
            name="show_bonds",
            label="Draw bonds",
            help_text="Include inferred bonds.",
            default=True,
            group="Overlays",
        ),
        BooleanParameter(
            name="show_unit_cells",
            label="Outline every cell",
            help_text="Draw the edges of each repeated cell, not only the outer box.",
            default=False,
            group="Overlays",
        ),
        BooleanParameter(
            name="hexagonal_prism",
            label="Draw hexagonal phases as the prism",
            help_text=(
                "Draw a hexagonal phase as its hexagonal prism — three cells about one "
                "atomic column — rather than as the 120-degree rhombus the lattice is "
                "written on. The prism is the figure the sixfold symmetry is visible in; the "
                "rhombus shows a third of it. Plane overlays follow, so a basal plane is "
                "clipped to the hexagon. Ignored for phases that are not on hexagonal axes."
            ),
            default=True,
            group="Extent",
        ),
        ChoiceParameter(
            name="atom_labels",
            label="Atom labels",
            help_text="Label every atom with its element or its site name.",
            options=(
                ("none", "None", "No labels; cleanest for dense structures."),
                ("species", "Element", "The element symbol on each atom."),
                ("site", "Site", "The crystallographic site label, as in the CIF."),
            ),
            default="none",
            advanced=True,
            group="Overlays",
        ),
        NumberParameter(
            name="bond_tolerance_angstrom",
            label="Bond tolerance",
            help_text=(
                "Added to the sum of covalent radii when deciding whether two atoms are bonded. "
                "Must match the viewer's value, or the figure will show a different set of "
                "bonds from the one on screen."
            ),
            units="Å",
            default=0.45,
            minimum=0.0,
            maximum=2.0,
            advanced=True,
            group="Overlays",
        ),
        ObjectParameter(
            name="appearance",
            label="Object properties",
            help_text=(
                "Presentation-only atom, bond, cell, plane, direction and annotation settings. "
                "The interactive viewer supplies this object automatically when publishing."
            ),
            editor="json",
            required=False,
            default={},
            advanced=True,
            group="Appearance",
        ),
        BooleanParameter(
            name="show_legend",
            label="Species legend",
            help_text="Add a colour key for the elements present.",
            default=True,
            group="Overlays",
        ),
        BooleanParameter(
            name="show_frame_indicator",
            label="Axis gizmo",
            help_text=(
                "Add a small indicator showing where a, b and c point in the rendered view, so "
                "the figure states its own orientation."
            ),
            default=True,
            group="Overlays",
        ),
        TextParameter(
            name="camera_matrix",
            label="Camera matrix",
            help_text=(
                "Nine numbers, row-major, describing the on-screen camera. Sent automatically by "
                "the viewer so the figure shows exactly the view you framed; it overrides the "
                "elevation and azimuth above when present."
            ),
            required=False,
            advanced=True,
            group="Camera",
        ),
        ChoiceParameter(
            name="format",
            label="Format",
            help_text="PNG for lit spheres; SVG when the figure must stay editable.",
            options=(
                ("png", "PNG", "Raster at the chosen resolution. Compact, and exact for spheres."),
                ("svg", "SVG", "Vector and editable. Large for sphere-based styles."),
            ),
            default="png",
            group="Output",
        ),
        IntegerParameter(
            name="dpi",
            label="Resolution",
            help_text=(
                "Dots per inch for PNG. 300 is the usual journal minimum; 600 is safe for "
                "anything. Ignored for SVG."
            ),
            units="dpi",
            default=600,
            minimum=72,
            maximum=1200,
            group="Output",
        ),
    ),
    returns="The image under `data.image`: markup for SVG, base64 for PNG.",
    panel="crystal",
    citations=(_CITATION_VESTA,),
    tags=("export", "figure", "SVG", "publication", "crystal"),
)
def _crystal_render(request: dict[str, Any]) -> dict[str, Any]:
    import matplotlib

    # A server process has no display, and the renderer is called from request
    # handling. `force=False` leaves an already-chosen backend alone.
    matplotlib.use("Agg", force=False)
    import base64
    import io

    import matplotlib.pyplot as plt

    from pytex.plotting.crystal3d import plot_crystal_structure_3d

    spec, phase = phase_from_request(request["phase"])
    repeats = (int(request["repeat_a"]), int(request["repeat_b"]), int(request["repeat_c"]))
    plane_rows = tuple(request.get("planes") or ())
    direction_rows = tuple(request.get("directions") or ())
    appearance = _appearance(request.get("appearance"))
    image_format = str(request["format"])
    dpi = int(request["dpi"])
    elevation = float(request["elevation_deg"])
    azimuth = float(request["azimuth_deg"])
    if request.get("camera_matrix"):
        elevation, azimuth = camera_angles_from_matrix(
            [float(value) for value in str(request["camera_matrix"]).replace(",", " ").split()]
        )

    # A sphere is drawn as a quad mesh, and a vector format writes every facet:
    # at the renderer's default resolution a two-cell block becomes tens of
    # thousands of polygons and an SVG of several megabytes. Coarsening the mesh
    # for SVG keeps the file openable, at a cost invisible at figure size. PNG
    # keeps the full mesh, because there the cost is a fixed pixel count either
    # way.
    style_overrides = _appearance_style(appearance, str(request["render_style"]))
    if image_format == "svg":
        style_overrides["crystal"].update(
            {"atom_surface_resolution": 18, "bond_surface_resolution": 16}
        )

    axes = plot_crystal_structure_3d(
        phase,
        repeats=repeats,
        render_style=str(request["render_style"]),
        show_bonds=bool(request["show_bonds"]) and appearance["show_bonds"],
        bond_tolerance_angstrom=float(request["bond_tolerance_angstrom"]),
        show_unit_cells=bool(request["show_unit_cells"]) and appearance["show_cells"],
        hexagonal_prism=bool(request["hexagonal_prism"]),
        atom_label_mode=str(request["atom_labels"]) if appearance["show_labels"] else "none",
        plane_overlays=(
            tuple(_plane_overlay(row, phase) for row in plane_rows)
            if appearance["show_planes"]
            else ()
        ),
        direction_overlays=(
            tuple(_direction_overlay(row, phase) for row in direction_rows)
            if appearance["show_directions"]
            else ()
        ),
        elev_deg=elevation,
        azim_deg=azimuth,
        show_legend=bool(request["show_legend"]),
        show_frame_indicator=bool(request["show_frame_indicator"]) and appearance["show_gizmo"],
        style_overrides=style_overrides,
    )
    figure = axes.get_figure()
    buffer = io.BytesIO()
    try:
        figure.savefig(buffer, format=image_format, dpi=dpi, bbox_inches="tight")
    finally:
        # Tests treat a leaked figure as a defect, and a server that leaked one
        # per export would exhaust memory in an afternoon.
        plt.close(figure)
    payload = buffer.getvalue()
    image = (
        payload.decode("utf-8")
        if image_format == "svg"
        else base64.b64encode(payload).decode("ascii")
    )

    result = AppResult(
        title=f"{spec.name}: publication figure",
        summary=(
            f"{image_format.upper()} figure of {spec.name} at elevation {elevation:.1f}° and "
            f"azimuth {azimuth:.1f}°, rendered through the journal style"
            + (f" at {dpi} dpi" if image_format == "png" else "")
            + f" ({len(payload) / 1024:.0f} kB). The geometry is identical to the interactive "
            "view; only the renderer differs."
        ),
        notes=(
            (
                "The sphere mesh is coarsened for SVG so the file stays openable. For a "
                "sphere-based style, PNG at 600 dpi is both smaller and closer to what the "
                "renderer intends.",
            )
            if image_format == "svg"
            else ()
        ),
        data={
            "image": image,
            "format": image_format,
            "encoding": "text" if image_format == "svg" else "base64",
            "bytes": len(payload),
            "dpi": dpi,
            "appearance": appearance,
            "elevation_deg": elevation,
            "azimuth_deg": azimuth,
        },
        inputs={
            "phase": spec.to_json(),
            "render_style": request["render_style"],
            "repeat_a": repeats[0],
            "repeat_b": repeats[1],
            "repeat_c": repeats[2],
            "planes": [list(row) for row in plane_rows],
            "directions": [list(row) for row in direction_rows],
            "elevation_deg": elevation,
            "azimuth_deg": azimuth,
            "format": image_format,
            "dpi": dpi,
        },
        citations=(_CITATION_VESTA,),
    )
    return result.to_json()
