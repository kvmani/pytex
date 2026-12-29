"""An EBSD orientation map.

Registers ``ebsd.map``.
Private part of :mod:`pytex.app.services.ebsd`, which imports it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pytex.app.logbook import APP_LOG
from pytex.app.registry import (
    REGISTRY,
    BooleanParameter,
    ChoiceParameter,
    DocumentationLink,
    IntegerParameter,
    NumberParameter,
)
from pytex.app.results import AppResult, ResultTable

if TYPE_CHECKING:
    pass
from pytex.app.services._ebsd_inputs import (
    _BOUNDARY_COLUMNS,
    _CITATION_NOLZE_IPF,
    _CITATION_RANDLE_ENGLER,
    _CITATION_WRIGHT_KAM,
    _GRAIN_COLUMNS,
    _UNDEFINED_KAM_COLOUR,
    _UNDEFINED_KAM_RGB,
    _boundary_lines,
    _builtin_phase_ids,
    _colouring_parameter,
    _encode_grain_ids,
    _encode_rgb,
    _Raster,
    _request_map,
    _source_parameters,
)
from pytex.app.services._ebsd_map_rows import (
    _boundary_rows,
    _colour_field,
    _colouring_title,
    _grain_rows,
    _modulate,
    _notes,
    _summary,
)


@REGISTRY.operation(
    "ebsd.map",
    title="EBSD orientation map",
    summary=(
        "IPF, grain, GROD, KAM and scalar maps, greyed by any channel, with boundaries on top."
    ),
    help_text=(
        "Draws one orientation map from four independent choices, so combinations nobody would "
        "enumerate as separate buttons are still reachable.\n\n"
        "**Colour by** decides what a pixel's colour means. *IPF* is the standard orientation "
        "map: each pixel is coloured by which crystal direction lies along the specimen axis you "
        "choose, folded into the symmetry fundamental sector, so symmetrically equivalent "
        "orientations get the same colour. Two maps of different point groups are not "
        "colour-comparable. *Grain identity* colours each segmented grain arbitrarily — the map "
        "to check a segmentation by. *GROD* is the deviation of each pixel from its own grain's "
        "reference orientation, which is intragranular gradient and stored plastic strain; *KAM* "
        "is the mean misorientation to its neighbours, which is local deformation. The remaining "
        "choices render the measured channels.\n\n"
        "**Modulate by** darkens any of those colourings by a scalar channel. This is how an IPF "
        "map is made to show *where the indexing was poor* without giving up the orientation "
        "information: pixels of low confidence go dark while their hue stays.\n\n"
        "**Grain boundaries** superimposes the boundary network on whatever is underneath, "
        "classified into low- and high-angle at the threshold you set. Boundaries are drawn as "
        "line geometry rather than as pixels, so they stay sharp when the figure is zoomed.\n\n"
        "**Grain threshold** is what counts as one grain, and it changes everything computed "
        "below it — the grain table, GROD, and the boundary network. Conventionally 5 to 15 "
        "degrees; the value decides whether subgrains are resolved as separate grains.\n\n"
        "The KAM threshold is separate and does a different job: it excludes neighbour pairs "
        "above it from the average, which is the standard way to keep grain boundaries out of an "
        "intragranular KAM. Without it, boundary pixels report the boundary misorientation "
        "instead of the local gradient."
    ),
    parameters=(
        *_source_parameters(),
        _colouring_parameter(),
        ChoiceParameter(
            name="ipf_direction",
            label="IPF specimen direction",
            help_text=(
                "Which specimen axis the IPF colour refers to. Three maps of the same scan along "
                "X, Y and Z together fix the orientation; any one alone does not."
            ),
            options=(
                ("X", "X (rolling direction)", "The first specimen axis."),
                ("Y", "Y (transverse direction)", "The second specimen axis."),
                ("Z", "Z (normal direction)", "The map normal; the usual default."),
            ),
            default="Z",
            group="Colour",
        ),
        ChoiceParameter(
            name="modulate_by",
            label="Modulate by",
            help_text=(
                "Darken the colour by a measured scalar channel, keeping its hue. The standard "
                "use is an IPF map greyed by confidence index, so poorly indexed pixels recede "
                "without being removed."
            ),
            options=(
                ("none", "Nothing", "Full brightness everywhere."),
                ("confidence_index", "Confidence index", "Darken where indexing confidence fell."),
                ("fit", "Fit", "Darken where the fit worsened; the scale is inverted for this."),
                ("image_quality", "Image quality", "Darken where the pattern was weak."),
            ),
            default="none",
            group="Colour",
        ),
        NumberParameter(
            name="modulation_floor",
            label="Darkest modulation",
            help_text=(
                "How dark the worst pixel becomes, as a fraction of full brightness. Zero makes "
                "the worst pixels black, which hides them; 0.25 keeps them legible."
            ),
            default=0.25,
            minimum=0.0,
            maximum=1.0,
            group="Colour",
            advanced=True,
        ),
        ChoiceParameter(
            name="colour_map",
            label="Scalar colour map",
            help_text=(
                "Used for the GROD, KAM and measured-channel colourings. Both choices are "
                "perceptually uniform; a rainbow map is deliberately not offered, because it "
                "invents visible boundaries in a smooth field where none exist."
            ),
            options=(
                ("viridis", "Viridis", "Perceptually uniform, colour-vision safe."),
                ("magma", "Magma", "Perceptually uniform, dark to bright."),
            ),
            default="viridis",
            group="Colour",
            advanced=True,
        ),
        BooleanParameter(
            name="show_boundaries",
            label="Superimpose grain boundaries",
            help_text=(
                "Draw the boundary network over whichever map is beneath. Works on every "
                "colouring, which is the point: a GROD map with boundaries on it answers "
                "'is this gradient inside a grain or across one'."
            ),
            default=True,
            required=False,
            group="Boundaries",
        ),
        NumberParameter(
            name="grain_threshold_deg",
            label="Grain threshold",
            help_text=(
                "Neighbouring points join the same grain below this misorientation. "
                "Conventionally 5 to 15 degrees; it decides whether subgrains count as grains, "
                "and changes the grain table, GROD and the boundary network together."
            ),
            units="°",
            default=5.0,
            minimum=0.1,
            maximum=62.8,
            group="Boundaries",
            row="Thresholds",
        ),
        NumberParameter(
            name="high_angle_threshold_deg",
            label="High-angle threshold",
            help_text=(
                "The Read-Shockley dividing line between low-angle (dislocation-wall) and "
                "high-angle boundaries. A convention, not a physical constant."
            ),
            units="°",
            default=15.0,
            minimum=1.0,
            maximum=62.8,
            group="Boundaries",
            row="Thresholds",
        ),
        NumberParameter(
            name="kam_threshold_deg",
            label="KAM threshold",
            help_text=(
                "Neighbour pairs above this misorientation are excluded from the KAM average. "
                "This is what keeps grain boundaries out of an intragranular KAM; without it the "
                "boundary pixels report the boundary misorientation."
            ),
            units="°",
            default=5.0,
            minimum=0.1,
            maximum=62.8,
            group="Misorientation",
        ),
        IntegerParameter(
            name="kam_order",
            label="KAM neighbour shell",
            help_text="Higher orders average over a wider kernel, smoothing the local field.",
            default=1,
            minimum=1,
            maximum=4,
            group="Misorientation",
            advanced=True,
        ),
    ),
    returns=(
        "The map under `data.image` as base64 RGB at native resolution, the boundary network as "
        "line segments in map coordinates, a grain table, and the scalar range the colours stand "
        "for."
    ),
    panel="ebsd",
    documentation=DocumentationLink(
        "EBSD KAM and dislocation density", "theory/ebsd_kam_parameterization"
    ),
    tags=(
        "ebsd",
        "ipf",
        "grain boundaries",
        "grod",
        "kam",
        "orientation map",
        "confidence index",
        "microstructure",
    ),
    citations=(_CITATION_RANDLE_ENGLER, _CITATION_NOLZE_IPF, _CITATION_WRIGHT_KAM),
)
def _map(request: dict[str, Any]) -> dict[str, Any]:
    from pytex.plotting.ipf import ipf_colors

    crystal_map, entry = _request_map(request)
    raster = _Raster(crystal_map)
    points = len(crystal_map.orientations)
    threshold = float(request["grain_threshold_deg"])
    high_angle = float(request["high_angle_threshold_deg"])
    colouring = str(request["colouring"])

    APP_LOG.info(
        f"Segmenting {points} points at a {threshold:g}° grain threshold.",
        source="ebsd.map",
    )
    segmentation = crystal_map.segment_grains(max_misorientation_deg=threshold)
    APP_LOG.notice(
        f"{len(segmentation.grains)} grains found at {threshold:g}°.",
        source="ebsd.map",
        detail={"grains": len(segmentation.grains), "threshold_deg": threshold},
    )

    kam = _workbench_kam(crystal_map, request)
    kam_defined = np.isfinite(kam)
    kam_count = int(np.count_nonzero(kam_defined))
    kam_data: dict[str, Any] = {
        "kam_coverage": {
            "defined_point_count": kam_count,
            "undefined_point_count": points - kam_count,
        }
    }
    grod = np.asarray(segmentation.grod_map_deg(), dtype=float).reshape(points)

    rgb, scale = _colour_field(request, crystal_map, segmentation, kam, grod, ipf_colors)
    rgb = _modulate(request, crystal_map, rgb)
    if colouring == "kam":
        rgb[~kam_defined] = _UNDEFINED_KAM_RGB
        kam_data["kam_undefined_colour"] = _UNDEFINED_KAM_COLOUR
        kam_data["kam_values_deg"] = [
            float(value) if valid else None
            for value, valid in zip(kam, kam_defined, strict=True)
        ]
        if kam_count == 0:
            scale = None

    network = segmentation.boundary_network(high_angle_threshold_deg=high_angle)
    lines = _boundary_lines(network, crystal_map) if request.get("show_boundaries") else []
    boundary_rows = _boundary_rows(network)
    grain_rows = _grain_rows(crystal_map, segmentation, kam)

    APP_LOG.notice(
        f"{network.count} boundary segments, {network.high_angle_count} of them at or above "
        f"the {high_angle:g}° high-angle threshold. "
        f"Mean misorientation {network.mean_misorientation_deg:.2f}°.",
        source="ebsd.map",
        detail={"segments": network.count, "high_angle": network.high_angle_count},
    )

    step = float((crystal_map.step_sizes or (1.0, 1.0))[0])
    scan_data: dict[str, Any] = {}
    scan_inputs: dict[str, Any] = {}
    provenance = crystal_map.provenance
    if (
        request.get("scan_file")
        and provenance is not None
        and provenance.source_system == "tsl_ang"
    ):
        from pytex.contracts import to_json_contract

        scan_data["crystal_map"] = to_json_contract(crystal_map)
        scan_inputs = {
            "source_file": provenance.source_identifier,
            "dropped_unindexed_points": int(provenance.metadata["dropped_unindexed_points"]),
            "dropped_skipped_points": int(provenance.metadata["dropped_skipped_points"]),
        }
    result = AppResult(
        title=f"{_colouring_title(request)} of {entry.title}",
        summary=_summary(request, entry, crystal_map, segmentation, network, scale, kam, grod),
        table=ResultTable(
            columns=_GRAIN_COLUMNS,
            rows=tuple(grain_rows),
            caption=f"Grains at a {threshold:g}° threshold, largest first.",
        ),
        data={
            "image": _encode_rgb(rgb, raster),
            "point_count": points,
            "extent_um": raster.extent_um(),
            "step_um": step,
            "raster_steps_um": [raster.step_x, raster.step_y],
            "grid_shape": [raster.rows, raster.cols],
            "colouring": colouring,
            "colour_scale": scale,
            "boundaries": lines,
            "boundary_summary": boundary_rows,
            "boundary_columns": [column.to_json() for column in _BOUNDARY_COLUMNS],
            "high_angle_threshold_deg": high_angle,
            "grains": grain_rows,
            "columns": [column.to_json() for column in _GRAIN_COLUMNS],
            "grain_count": len(segmentation.grains),
            # The labels beside the pixels, so a click on the map resolves to a
            # grain by lookup rather than by colour. See `_encode_grain_ids`.
            "grain_ids": _encode_grain_ids(segmentation.labels, raster),
            "phase_builtins": _builtin_phase_ids(grain_rows),
            "dataset": entry.describe(),
            "ipf_direction": str(request["ipf_direction"]),
            "modulate_by": str(request["modulate_by"]),
            **scan_data,
            **kam_data,
        },
        inputs={
            "dataset": entry.id,
            "colouring": colouring,
            "ipf_direction": str(request["ipf_direction"]),
            "modulate_by": str(request["modulate_by"]),
            "grain_threshold_deg": threshold,
            "high_angle_threshold_deg": high_angle,
            "kam_threshold_deg": float(request["kam_threshold_deg"]),
            "kam_order": int(request["kam_order"]),
            "grid_points": int(request["grid_points"]),
            "show_boundaries": bool(request.get("show_boundaries")),
            **scan_inputs,
        },
        notes=_notes(request, entry),
        citations=(_CITATION_RANDLE_ENGLER, _CITATION_NOLZE_IPF, _CITATION_WRIGHT_KAM),
    )
    return result.to_json()


def _workbench_kam(crystal_map: Any, request: dict[str, Any]) -> np.ndarray:
    return np.asarray(
        crystal_map.kernel_average_misorientation_deg(
            threshold_deg=float(request["kam_threshold_deg"]),
            order=int(request["kam_order"]),
            undefined_as_nan=True,
        ),
        dtype=float,
    ).reshape(-1)
