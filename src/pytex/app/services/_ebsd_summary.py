"""A scan's summary.

Registers ``ebsd.scan_summary``.
Private part of :mod:`pytex.app.services.ebsd`, which imports it.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from pytex.app.registry import (
    REGISTRY,
    DocumentationLink,
    NumberParameter,
)
from pytex.app.results import AppResult, Column, ResultTable
from pytex.app.services._ebsd_summary_rows import (
    _SCALAR_CHANNELS,
    _acquisition_rows,
    _confidence_rows,
    _microstructure_rows,
    _phase_rows,
    _quality_channel_rows,
)
from pytex.app.services.ebsd_figures import scan_quality_figure

if TYPE_CHECKING:
    pass
from pytex.app.services._ebsd_inputs import (
    _CITATION_RANDLE_ENGLER,
    _request_map,
    _source_parameters,
)

_SUMMARY_COLUMNS = (
    Column("group", "Section"),
    Column("metric", "Quantity"),
    Column("value", "Value"),
    Column("note", "What it says"),
)


@REGISTRY.operation(
    "ebsd.scan_summary",
    title="Scan summary",
    summary="What this scan is: points, grid, phases, indexing quality, microstructure.",
    help_text=(
        "The first thing to look at after a scan is opened, and the last thing anyone builds by "
        "hand. Four sections, in the order the questions are asked.\n\n"
        "**Acquisition** gives the source records, retained orientations and sampling geometry. "
        "Source records can include rows the importer omitted. Retained orientations are the "
        "points used in the analysis.\n\n"
        "**Indexing quality** is the confidence index, the fit and the image quality, each with "
        "its mean, median, spread and 5th and 95th percentiles. The mean alone hides the shape "
        "that matters: a scan with CI 0.6 everywhere and one with half its points at 0.9 and "
        "half at 0.3 have the same mean and are not the same scan. The confidence threshold "
        "reports how many retained orientations with finite CI meet or exceed the cut-off. "
        "Grain segmentation uses all retained orientations.\n\n"
        "**Phases** are the counts and fractions of retained points for each phase, "
        "with its point group — the check that the file was read as the material it is.\n\n"
        "**Microstructure** is what segmentation makes of it: how many grains, how large they "
        "are, how much orientation spread they carry, and how much of the boundary length is "
        "high-angle. Each depends on the grain threshold, which is stated with them, because a "
        "grain count without the threshold that produced it is not a measurement.\n\n"
        "Nothing here is a substitute for looking at the map. It is the page of numbers that "
        "says whether the map is worth trusting."
    ),
    parameters=(
        *_source_parameters(),
        NumberParameter(
            name="confidence_threshold",
            label="Confidence threshold",
            help_text=(
                "Retained orientations with a finite confidence index at or above this cut-off "
                "pass the confidence check. The check is a statistic over the retained points."
            ),
            default=0.1,
            minimum=0.0,
            maximum=1.0,
        ),
        NumberParameter(
            name="grain_threshold_deg",
            label="Grain threshold",
            help_text=(
                "Neighbouring points join the same grain below this misorientation. Every "
                "microstructural number below it moves when this moves."
            ),
            units="deg",
            default=5.0,
            minimum=0.1,
            maximum=62.8,
            row="Thresholds",
        ),
        NumberParameter(
            name="high_angle_threshold_deg",
            label="High-angle threshold",
            help_text="Boundaries at or above this misorientation are counted as high-angle.",
            units="deg",
            default=15.0,
            minimum=0.1,
            maximum=62.8,
            row="Thresholds",
        ),
    ),
    returns="One row per reported quantity; the whole summary, sectioned, under `data`.",
    panel="ebsd",
    documentation=DocumentationLink(
        "EBSD foundation and crystal map model", "concepts/ebsd_foundation"
    ),
    citations=(_CITATION_RANDLE_ENGLER,),
    tags=("EBSD", "summary", "metadata", "statistics", "quality", "OIM"),
)
def _scan_summary(request: dict[str, Any]) -> dict[str, Any]:
    crystal_map, entry = _request_map(request)
    points = len(crystal_map.orientations)
    summary = crystal_map.summary()
    threshold = float(request["grain_threshold_deg"])
    high_angle = float(request["high_angle_threshold_deg"])
    confidence_threshold = float(request["confidence_threshold"])
    provenance = crystal_map.provenance
    metadata = provenance.metadata if request.get("scan_file") and provenance else {}
    omitted = metadata.get("dropped_unindexed_points")
    skipped = metadata.get("dropped_skipped_points")
    omitted_count = int(omitted) if omitted is not None else None
    skipped_count = int(skipped) if skipped is not None else None
    source_count = points + omitted_count if omitted_count is not None else None

    rows: list[dict[str, Any]] = []

    def add(group: str, metric: str, value: Any, note: str) -> None:
        rows.append({"group": group, "metric": metric, "value": value, "note": note})

    step = summary.get("step_sizes")
    grid_shape = summary.get("grid_shape")
    grid_kind = summary.get("grid_kind")
    grid_label = f"{grid_kind} grid" if grid_kind else "coordinate graph"
    _acquisition_rows(
        add,
        summary=summary,
        points=points,
        source_count=source_count,
        omitted_count=omitted_count,
        skipped_count=skipped_count,
        grid_label=grid_label,
    )
    channels = _quality_channel_rows(add, crystal_map)
    ci_eligible, ci_passing, ci_fraction, ci_count = _confidence_rows(
        add, crystal_map, confidence_threshold
    )
    phases = _phase_rows(add, crystal_map, points)
    segmentation = crystal_map.segment_grains(max_misorientation_deg=threshold)
    diameters, finite_gos, total_length, high_angle_length = _microstructure_rows(
        add,
        segmentation,
        threshold=threshold,
        high_angle=high_angle,
        resolved=bool(step and len(step) == 2),
    )

    result = AppResult(
        title=f"Scan summary: {entry.title}",
        summary=(
            f"{points:,} retained orientations"
            + (f" from {source_count:,} source scan records" if source_count is not None else "")
            + f" on a {grid_label}"
            + (f" of {grid_shape[0]} x {grid_shape[1]}" if grid_shape else "")
            + f", {len(crystal_map.phase_summary())} phase(s), "
            f"{len(segmentation.grains):,} grains at a {threshold:g} deg threshold"
            + (
                f". {ci_count} retained orientations with finite CI meet the "
                f"CI ≥ {confidence_threshold:g} cut-off ({100.0 * ci_fraction:.1f} %)."
                if ci_fraction is not None
                else "."
            )
        ),
        table=ResultTable(
            columns=_SUMMARY_COLUMNS,
            rows=tuple(rows),
            caption=f"Summary of {entry.title}, at a {threshold:g} deg grain threshold.",
        ),
        data={
            "acquisition": {
                # point_count remains an alias for the retained count.
                "point_count": points,
                "retained_point_count": points,
                "source_point_count": source_count,
                "omitted_point_count": omitted_count,
                "skipped_point_count": skipped_count,
                "grid_kind": summary["grid_kind"],
                # Lists rather than the tuples the library reports: this payload
                # is a JSON contract, and a caller comparing it with parsed JSON
                # must get the same answer either side of the wire.
                "grid_shape": None if grid_shape is None else [int(v) for v in grid_shape],
                "step_sizes_um": None if step is None else [float(v) for v in step],
                "map_frame": summary["map_frame"],
                "specimen_frame": summary["specimen_frame"],
                "is_multiphase": bool(summary["is_multiphase"]),
            },
            "channels": channels,
            "indexed_fraction": ci_fraction,
            "confidence_threshold": confidence_threshold,
            "confidence_filter": {
                "eligible_point_count": ci_eligible,
                "passing_point_count": ci_passing,
                "fraction": ci_fraction,
            },
            "phases": phases,
            "microstructure": {
                "grain_count": len(segmentation.grains),
                "grain_threshold_deg": threshold,
                "high_angle_threshold_deg": high_angle,
                "mean_equivalent_diameter_um": (
                    float(np.mean(diameters)) if diameters.size else None
                ),
                "median_equivalent_diameter_um": (
                    float(np.median(diameters)) if diameters.size else None
                ),
                "mean_gos_deg": float(np.mean(finite_gos)) if finite_gos.size else None,
                "boundary_length_um": total_length,
                "high_angle_length_fraction": (
                    high_angle_length / total_length if total_length > 0.0 else None
                ),
            },
            "dataset": entry.describe(),
            "describe": crystal_map.describe(),
        },
        inputs={
            "dataset": entry.id,
            "grain_threshold_deg": threshold,
            "high_angle_threshold_deg": high_angle,
            "confidence_threshold": confidence_threshold,
            "grid_points": int(request["grid_points"]),
        },
        notes=(
            "Every microstructural number depends on the grain threshold, which is reported "
            "with them; a grain count without its threshold is not a measurement.",
            "The mean of a quality channel hides its shape, so the median and the 5th and 95th "
            "percentiles are given beside it.",
        ),
        citations=(_CITATION_RANDLE_ENGLER,),
    )
    quality_channels = {
        key: (label, np.asarray(crystal_map.get_property(channel), dtype=float))
        for key, (channel, label, units) in _SCALAR_CHANNELS.items()
        if key in channels
    }
    if quality_channels or diameters.size:
        result = replace(
            result,
            figures=(
                scan_quality_figure(
                    quality_channels,
                    confidence_threshold=confidence_threshold,
                    diameters_um=diameters,
                ),
            ),
        )
    return result.to_json()
