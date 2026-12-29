"""The row builders of the EBSD scan summary, one per section of the report.

Acquisition, quality channels, confidence-index population, phases and
microstructure each add their rows through one callback. The scan-summary
operation that calls them is registered in :mod:`pytex.app.services.ebsd`;
these are its private helpers.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from pytex.ebsd import GrainBoundaryNetwork


#: Scalar channels a map can be coloured or modulated by. The key is the request
#: value; the tuple is (channel name on the CrystalMap, label, unit).
_SCALAR_CHANNELS = {
    "confidence_index": ("confidence_index", "Confidence index", ""),
    "fit": ("fit", "Fit", "°"),
    "image_quality": ("image_quality", "Image quality", ""),
}


def _channel_statistics(values: np.ndarray) -> dict[str, float] | None:
    """Mean, spread and extremes of one measured channel, ignoring absent points."""

    finite = np.asarray(values, dtype=float).reshape(-1)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return None
    return {
        "count": int(finite.size),
        "mean": float(np.mean(finite)),
        "median": float(np.median(finite)),
        "std": float(np.std(finite)),
        "minimum": float(np.min(finite)),
        "maximum": float(np.max(finite)),
        "p05": float(np.percentile(finite, 5.0)),
        "p95": float(np.percentile(finite, 95.0)),
    }


# One row of the scan-summary table: group, metric, value, note.
_AddRow = Callable[[str, str, Any, str], None]


def _acquisition_rows(
    add: _AddRow,
    *,
    summary: Mapping[str, Any],
    points: int,
    source_count: int | None,
    omitted_count: int | None,
    skipped_count: int | None,
    grid_label: str,
) -> None:
    """Rows describing what was measured: record counts, grid, step, area, frame."""

    step = summary.get("step_sizes")
    grid_shape = summary.get("grid_shape")
    if source_count is not None:
        add(
            "Acquisition",
            "Source scan records",
            f"{source_count:,}",
            "Positions listed in the input file, including rows marked unindexed or skipped.",
        )
    add(
        "Acquisition",
        "Retained orientations",
        f"{points:,}",
        "Orientations used to calculate phases and grains, regardless of the confidence cut-off.",
    )
    if omitted_count is not None:
        add(
            "Acquisition",
            "Omitted scan records",
            f"{omitted_count:,}",
            "Rows the importer removed before building the orientation map.",
        )
    if skipped_count:
        add(
            "Acquisition",
            "Skipped records",
            f"{skipped_count:,}",
            "The subset of omitted records marked as skipped in the input.",
        )
    add(
        "Acquisition",
        "Grid",
        (
            f"{grid_label}, {grid_shape[0]} x {grid_shape[1]}"
            if grid_shape
            else grid_label
        ),
        "The sampling topology. A hexagonal grid has six first neighbours, a square four.",
    )
    if step:
        add(
            "Acquisition",
            "Step size",
            " x ".join(f"{float(value):.4g}" for value in step) + " um",
            "The distance between measurements: the finest microstructure that can be resolved.",
        )
        if grid_shape and len(grid_shape) == 2 and len(step) >= 2:
            width = float(step[0]) * float(grid_shape[1])
            height = float(step[1]) * float(grid_shape[0])
            add(
                "Acquisition",
                "Scanned area",
                f"{width:.4g} x {height:.4g} um ({width * height:.4g} um2)",
                "How much material the statistics below are drawn from.",
            )
    add(
        "Acquisition",
        "Specimen frame",
        str(summary["specimen_frame"]),
        "The frame every orientation and every specimen direction is expressed in.",
    )


def _quality_channel_rows(add: _AddRow, crystal_map: Any) -> dict[str, dict[str, Any]]:
    """One row per indexing-quality channel present, with robust statistics."""

    channels: dict[str, dict[str, Any]] = {}
    for key, (channel, label, units) in _SCALAR_CHANNELS.items():
        if channel not in crystal_map.property_names:
            continue
        statistics = _channel_statistics(crystal_map.get_property(channel))
        if statistics is None:
            continue
        channels[key] = {"label": label, "units": units, **statistics}
        unit_text = f" {units}" if units else ""
        add(
            "Indexing quality",
            f"{label}, mean",
            f"{statistics['mean']:.4g}{unit_text}",
            f"Median {statistics['median']:.4g}, 5th to 95th percentile "
            f"{statistics['p05']:.4g} to {statistics['p95']:.4g}.",
        )
    return channels


def _confidence_rows(
    add: _AddRow, crystal_map: Any, confidence_threshold: float
) -> tuple[int, int, float | None, str]:
    """The confidence-index filter: eligible and passing counts, fraction, and its row."""

    ci_eligible = ci_passing = 0
    if "confidence_index" in crystal_map.property_names:
        confidence = np.asarray(crystal_map.get_property("confidence_index"), dtype=float)
        finite = confidence[np.isfinite(confidence)]
        ci_eligible = int(finite.size)
        ci_passing = int(np.count_nonzero(finite >= confidence_threshold))
    ci_fraction = ci_passing / ci_eligible if ci_eligible else None
    ci_count = f"{ci_passing:,} of {ci_eligible:,}"
    add(
        "Indexing quality",
        f"CI at or above {confidence_threshold:g}",
        f"{ci_count} ({100.0 * ci_fraction:.2f} %)" if ci_fraction is not None else "Unavailable",
        (
            "The denominator counts retained orientations with a finite confidence index."
            if ci_eligible
            else "No retained orientations have a finite confidence index."
        ),
    )
    return ci_eligible, ci_passing, ci_fraction, ci_count


def _phase_rows(add: _AddRow, crystal_map: Any, points: int) -> list[dict[str, Any]]:
    """Point count, fraction and point group of every phase."""

    phases = []
    for name, count in crystal_map.phase_summary().items():
        fraction = float(count) / float(points) if points else 0.0
        phases.append({"name": name, "points": int(count), "fraction": fraction})
        add(
            "Phases",
            name,
            f"{count:,} points ({100.0 * fraction:.2f} %)",
            "Point count and fraction of retained orientations assigned to this phase.",
        )
    for phase_entry in crystal_map.resolved_phase_entries:
        add(
            "Phases",
            f"{phase_entry.name}, point group",
            str(phase_entry.point_group),
            "The symmetry every misorientation and every IPF colour is reduced by.",
        )
    return phases


def _microstructure_rows(
    add: _AddRow,
    segmentation: Any,
    *,
    threshold: float,
    high_angle: float,
    resolved: bool,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Grain count, size, orientation spread and boundary length at this threshold.

    Returns the equivalent diameters (empty unless the grid has two step sizes),
    the finite GOS values, the total boundary length and its high-angle part.
    """

    diameters = np.asarray(
        list(segmentation.grain_equivalent_diameters().values()) if resolved else [],
        dtype=float,
    )
    gos = np.asarray(segmentation.gos_map_deg(), dtype=float).reshape(-1)
    network = segmentation.boundary_network(high_angle_threshold_deg=high_angle)
    lengths = np.asarray([segment.length for segment in network.segments], dtype=float)
    high_angle_length = float(lengths[_high_angle_mask(network)].sum())
    total_length = float(lengths.sum())

    add(
        "Microstructure",
        "Grains",
        f"{len(segmentation.grains):,}",
        f"At a {threshold:g} deg grain threshold. Lower it and subgrains become grains.",
    )
    if diameters.size:
        add(
            "Microstructure",
            "Equivalent diameter, mean",
            f"{float(np.mean(diameters)):.4g} um",
            f"Median {float(np.median(diameters)):.4g} um, largest "
            f"{float(np.max(diameters)):.4g} um. The circle of equal area.",
        )
    finite_gos = gos[np.isfinite(gos)]
    if finite_gos.size:
        add(
            "Microstructure",
            "Grain orientation spread, mean",
            f"{float(np.mean(finite_gos)):.4g} deg",
            "Mean deviation of a grain's points from its own reference orientation: how "
            "deformed the grains are.",
        )
    if total_length > 0.0:
        add(
            "Microstructure",
            "Boundary length",
            f"{total_length:.4g} um",
            f"{100.0 * high_angle_length / total_length:.2f} % of it at or above "
            f"{high_angle:g} deg.",
        )
    return diameters, finite_gos, total_length, high_angle_length


def _high_angle_mask(network: GrainBoundaryNetwork) -> np.ndarray:
    return np.array(
        [
            segment.classify(high_angle_threshold_deg=network.high_angle_threshold_deg)
            == "high_angle"
            for segment in network.segments
        ],
        dtype=bool,
    )
