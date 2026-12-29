# ruff: noqa: RUF001
"""The colour field, grain and boundary rows, summary and notes of a map result.

Private part of :mod:`pytex.app.services.ebsd`, which imports it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pytex.app.errors import UnsupportedRequestError
from pytex.app.logbook import APP_LOG
from pytex.app.services._ebsd_summary_rows import (
    _SCALAR_CHANNELS,
    _high_angle_mask,
)

if TYPE_CHECKING:
    from pytex.ebsd import GrainBoundaryNetwork
from pytex.app.services._ebsd_inputs import _grain_colours, _Raster, _scalar_to_rgb


def _colouring_title(request: dict[str, Any]) -> str:
    titles = {
        "ipf": f"IPF-{request['ipf_direction']} map",
        "grain": "Grain map",
        "grod": "GROD map",
        "kam": "KAM map",
        "confidence_index": "Confidence-index map",
        "fit": "Fit map",
        "image_quality": "Image-quality map",
    }
    return titles.get(str(request["colouring"]), "Orientation map")


def _colour_field(
    request: dict[str, Any],
    crystal_map: Any,
    segmentation: Any,
    kam: np.ndarray,
    grod: np.ndarray,
    ipf_colors: Any,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    """Colour every point, and report the range a scalar colouring stands for."""

    colouring = str(request["colouring"])
    colour_map = str(request["colour_map"])

    if colouring == "ipf":
        count = len(crystal_map.orientations)
        # Narrated because a wait nobody explained reads as a hang. The cost is
        # the symmetry reduction: every direction is folded into the
        # fundamental sector, which pytex.core.symmetry does for the whole map
        # in one blocked pass over the symmetry orbit.
        APP_LOG.info(
            f"Folding {count} orientations into the fundamental sector for IPF-"
            f"{request['ipf_direction']} colouring.",
            source="ebsd.map",
        )
        direction = str(request["ipf_direction"])
        if crystal_map.is_multiphase:
            colours = np.zeros((count, 3), dtype=float)
            for phase in crystal_map.phase_entries:
                mask = crystal_map.phase_mask(phase.phase_id)
                if np.any(mask):
                    phase_map = crystal_map.select_phase(phase.phase_id)
                    colours[mask] = ipf_colors(phase_map.orientations, direction=direction)
        else:
            colours = np.asarray(
                ipf_colors(crystal_map.orientations, direction=direction), dtype=float
            )
        return np.clip(np.rint(colours * 255.0), 0, 255).astype(np.uint8), None
    if colouring == "grain":
        labels = np.asarray(segmentation.labels, dtype=np.int64).reshape(-1)
        return _grain_colours(labels), None

    if colouring == "grod":
        values, label, units = grod, "GROD", "°"
    elif colouring == "kam":
        values, label, units = kam, "KAM", "°"
    else:
        channel, label, units = _SCALAR_CHANNELS[colouring]
        try:
            values = np.asarray(crystal_map.get_property(channel), dtype=float).reshape(-1)
        except KeyError as error:
            raise UnsupportedRequestError(
                f"This dataset carries no {label.lower()} channel.",
                details={"field": "colouring"},
                hint=f"Available channels: {', '.join(crystal_map.property_names) or 'none'}.",
            ) from error

    rgb, low, high = _scalar_to_rgb(values, colour_map=colour_map)
    return rgb, {
        "label": label,
        "units": units,
        "minimum": low,
        "maximum": high,
        "colour_map": colour_map,
    }


def _modulate(request: dict[str, Any], crystal_map: Any, rgb: np.ndarray) -> np.ndarray:
    """Darken the colours by a scalar channel, keeping their hue."""

    choice = str(request["modulate_by"])
    if choice == "none":
        return rgb
    channel, label, _units = _SCALAR_CHANNELS[choice]
    try:
        values = np.asarray(crystal_map.get_property(channel), dtype=float).reshape(-1)
    except KeyError as error:
        raise UnsupportedRequestError(
            f"This dataset carries no {label.lower()} channel to modulate by.",
            details={"field": "modulate_by"},
            hint=f"Available channels: {', '.join(crystal_map.property_names) or 'none'}.",
        ) from error

    finite = values[np.isfinite(values)]
    low = float(finite.min()) if finite.size else 0.0
    high = float(finite.max()) if finite.size else 1.0
    span = high - low
    quality = np.full_like(values, 1.0) if span <= 0.0 else (values - low) / span
    if choice == "fit":
        # Fit is an error: a large value is a *worse* measurement, so the scale
        # inverts. Modulating by it directly would darken exactly the pixels
        # that were indexed best.
        quality = 1.0 - quality
    floor = float(request["modulation_floor"])
    weight = floor + (1.0 - floor) * np.nan_to_num(quality, nan=0.0)
    APP_LOG.info(
        f"Modulating brightness by {label.lower()} over {low:.3g} to {high:.3g}.",
        source="ebsd.map",
    )
    return np.clip(np.rint(rgb.astype(float) * weight[:, None]), 0, 255).astype(np.uint8)


def _grain_orientation_rows(crystal_map: Any, segmentation: Any) -> dict[int, dict[str, Any]]:
    """Each grain's mean orientation as Bunge angles, and the phase it belongs to.

    Purpose
    -------
    Closing the loop from the map. The measured-pair operations take two
    orientations as Euler angles and two phases; without this a user reads six
    numbers off one screen and types them into another, which is exactly the
    kind of hand transcription this repository refuses everywhere else.

    What the numbers are, precisely
    -------------------------------
    The mean is the symmetry-aware average over the grain's member points
    (`GrainSegmentation.grain_mean_orientation`), **not** the reference point
    GROD is measured against — that one is a single measured orientation chosen
    as representative, and averaging is the right operation for handing a grain
    to a relationship calculation. The angles are Bunge (ZXZ), which is what
    every EBSD vendor exports and what the measured-pair operations default to.

    The grain-orientation spread travels with them in the same table row. That
    is deliberate: a mean has no scatter of its own, so a relationship computed
    from two means would report a residual of zero however noisy the two grains
    are, and the spread is the only honest measure of what that zero conceals.
    """

    from pytex.core.representations import quaternions_to_euler_angles

    entries = tuple(crystal_map.phase_entries or ())
    phase_ids = crystal_map.phase_ids
    rows: dict[int, dict[str, Any]] = {}
    for grain in segmentation.grains:
        mean = segmentation.grain_mean_orientation(grain)
        angles = quaternions_to_euler_angles(
            np.asarray(mean.rotation.quaternion, dtype=float)[None, :], degrees=True
        )[0]
        name: str | None = None
        if phase_ids is not None and entries:
            # A multiphase map carries a phase per point; a grain does not cross
            # a phase boundary, so its first member names the whole grain.
            members = np.asarray(grain.member_indices, dtype=np.int64)
            identifier = int(np.asarray(phase_ids, dtype=np.int64)[members][0])
            match = next(
                (entry for entry in entries if int(entry.phase_id) == identifier), None
            )
            name = None if match is None else str(match.name)
        elif entries:
            name = str(entries[0].name)
        elif crystal_map.orientations.phase is not None:
            name = str(crystal_map.orientations.phase.name)
        rows[int(grain.grain_id)] = {
            "mean_phi1_deg": float(angles[0]),
            "mean_Phi_deg": float(angles[1]),
            "mean_phi2_deg": float(angles[2]),
            "phase_name": name,
        }
    return rows


def _grain_rows(crystal_map: Any, segmentation: Any, kam: np.ndarray) -> list[dict[str, Any]]:
    """One row per grain, largest first."""

    spreads = segmentation.grain_orientation_spread_deg()
    orientations = _grain_orientation_rows(crystal_map, segmentation)
    steps = crystal_map.step_sizes
    areas = segmentation.grain_areas() if steps is not None and len(steps) == 2 else {}
    rows = []
    for grain in segmentation.grains:
        members = np.asarray(grain.member_indices, dtype=np.int64)
        grain_kam = kam[members]
        finite_kam = grain_kam[np.isfinite(grain_kam)]
        area = areas.get(grain.grain_id, float(grain.size))
        rows.append(
            {
                "grain_id": int(grain.grain_id),
                "size": int(grain.size),
                "area_um2": area,
                "equivalent_diameter_um": float(2.0 * np.sqrt(area / np.pi)),
                "grain_orientation_spread_deg": float(spreads.get(int(grain.grain_id), 0.0)),
                "mean_kam_deg": float(finite_kam.mean()) if finite_kam.size else None,
                "kam_defined_count": int(finite_kam.size),
                **orientations[int(grain.grain_id)],
            }
        )
    rows.sort(key=lambda row: row["size"], reverse=True)
    return rows


def _boundary_rows(network: GrainBoundaryNetwork) -> list[dict[str, Any]]:
    """Low- and high-angle boundary totals, by length rather than by count.

    By length, because that is the quantity a boundary-character distribution is
    defined on: counting segments weights a boundary by how finely the grid
    happened to sample it.
    """

    if not network.segments:
        return []
    angles = np.array([segment.misorientation_deg for segment in network.segments], dtype=float)
    lengths = np.array([segment.length for segment in network.segments], dtype=float)
    total = float(lengths.sum())
    high_angle = network.high_angle_threshold_deg
    is_high = _high_angle_mask(network)
    rows = []
    for character, mask in (("Low-angle", ~is_high), ("High-angle", is_high)):
        selected = lengths[mask]
        rows.append(
            {
                "character": f"{character} (<{high_angle:g}°)"
                if character == "Low-angle"
                else f"{character} (≥{high_angle:g}°)",
                "count": int(mask.sum()),
                "length_um": float(selected.sum()),
                "fraction": float(selected.sum() / total) if total > 0.0 else 0.0,
                "mean_misorientation_deg": float(angles[mask].mean()) if mask.any() else 0.0,
            }
        )
    return rows


def _summary(
    request: dict[str, Any],
    entry: Any,
    crystal_map: Any,
    segmentation: Any,
    network: Any,
    scale: dict[str, Any] | None,
    kam: np.ndarray,
    grod: np.ndarray,
) -> str:
    raster = _Raster(crystal_map)
    step = float((crystal_map.step_sizes or (1.0, 1.0))[0])
    threshold = float(request["grain_threshold_deg"])
    extent = raster.extent_um()
    shape = (
        f"{raster.rows}×{raster.cols} points"
        if raster.placement is None
        else f"{len(crystal_map.orientations)} points on a staggered scan"
    )
    parts = [
        f"{shape} at a {step:g} µm step, covering "
        f"{extent[2] - extent[0]:g} × {extent[3] - extent[1]:g} µm. "
        f"{len(segmentation.grains)} grains at a {threshold:g}° threshold, with "
        f"{network.count} boundary segments whose mean misorientation is "
        f"{network.mean_misorientation_deg:.2f}°."
    ]
    if scale is not None:
        parts.append(
            f"The colour runs from {scale['minimum']:.4g} to {scale['maximum']:.4g}"
            f"{scale['units']} of {scale['label']}."
        )
    elif str(request["colouring"]) == "ipf":
        parts.append(
            f"Colour is IPF along {request['ipf_direction']}, folded into each phase's fundamental "
            "sector so symmetrically equivalent orientations share a colour."
        )
    elif str(request["colouring"]) == "grain":
        parts.append("Colour is grain identity, one arbitrary hue per grain.")
    finite_kam = kam[np.isfinite(kam)]
    if finite_kam.size:
        parts.append(
            f"KAM averages {finite_kam.mean():.3f}° and reaches {finite_kam.max():.3f}° "
            f"over {finite_kam.size:,} points with admissible neighbours."
        )
    undefined_count = kam.size - finite_kam.size
    if undefined_count:
        parts.append(
            f"KAM is undefined at {undefined_count:,} points without admissible neighbours."
        )
    parts.append(f"GROD reaches {grod.max():.3f}°.")
    modulation = str(request["modulate_by"])
    if modulation != "none":
        parts.append(f"Brightness is modulated by {_SCALAR_CHANNELS[modulation][1].lower()}.")
    return " ".join(parts)


def _notes(request: dict[str, Any], entry: Any) -> tuple[str, ...]:
    notes = [
        f"Known answer for this dataset: {entry.known_answer}",
        "This is a constructed microstructure, not a measurement. It carries no detector "
        "geometry and no indexing step; its value is that the answer is known before the "
        "calculation runs.",
    ]
    if str(request["colouring"]) == "ipf":
        notes.append(
            "IPF colour is defined only up to the crystal symmetry, and the colour key belongs to "
            "the point group. Maps of two different point groups are not colour-comparable, and "
            "one direction alone does not fix an orientation — X, Y and Z together do."
        )
    if str(request["colouring"]) == "kam":
        notes.append(
            f"Neighbour pairs above {float(request['kam_threshold_deg']):g}° are excluded from the "
            "average, so grain boundaries do not leak into the intragranular field. Raising that "
            "threshold above the grain threshold makes boundary pixels report the boundary."
        )
    if str(request["colouring"]) == "grod":
        notes.append(
            "GROD is measured from each grain's own reference orientation, so it falls to zero at "
            "that point and rises away from it in every direction — it is a deviation, not a ramp."
        )
    if str(request["modulate_by"]) == "fit":
        notes.append(
            "Fit is an error, so the modulation scale is inverted: a large fit darkens the pixel."
        )
    return tuple(notes)
