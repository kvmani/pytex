"""Picked spots, their calibration and the citations every TEM operation gives.

Private part of :mod:`pytex.app.services.tem`, which imports it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pytex.app.errors import InvalidInputError
from pytex.app.registry import (
    ChoiceParameter,
    NumberParameter,
)

_CITATION_HIRSCH = (
    "Hirsch et al., Electron Microscopy of Thin Crystals (1965), appendix on zone-axis patterns."
)


_CITATION_WILLIAMS = "Williams & Carter, Transmission Electron Microscopy, 2nd ed., chapters 16-18."


_CITATION_EDINGTON = "Edington, Practical Electron Microscopy in Materials Science (1975)."


_CITATION_KIKUCHI = (
    "Kikuchi, Japanese Journal of Physics 5 (1928), 83 - the diffuse-scattering origin of the "
    "band pattern."
)


_UNIT_OPTIONS = (
    (
        "px",
        "Pixels",
        "Coordinates read off the image. Needs the pixel size as well as the camera constant.",
    ),
    ("mm", "Millimetres", "Coordinates measured on the detector or on a printed plate."),
    (
        "px_scale",
        "Pixels with a measured scale",
        (
            "Coordinates in pixels with the reciprocal scale given directly, as 1 px = "
            "0.05 Å⁻¹. Use this for an image whose detector pitch and camera length are not "
            "known but which carries a scale bar, or which has been calibrated against a "
            "standard."
        ),
    ),
    (
        "reciprocal_angstrom",
        "Å⁻¹ (already calibrated)",
        "Coordinates already converted to reciprocal space; no camera constant is used.",
    ),
)


def _picks(payload: Mapping[str, Any] | None) -> tuple[tuple[float, float], list[dict[str, Any]]]:
    """Split a picker payload into the beam centre and the spots."""

    if not isinstance(payload, Mapping):
        raise InvalidInputError(
            "Pick the transmitted beam and at least two spots.",
            field="picks",
            hint="Click the direct beam first, then two or more reflections.",
        )
    centre_raw = payload.get("centre")
    if not isinstance(centre_raw, Sequence) or len(centre_raw) != 2:
        raise InvalidInputError(
            "The transmitted beam has not been marked.",
            field="picks",
            hint=(
                "The direct beam is the origin every spot is measured from; it is not itself a "
                "reflection."
            ),
        )
    spots_raw = payload.get("spots") or []
    if not isinstance(spots_raw, Sequence) or len(spots_raw) < 2:
        raise InvalidInputError(
            "At least two spots are needed to index a pattern.",
            field="picks",
            hint=(
                "Two non-collinear reflections are the minimum that fixes a zone axis. Pick the "
                "two shortest ones you trust."
            ),
        )
    spots: list[dict[str, Any]] = []
    for index, entry in enumerate(spots_raw):
        if not isinstance(entry, Mapping):
            raise InvalidInputError(f"Spot {index + 1} is malformed.", field="picks")
        spots.append(
            {
                "x": float(entry["x"]),
                "y": float(entry["y"]),
                "intensity": (
                    None if entry.get("intensity") is None else float(entry["intensity"])
                ),
                "label": entry.get("label"),
            }
        )
    return (float(centre_raw[0]), float(centre_raw[1])), spots


def measured_pattern_from_picks(
    request: Mapping[str, Any],
) -> tuple[Any, tuple[float, float], list[dict[str, Any]]]:
    """Build a :class:`MeasuredSAEDPattern` from a picker payload and calibration.

    Kept as a named function rather than inlined because the solver and any
    future re-solve, refine, or export path must all interpret a set of picks the
    same way; two readings of one calibration is exactly how a pattern comes to
    be indexed against a camera constant nobody set.
    """

    from pytex.diffraction.solving import MeasuredSAEDPattern, MeasuredSpot, PatternCalibration

    centre, spots = _picks(request.get("picks"))
    units = str(request["units"])
    camera_constant = request.get("camera_constant_mm_angstrom")
    pixel_size = request.get("pixel_size_mm")

    if units == "px_scale":
        # A directly measured scale states the *ratio* the camera equation
        # exists to supply, and states it exactly. Rather than inventing a
        # camera constant and a pixel size whose quotient happens to be right —
        # two fictional numbers that would then be reported as if measured —
        # the coordinates are converted here and handed to the library already
        # calibrated. The picks themselves are returned unchanged, because the
        # overlay geometry is drawn in the pixels the user clicked.
        scale = float(request.get("reciprocal_per_px_angstrom") or 0.0)
        if scale <= 0.0:
            raise InvalidInputError(
                "A pixel scale is needed to turn pixel distance into 1/d.",
                field="reciprocal_per_px_angstrom",
                hint=(
                    "Draw a line of known length on the image with Calibrate, or type the scale "
                    "if you already know it — for example 0.05 Å⁻¹ per pixel."
                ),
            )
        calibration = PatternCalibration(units="reciprocal_angstrom", centre=(0.0, 0.0))
        pattern = MeasuredSAEDPattern(
            name=str(request.get("pattern_name") or "picked pattern"),
            spots=tuple(
                MeasuredSpot(
                    position=(
                        (spot["x"] - centre[0]) * scale,
                        (spot["y"] - centre[1]) * scale,
                    ),
                    intensity=spot["intensity"],
                    label=spot["label"],
                )
                for spot in spots
            ),
            calibration=calibration,
        )
        return pattern, centre, spots

    if units == "px" and not pixel_size:
        raise InvalidInputError(
            "Pixel coordinates need a pixel size to become millimetres.",
            field="pixel_size_mm",
            hint="Read it from the detector specification, or calibrate against a known ring.",
        )
    if units in {"px", "mm"} and not camera_constant:
        raise InvalidInputError(
            "A camera constant is needed to turn detector distance into 1/d.",
            field="camera_constant_mm_angstrom",
            hint=(
                "Use the microscope's calibrated value for this camera length, or derive one "
                "from a spot whose d-spacing you already know."
            ),
        )

    calibration = PatternCalibration(
        units=units,
        centre=centre,
        camera_constant_mm_angstrom=(
            float(camera_constant) if units != "reciprocal_angstrom" and camera_constant else None
        ),
        pixel_size_mm=float(pixel_size) if units == "px" and pixel_size else None,
    )
    pattern = MeasuredSAEDPattern(
        name=str(request.get("pattern_name") or "picked pattern"),
        spots=tuple(
            MeasuredSpot(
                position=(spot["x"], spot["y"]),
                intensity=spot["intensity"],
                label=spot["label"],
            )
            for spot in spots
        ),
        calibration=calibration,
    )
    return pattern, centre, spots


_CALIBRATION_PARAMETERS = (
    ChoiceParameter(
        name="units",
        label="Coordinate units",
        help_text="What the picked coordinates are measured in.",
        options=_UNIT_OPTIONS,
        default="px",
        group="Calibration",
    ),
    NumberParameter(
        name="camera_constant_mm_angstrom",
        label="Camera constant",
        help_text=(
            "The instrument constant L·λ relating a spot's distance from the beam to 1/d: "
            "r = (camera constant) / d. This is the single number that turns a picture into a "
            "measurement, and using a value from the wrong camera length is the most common way "
            "to index a pattern to the wrong phase."
        ),
        units="mm·Å",
        default=180.0,
        minimum=0.0,
        required=False,
        group="Calibration",
        symbol="camera_constant",
        field_width="short",
    ),
    NumberParameter(
        name="pixel_size_mm",
        label="Pixel size",
        help_text="Detector pixel pitch, needed only when the coordinates are in pixels.",
        units="mm",
        default=0.05,
        minimum=0.0,
        required=False,
        group="Calibration",
        field_width="short",
    ),
    NumberParameter(
        name="reciprocal_per_px_angstrom",
        label="Scale",
        help_text=(
            "How much reciprocal space one pixel spans, for coordinates in *pixels with a "
            "measured scale*: 1 px = this many Å⁻¹. It replaces the camera constant and the "
            "pixel size rather than joining them — it is their quotient, and the quotient is "
            "the only thing the camera equation ever uses.\n\n"
            "Set it by drawing a line of known length on the image with **Calibrate**, which is "
            "how an image with a scale bar and no recorded camera length is measured, or type "
            "it if the value is already known."
        ),
        units="Å⁻¹/px",
        default=0.005,
        minimum=0.0,
        required=False,
        group="Calibration",
        field_width="short",
    ),
)
