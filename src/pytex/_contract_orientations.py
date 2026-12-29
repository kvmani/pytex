"""Contracts for rotations, orientations, misorientations, and EBSD pattern-centre,
detector and calibration geometry.

Private part of :mod:`pytex.contracts`, which re-exports its public names.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pytex._contract_crystal import (
    _deserialize_phase,
    _deserialize_symmetry,
    _serialize_phase,
    _serialize_symmetry,
)
from pytex._contract_frames import (
    _as_float_list,
    _base_payload,
    _deserialize_acquisition_geometry,
    _deserialize_calibration_record,
    _deserialize_frame_transform,
    _deserialize_measurement_quality,
    _deserialize_provenance,
    _deserialize_reference_frame,
    _require_schema,
    _serialize_acquisition_geometry,
    _serialize_calibration_record,
    _serialize_frame_transform,
    _serialize_measurement_quality,
    _serialize_provenance,
    _serialize_reference_frame,
)
from pytex.core import (
    EBSDCalibrationGeometry,
    EBSDDetectorGeometry,
    Misorientation,
    Orientation,
    OrientationSet,
    PatternCenter,
    Rotation,
)


def _serialize_rotation(rotation: Rotation) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.rotation"),
        "quaternion_wxyz": _as_float_list(rotation.quaternion),
        "provenance": _serialize_provenance(rotation.provenance),
    }


def _deserialize_rotation(payload: dict[str, Any]) -> Rotation:
    _require_schema(payload, "pytex.core.rotation")
    return Rotation(
        quaternion=np.asarray(payload["quaternion_wxyz"], dtype=np.float64),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_orientation(orientation: Orientation) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.orientation"),
        "rotation": _serialize_rotation(orientation.rotation),
        "crystal_frame": _serialize_reference_frame(orientation.crystal_frame),
        "specimen_frame": _serialize_reference_frame(orientation.specimen_frame),
        "symmetry": None
        if orientation.symmetry is None
        else _serialize_symmetry(orientation.symmetry),
        "phase": None if orientation.phase is None else _serialize_phase(orientation.phase),
        "provenance": _serialize_provenance(orientation.provenance),
    }


def _deserialize_orientation(payload: dict[str, Any]) -> Orientation:
    _require_schema(payload, "pytex.core.orientation")
    phase = None if payload.get("phase") is None else _deserialize_phase(payload["phase"])
    symmetry = None
    if payload.get("symmetry") is not None:
        if phase is not None and payload["phase"]["symmetry"] == payload["symmetry"]:
            symmetry = phase.symmetry
        else:
            symmetry = _deserialize_symmetry(payload["symmetry"])
    return Orientation(
        rotation=_deserialize_rotation(payload["rotation"]),
        crystal_frame=_deserialize_reference_frame(payload["crystal_frame"]),
        specimen_frame=_deserialize_reference_frame(payload["specimen_frame"]),
        symmetry=symmetry,
        phase=phase,
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_misorientation(misorientation: Misorientation) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.misorientation"),
        "rotation": _serialize_rotation(misorientation.rotation),
        "left_symmetry": None
        if misorientation.left_symmetry is None
        else _serialize_symmetry(misorientation.left_symmetry),
        "right_symmetry": None
        if misorientation.right_symmetry is None
        else _serialize_symmetry(misorientation.right_symmetry),
        "provenance": _serialize_provenance(misorientation.provenance),
    }


def _deserialize_misorientation(payload: dict[str, Any]) -> Misorientation:
    _require_schema(payload, "pytex.core.misorientation")
    return Misorientation(
        rotation=_deserialize_rotation(payload["rotation"]),
        left_symmetry=None
        if payload.get("left_symmetry") is None
        else _deserialize_symmetry(payload["left_symmetry"]),
        right_symmetry=None
        if payload.get("right_symmetry") is None
        else _deserialize_symmetry(payload["right_symmetry"]),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_orientation_set(orientations: OrientationSet) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.orientation_set"),
        "quaternions_wxyz": _as_float_list(orientations.quaternions),
        "crystal_frame": _serialize_reference_frame(orientations.crystal_frame),
        "specimen_frame": _serialize_reference_frame(orientations.specimen_frame),
        "symmetry": None
        if orientations.symmetry is None
        else _serialize_symmetry(orientations.symmetry),
        "phase": None if orientations.phase is None else _serialize_phase(orientations.phase),
        "provenance": _serialize_provenance(orientations.provenance),
    }


def _deserialize_orientation_set(payload: dict[str, Any]) -> OrientationSet:
    _require_schema(payload, "pytex.core.orientation_set")
    phase = None if payload.get("phase") is None else _deserialize_phase(payload["phase"])
    symmetry = None
    if payload.get("symmetry") is not None:
        if phase is not None and payload["phase"]["symmetry"] == payload["symmetry"]:
            symmetry = phase.symmetry
        else:
            symmetry = _deserialize_symmetry(payload["symmetry"])
    return OrientationSet(
        quaternions=np.asarray(payload["quaternions_wxyz"], dtype=np.float64),
        crystal_frame=_deserialize_reference_frame(payload["crystal_frame"]),
        specimen_frame=_deserialize_reference_frame(payload["specimen_frame"]),
        symmetry=symmetry,
        phase=phase,
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_pattern_center(center: PatternCenter) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.pattern_center"),
        "x_fraction": center.x_fraction,
        "y_fraction": center.y_fraction,
        "detector_distance_fraction": center.detector_distance_fraction,
        "convention": center.convention,
        "provenance": _serialize_provenance(center.provenance),
    }


def _deserialize_pattern_center(payload: dict[str, Any]) -> PatternCenter:
    _require_schema(payload, "pytex.core.pattern_center")
    return PatternCenter(
        x_fraction=payload["x_fraction"],
        y_fraction=payload["y_fraction"],
        detector_distance_fraction=payload["detector_distance_fraction"],
        convention=payload.get("convention", "fractional_detector"),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_ebsd_detector_geometry(geometry: EBSDDetectorGeometry) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.ebsd_detector_geometry"),
        "detector_frame": _serialize_reference_frame(geometry.detector_frame),
        "pattern_center": _serialize_pattern_center(geometry.pattern_center),
        "detector_distance_mm": geometry.detector_distance_mm,
        "pixel_size_um": list(geometry.pixel_size_um),
        "detector_shape": list(geometry.detector_shape),
        "tilt_degrees": list(geometry.tilt_degrees),
        "calibration_record": None
        if geometry.calibration_record is None
        else _serialize_calibration_record(geometry.calibration_record),
        "measurement_quality": None
        if geometry.measurement_quality is None
        else _serialize_measurement_quality(geometry.measurement_quality),
        "provenance": _serialize_provenance(geometry.provenance),
    }


def _deserialize_ebsd_detector_geometry(payload: dict[str, Any]) -> EBSDDetectorGeometry:
    _require_schema(payload, "pytex.core.ebsd_detector_geometry")
    return EBSDDetectorGeometry(
        detector_frame=_deserialize_reference_frame(payload["detector_frame"]),
        pattern_center=_deserialize_pattern_center(payload["pattern_center"]),
        detector_distance_mm=payload["detector_distance_mm"],
        pixel_size_um=tuple(payload["pixel_size_um"]),
        detector_shape=tuple(payload["detector_shape"]),
        tilt_degrees=tuple(payload.get("tilt_degrees", (0.0, 0.0, 0.0))),
        calibration_record=None
        if payload.get("calibration_record") is None
        else _deserialize_calibration_record(payload["calibration_record"]),
        measurement_quality=None
        if payload.get("measurement_quality") is None
        else _deserialize_measurement_quality(payload["measurement_quality"]),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_ebsd_calibration_geometry(geometry: EBSDCalibrationGeometry) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.ebsd_calibration_geometry"),
        "acquisition_geometry": _serialize_acquisition_geometry(geometry.acquisition_geometry),
        "detector_geometry": _serialize_ebsd_detector_geometry(geometry.detector_geometry),
        "map_to_specimen": None
        if geometry.map_to_specimen is None
        else _serialize_frame_transform(geometry.map_to_specimen),
        "calibration_record": None
        if geometry.calibration_record is None
        else _serialize_calibration_record(geometry.calibration_record),
        "measurement_quality": None
        if geometry.measurement_quality is None
        else _serialize_measurement_quality(geometry.measurement_quality),
        "provenance": _serialize_provenance(geometry.provenance),
    }


def _deserialize_ebsd_calibration_geometry(payload: dict[str, Any]) -> EBSDCalibrationGeometry:
    _require_schema(payload, "pytex.core.ebsd_calibration_geometry")
    return EBSDCalibrationGeometry(
        acquisition_geometry=_deserialize_acquisition_geometry(payload["acquisition_geometry"]),
        detector_geometry=_deserialize_ebsd_detector_geometry(payload["detector_geometry"]),
        map_to_specimen=None
        if payload.get("map_to_specimen") is None
        else _deserialize_frame_transform(payload["map_to_specimen"]),
        calibration_record=None
        if payload.get("calibration_record") is None
        else _deserialize_calibration_record(payload["calibration_record"]),
        measurement_quality=None
        if payload.get("measurement_quality") is None
        else _deserialize_measurement_quality(payload["measurement_quality"]),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )
