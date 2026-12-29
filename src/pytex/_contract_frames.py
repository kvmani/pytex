"""The contract schema version and the payload helpers every contract uses, and the
contracts for provenance, frames, measurement quality, calibration, scattering
and acquisition geometry, and the finite-thickness shape factor.

Private part of :mod:`pytex.contracts`, which re-exports its public names.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np

from pytex.core import (
    IDENTITY_AXIS_VECTORS,
    AcquisitionGeometry,
    CalibrationRecord,
    FrameDomain,
    FrameTransform,
    Handedness,
    MeasurementQuality,
    ProvenanceRecord,
    ReferenceFrame,
    ScatteringSetup,
    as_axis_vectors,
)
from pytex.diffraction import (
    FINITE_THICKNESS_SHAPE_FACTOR_SCHEMA,
    FiniteThicknessShapeFactor,
)

JSON_CONTRACT_SCHEMA_VERSION = "1.0.0"


def _as_float_list(array: np.ndarray) -> list[float] | list[list[float]] | list[list[list[float]]]:
    return cast(
        list[float] | list[list[float]] | list[list[list[float]]],
        np.asarray(array, dtype=np.float64).tolist(),
    )


def _as_int_list(array: np.ndarray) -> list[int] | list[list[int]]:
    return cast(list[int] | list[list[int]], np.asarray(array, dtype=np.int64).tolist())


def _serialize_provenance_record(provenance: ProvenanceRecord) -> dict[str, Any]:
    payload = _serialize_provenance(provenance)
    if payload is None:
        raise TypeError("ProvenanceRecord serialization unexpectedly returned None.")
    return payload


def _require_schema(payload: dict[str, Any], schema_id: str) -> None:
    if payload.get("schema_id") != schema_id:
        raise ValueError(
            f"Expected schema_id '{schema_id}', received '{payload.get('schema_id')}'."
        )
    if payload.get("schema_version") != JSON_CONTRACT_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported schema_version "
            f"'{payload.get('schema_version')}'. Expected '{JSON_CONTRACT_SCHEMA_VERSION}'."
        )


def _base_payload(schema_id: str) -> dict[str, Any]:
    return {"schema_id": schema_id, "schema_version": JSON_CONTRACT_SCHEMA_VERSION}


def _serialize_finite_thickness_shape_factor(
    shape_factor: FiniteThicknessShapeFactor,
) -> dict[str, Any]:
    return {
        **_base_payload(FINITE_THICKNESS_SHAPE_FACTOR_SCHEMA),
        "thickness_angstrom": shape_factor.thickness_angstrom,
    }


def _deserialize_finite_thickness_shape_factor(
    payload: dict[str, Any],
) -> FiniteThicknessShapeFactor:
    _require_schema(payload, FINITE_THICKNESS_SHAPE_FACTOR_SCHEMA)
    return FiniteThicknessShapeFactor(thickness_angstrom=payload["thickness_angstrom"])


def _serialize_provenance(provenance: ProvenanceRecord | None) -> dict[str, Any] | None:
    if provenance is None:
        return None
    return {
        **_base_payload("pytex.core.provenance_record"),
        "source_system": provenance.source_system,
        "source_identifier": provenance.source_identifier,
        "source_path": provenance.source_path,
        "source_version": provenance.source_version,
        "imported_at": provenance.imported_at,
        "metadata": dict(provenance.metadata),
        "notes": list(provenance.notes),
    }


def _deserialize_provenance(payload: dict[str, Any] | None) -> ProvenanceRecord | None:
    if payload is None:
        return None
    _require_schema(payload, "pytex.core.provenance_record")
    return ProvenanceRecord(
        source_system=payload["source_system"],
        source_identifier=payload.get("source_identifier"),
        source_path=payload.get("source_path"),
        source_version=payload.get("source_version"),
        imported_at=payload.get("imported_at"),
        metadata=payload.get("metadata", {}),
        notes=tuple(payload.get("notes", [])),
    )


def _serialize_reference_frame(frame: ReferenceFrame) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.reference_frame"),
        "name": frame.name,
        "domain": frame.domain.value,
        "axes": list(frame.axes),
        "handedness": frame.handedness.value,
        "convention": frame.convention.name,
        "description": frame.description,
        "provenance": _serialize_provenance(frame.provenance),
        "metadata": dict(frame.metadata),
        "axis_vectors": [list(vector) for vector in frame.axis_vectors],
        "axis_descriptions": list(frame.axis_descriptions),
    }


def _deserialize_reference_frame(payload: dict[str, Any]) -> ReferenceFrame:
    """Rebuild a `ReferenceFrame`, tolerating payloads written before axis geometry existed.

    ``axis_vectors`` and ``axis_descriptions`` were added after the first
    contract version. Older payloads omit them, and the defaults applied here
    (the identity triad and no long axis names) reproduce exactly the frame those
    payloads described, so old files keep round-tripping to equal objects.
    """

    _require_schema(payload, "pytex.core.reference_frame")
    return ReferenceFrame(
        name=payload["name"],
        domain=FrameDomain(payload["domain"]),
        axes=tuple(payload["axes"]),
        handedness=Handedness(payload["handedness"]),
        description=payload.get("description", ""),
        provenance=_deserialize_provenance(payload.get("provenance")),
        metadata=payload.get("metadata", {}),
        axis_vectors=as_axis_vectors(payload.get("axis_vectors", IDENTITY_AXIS_VECTORS)),
        axis_descriptions=tuple(payload.get("axis_descriptions", ())),
    )


def _serialize_frame_transform(transform: FrameTransform) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.frame_transform"),
        "source": _serialize_reference_frame(transform.source),
        "target": _serialize_reference_frame(transform.target),
        "rotation_matrix": _as_float_list(transform.rotation_matrix),
        "translation_vector": _as_float_list(transform.translation_vector),
        "provenance": _serialize_provenance(transform.provenance),
    }


def _deserialize_frame_transform(payload: dict[str, Any]) -> FrameTransform:
    _require_schema(payload, "pytex.core.frame_transform")
    return FrameTransform(
        source=_deserialize_reference_frame(payload["source"]),
        target=_deserialize_reference_frame(payload["target"]),
        rotation_matrix=np.asarray(payload["rotation_matrix"], dtype=np.float64),
        translation_vector=np.asarray(payload["translation_vector"], dtype=np.float64),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_measurement_quality(record: MeasurementQuality) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.measurement_quality"),
        "confidence": record.confidence,
        "valid_fraction": record.valid_fraction,
        "masked_fraction": record.masked_fraction,
        "uncertainty": dict(record.uncertainty),
        "flags": list(record.flags),
        "provenance": _serialize_provenance(record.provenance),
    }


def _deserialize_measurement_quality(payload: dict[str, Any]) -> MeasurementQuality:
    _require_schema(payload, "pytex.core.measurement_quality")
    return MeasurementQuality(
        confidence=payload.get("confidence"),
        valid_fraction=payload.get("valid_fraction"),
        masked_fraction=payload.get("masked_fraction"),
        uncertainty=payload.get("uncertainty", {}),
        flags=tuple(payload.get("flags", [])),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_calibration_record(record: CalibrationRecord) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.calibration_record"),
        "source": record.source,
        "status": record.status,
        "residual_error": record.residual_error,
        "parameter_uncertainty": dict(record.parameter_uncertainty),
        "notes": list(record.notes),
        "provenance": _serialize_provenance(record.provenance),
    }


def _deserialize_calibration_record(payload: dict[str, Any]) -> CalibrationRecord:
    _require_schema(payload, "pytex.core.calibration_record")
    return CalibrationRecord(
        source=payload["source"],
        status=payload.get("status", "nominal"),
        residual_error=payload.get("residual_error"),
        parameter_uncertainty=payload.get("parameter_uncertainty", {}),
        notes=tuple(payload.get("notes", [])),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_scattering_setup(setup: ScatteringSetup) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.scattering_setup"),
        "laboratory_frame": _serialize_reference_frame(setup.laboratory_frame),
        "radiation_type": setup.radiation_type,
        "incident_beam_direction": _as_float_list(setup.incident_beam_direction),
        "wavelength_angstrom": setup.wavelength_angstrom,
        "beam_energy_kev": setup.beam_energy_kev,
        "scattering_mode": setup.scattering_mode,
        "provenance": _serialize_provenance(setup.provenance),
    }


def _deserialize_scattering_setup(payload: dict[str, Any]) -> ScatteringSetup:
    _require_schema(payload, "pytex.core.scattering_setup")
    return ScatteringSetup(
        laboratory_frame=_deserialize_reference_frame(payload["laboratory_frame"]),
        radiation_type=payload.get("radiation_type", "electron"),
        incident_beam_direction=np.asarray(payload["incident_beam_direction"], dtype=np.float64),
        wavelength_angstrom=payload.get("wavelength_angstrom"),
        beam_energy_kev=payload.get("beam_energy_kev"),
        scattering_mode=payload.get("scattering_mode", "elastic"),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_acquisition_geometry(geometry: AcquisitionGeometry) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.acquisition_geometry"),
        "specimen_frame": _serialize_reference_frame(geometry.specimen_frame),
        "modality": geometry.modality,
        "map_frame": None
        if geometry.map_frame is None
        else _serialize_reference_frame(geometry.map_frame),
        "detector_frame": None
        if geometry.detector_frame is None
        else _serialize_reference_frame(geometry.detector_frame),
        "laboratory_frame": None
        if geometry.laboratory_frame is None
        else _serialize_reference_frame(geometry.laboratory_frame),
        "reciprocal_frame": None
        if geometry.reciprocal_frame is None
        else _serialize_reference_frame(geometry.reciprocal_frame),
        "specimen_to_map": None
        if geometry.specimen_to_map is None
        else _serialize_frame_transform(geometry.specimen_to_map),
        "specimen_to_detector": None
        if geometry.specimen_to_detector is None
        else _serialize_frame_transform(geometry.specimen_to_detector),
        "specimen_to_laboratory": None
        if geometry.specimen_to_laboratory is None
        else _serialize_frame_transform(geometry.specimen_to_laboratory),
        "laboratory_to_reciprocal": None
        if geometry.laboratory_to_reciprocal is None
        else _serialize_frame_transform(geometry.laboratory_to_reciprocal),
        "calibration_record": None
        if geometry.calibration_record is None
        else _serialize_calibration_record(geometry.calibration_record),
        "measurement_quality": None
        if geometry.measurement_quality is None
        else _serialize_measurement_quality(geometry.measurement_quality),
        "metadata": dict(geometry.metadata),
        "provenance": _serialize_provenance(geometry.provenance),
    }


def _deserialize_acquisition_geometry(payload: dict[str, Any]) -> AcquisitionGeometry:
    _require_schema(payload, "pytex.core.acquisition_geometry")
    return AcquisitionGeometry(
        specimen_frame=_deserialize_reference_frame(payload["specimen_frame"]),
        modality=payload.get("modality", "generic"),
        map_frame=None
        if payload.get("map_frame") is None
        else _deserialize_reference_frame(payload["map_frame"]),
        detector_frame=None
        if payload.get("detector_frame") is None
        else _deserialize_reference_frame(payload["detector_frame"]),
        laboratory_frame=None
        if payload.get("laboratory_frame") is None
        else _deserialize_reference_frame(payload["laboratory_frame"]),
        reciprocal_frame=None
        if payload.get("reciprocal_frame") is None
        else _deserialize_reference_frame(payload["reciprocal_frame"]),
        specimen_to_map=None
        if payload.get("specimen_to_map") is None
        else _deserialize_frame_transform(payload["specimen_to_map"]),
        specimen_to_detector=None
        if payload.get("specimen_to_detector") is None
        else _deserialize_frame_transform(payload["specimen_to_detector"]),
        specimen_to_laboratory=None
        if payload.get("specimen_to_laboratory") is None
        else _deserialize_frame_transform(payload["specimen_to_laboratory"]),
        laboratory_to_reciprocal=None
        if payload.get("laboratory_to_reciprocal") is None
        else _deserialize_frame_transform(payload["laboratory_to_reciprocal"]),
        calibration_record=None
        if payload.get("calibration_record") is None
        else _deserialize_calibration_record(payload["calibration_record"]),
        measurement_quality=None
        if payload.get("measurement_quality") is None
        else _deserialize_measurement_quality(payload["measurement_quality"]),
        metadata=payload.get("metadata", {}),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )
