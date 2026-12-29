"""Versioned JSON contracts for the canonical data model.

:func:`to_json_contract` and :func:`from_json_contract` serialize frames,
symmetry, lattices, phases, orientations, patterns and other stable objects
to JSON payloads that carry a schema id and version; reading one back
re-runs every construction-time check, so a tampered payload is refused.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np

from pytex.core import (
    IDENTITY_AXIS_VECTORS,
    AcquisitionGeometry,
    AtomicSite,
    Basis,
    BasisKind,
    CalibrationRecord,
    CrystalDirection,
    CrystalPlane,
    EBSDCalibrationGeometry,
    EBSDDetectorGeometry,
    FrameDomain,
    FrameTransform,
    Handedness,
    Lattice,
    MeasurementQuality,
    MillerBravaisDirection,
    MillerBravaisPlane,
    MillerDirection,
    MillerDirectionSet,
    MillerIndex,
    MillerPlane,
    MillerPlaneSet,
    Misorientation,
    Orientation,
    OrientationRelationship,
    OrientationSet,
    PatternCenter,
    Phase,
    PhaseTransformationRecord,
    ProvenanceRecord,
    ReciprocalLatticeVector,
    ReferenceFrame,
    Rotation,
    ScatteringSetup,
    SpaceGroupSpec,
    SymmetrySpec,
    TransformationVariant,
    UnitCell,
    ZoneAxis,
    as_axis_vectors,
)
from pytex.diffraction import (
    FINITE_THICKNESS_SHAPE_FACTOR_SCHEMA,
    DiffractionGeometry,
    DiffractionPattern,
    FiniteThicknessShapeFactor,
    MeasuredPowderPattern,
    PowderPattern,
    PowderPatternComparison,
    PowderReflection,
    RadiationSpec,
    SAEDPattern,
    SAEDSpot,
)
from pytex.ebsd import CrystalMap, CrystalMapPhase, TextureReport
from pytex.texture import (
    ODF,
    ODF_COMPONENT_FIT_SCHEMA,
    HarmonicBasisTerm,
    HarmonicODF,
    InversePoleFigure,
    KernelSpec,
    ODFComponentFit,
    ODFInversionReport,
    PoleFigure,
    PoleFigureDefocusCalibration,
    PoleFigureSampling,
    TextureComponent,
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


def _serialize_symmetry(symmetry: SymmetrySpec) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.symmetry_spec"),
        "name": symmetry.name,
        "point_group": symmetry.point_group,
        "specimen_symmetry": symmetry.specimen_symmetry,
        "reference_frame": None
        if symmetry.reference_frame is None
        else _serialize_reference_frame(symmetry.reference_frame),
        "operators": _as_float_list(symmetry.operators),
        "setting_rotation": None
        if symmetry.setting_rotation is None
        else _as_float_list(symmetry.setting_rotation),
        "provenance": _serialize_provenance(symmetry.provenance),
    }


def _deserialize_symmetry(payload: dict[str, Any]) -> SymmetrySpec:
    _require_schema(payload, "pytex.core.symmetry_spec")
    point_group = payload["point_group"]
    operators = np.asarray(payload["operators"], dtype=np.float64)
    setting = payload.get("setting_rotation")
    if "setting_rotation" not in payload:
        # A legacy named setting is recoverable if its stored rotations agree.
        # A general setting cannot be inferred from the proper subgroup alone.
        try:
            named = SymmetrySpec.from_point_group(point_group)
        except ValueError:
            pass  # Discretized specimen symmetries need no crystallographic setting.
        else:
            if (
                named.setting_rotation is not None
                and operators.shape == named.operators.shape
                and np.allclose(operators, named.operators, rtol=0.0, atol=1e-8)
            ):
                setting = named.setting_rotation
    return SymmetrySpec(
        name=payload["name"],
        point_group=point_group,
        operators=operators,
        specimen_symmetry=payload.get("specimen_symmetry"),
        reference_frame=None
        if payload.get("reference_frame") is None
        else _deserialize_reference_frame(payload["reference_frame"]),
        provenance=_deserialize_provenance(payload.get("provenance")),
        setting_rotation=None if setting is None else np.asarray(setting, dtype=np.float64),
    )


def _serialize_space_group(space_group: SpaceGroupSpec) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.space_group_spec"),
        "symbol": space_group.symbol,
        "number": space_group.number,
        "reference_frame": _serialize_reference_frame(space_group.reference_frame),
        "setting": space_group.setting,
        "crystal_system": space_group.crystal_system,
        "provenance": _serialize_provenance(space_group.provenance),
    }


def _deserialize_space_group(payload: dict[str, Any]) -> SpaceGroupSpec:
    _require_schema(payload, "pytex.core.space_group_spec")
    return SpaceGroupSpec(
        symbol=payload["symbol"],
        number=int(payload["number"]),
        reference_frame=_deserialize_reference_frame(payload["reference_frame"]),
        setting=payload.get("setting"),
        crystal_system=payload.get("crystal_system"),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_basis(basis: Basis) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.basis"),
        "frame": _serialize_reference_frame(basis.frame),
        "kind": basis.kind.value,
        "matrix": _as_float_list(basis.matrix),
        "unit": basis.unit,
    }


def _deserialize_basis(payload: dict[str, Any]) -> Basis:
    _require_schema(payload, "pytex.core.basis")
    return Basis(
        frame=_deserialize_reference_frame(payload["frame"]),
        kind=BasisKind(payload["kind"]),
        matrix=np.asarray(payload["matrix"], dtype=np.float64),
        unit=payload.get("unit", "angstrom"),
    )


def _serialize_lattice(lattice: Lattice) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.lattice"),
        "a": lattice.a,
        "b": lattice.b,
        "c": lattice.c,
        "alpha_deg": lattice.alpha_deg,
        "beta_deg": lattice.beta_deg,
        "gamma_deg": lattice.gamma_deg,
        "crystal_frame": _serialize_reference_frame(lattice.crystal_frame),
        "provenance": _serialize_provenance(lattice.provenance),
    }


def _deserialize_lattice(payload: dict[str, Any]) -> Lattice:
    _require_schema(payload, "pytex.core.lattice")
    return Lattice(
        a=float(payload["a"]),
        b=float(payload["b"]),
        c=float(payload["c"]),
        alpha_deg=float(payload["alpha_deg"]),
        beta_deg=float(payload["beta_deg"]),
        gamma_deg=float(payload["gamma_deg"]),
        crystal_frame=_deserialize_reference_frame(payload["crystal_frame"]),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_atomic_site(site: AtomicSite) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.atomic_site"),
        "label": site.label,
        "species": site.species,
        "fractional_coordinates": _as_float_list(site.fractional_coordinates),
        "occupancy": site.occupancy,
        "b_iso": site.b_iso,
    }


def _deserialize_atomic_site(payload: dict[str, Any]) -> AtomicSite:
    _require_schema(payload, "pytex.core.atomic_site")
    return AtomicSite(
        label=payload["label"],
        species=payload["species"],
        fractional_coordinates=np.asarray(payload["fractional_coordinates"], dtype=np.float64),
        occupancy=float(payload.get("occupancy", 1.0)),
        b_iso=payload.get("b_iso"),
    )


def _serialize_unit_cell(cell: UnitCell) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.unit_cell"),
        "lattice": _serialize_lattice(cell.lattice),
        "sites": [_serialize_atomic_site(site) for site in cell.sites],
        "provenance": _serialize_provenance(cell.provenance),
    }


def _deserialize_unit_cell(payload: dict[str, Any]) -> UnitCell:
    _require_schema(payload, "pytex.core.unit_cell")
    return UnitCell(
        lattice=_deserialize_lattice(payload["lattice"]),
        sites=tuple(
            _deserialize_atomic_site(site_payload) for site_payload in payload.get("sites", [])
        ),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_phase(phase: Phase) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.phase"),
        "name": phase.name,
        "lattice": _serialize_lattice(phase.lattice),
        "symmetry": _serialize_symmetry(phase.symmetry),
        "crystal_frame": _serialize_reference_frame(phase.crystal_frame),
        "unit_cell": None if phase.unit_cell is None else _serialize_unit_cell(phase.unit_cell),
        "space_group": None
        if phase.space_group is None
        else _serialize_space_group(phase.space_group),
        "space_group_symbol": phase.space_group_symbol,
        "space_group_number": phase.space_group_number,
        "chemical_formula": phase.chemical_formula,
        "aliases": list(phase.aliases),
        "provenance": _serialize_provenance(phase.provenance),
    }


def _deserialize_phase(payload: dict[str, Any]) -> Phase:
    _require_schema(payload, "pytex.core.phase")
    return Phase(
        name=payload["name"],
        lattice=_deserialize_lattice(payload["lattice"]),
        symmetry=_deserialize_symmetry(payload["symmetry"]),
        crystal_frame=_deserialize_reference_frame(payload["crystal_frame"]),
        unit_cell=None
        if payload.get("unit_cell") is None
        else _deserialize_unit_cell(payload["unit_cell"]),
        space_group=None
        if payload.get("space_group") is None
        else _deserialize_space_group(payload["space_group"]),
        space_group_symbol=payload.get("space_group_symbol"),
        space_group_number=payload.get("space_group_number"),
        chemical_formula=payload.get("chemical_formula"),
        aliases=tuple(payload.get("aliases", [])),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_miller_index(index: MillerIndex) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.miller_index"),
        "indices": _as_int_list(index.indices),
        "phase": _serialize_phase(index.phase),
        "basis_kind": index.basis_kind.value,
    }


def _deserialize_miller_index(payload: dict[str, Any]) -> MillerIndex:
    _require_schema(payload, "pytex.core.miller_index")
    return MillerIndex(
        indices=np.asarray(payload["indices"], dtype=np.int64),
        phase=_deserialize_phase(payload["phase"]),
        basis_kind=BasisKind(payload.get("basis_kind", "reciprocal")),
    )


def _serialize_crystal_direction(direction: CrystalDirection) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.crystal_direction"),
        "coordinates": _as_float_list(direction.coordinates),
        "phase": _serialize_phase(direction.phase),
    }


def _deserialize_crystal_direction(payload: dict[str, Any]) -> CrystalDirection:
    _require_schema(payload, "pytex.core.crystal_direction")
    return CrystalDirection(
        coordinates=np.asarray(payload["coordinates"], dtype=np.float64),
        phase=_deserialize_phase(payload["phase"]),
    )


def _serialize_crystal_plane(plane: CrystalPlane) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.crystal_plane"),
        "miller": _serialize_miller_index(plane.miller),
        "phase": _serialize_phase(plane.phase),
    }


def _deserialize_crystal_plane(payload: dict[str, Any]) -> CrystalPlane:
    _require_schema(payload, "pytex.core.crystal_plane")
    miller = _deserialize_miller_index(payload["miller"])
    phase = miller.phase
    if payload.get("phase") is not None:
        phase_payload = payload["phase"]
        if phase_payload != payload["miller"]["phase"]:
            phase = _deserialize_phase(phase_payload)
    return CrystalPlane(miller=miller, phase=phase)


def _serialize_reciprocal_vector(vector: ReciprocalLatticeVector) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.reciprocal_lattice_vector"),
        "coordinates": _as_float_list(vector.coordinates),
        "phase": _serialize_phase(vector.phase),
    }


def _deserialize_reciprocal_vector(payload: dict[str, Any]) -> ReciprocalLatticeVector:
    _require_schema(payload, "pytex.core.reciprocal_lattice_vector")
    return ReciprocalLatticeVector(
        coordinates=np.asarray(payload["coordinates"], dtype=np.float64),
        phase=_deserialize_phase(payload["phase"]),
    )


def _serialize_zone_axis(axis: ZoneAxis) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.zone_axis"),
        "indices": _as_int_list(axis.indices),
        "phase": _serialize_phase(axis.phase),
    }


def _deserialize_zone_axis(payload: dict[str, Any]) -> ZoneAxis:
    _require_schema(payload, "pytex.core.zone_axis")
    return ZoneAxis(
        indices=np.asarray(payload["indices"], dtype=np.int64),
        phase=_deserialize_phase(payload["phase"]),
    )


def _serialize_miller_plane(plane: MillerPlane) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.miller_plane"),
        "indices": _as_int_list(plane.indices),
        "phase": _serialize_phase(plane.phase),
    }


def _deserialize_miller_plane(payload: dict[str, Any]) -> MillerPlane:
    _require_schema(payload, "pytex.core.miller_plane")
    return MillerPlane(
        indices=np.asarray(payload["indices"], dtype=np.int64),
        phase=_deserialize_phase(payload["phase"]),
    )


def _serialize_miller_direction(direction: MillerDirection) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.miller_direction"),
        "indices": _as_int_list(direction.indices),
        "phase": _serialize_phase(direction.phase),
    }


def _deserialize_miller_direction(payload: dict[str, Any]) -> MillerDirection:
    _require_schema(payload, "pytex.core.miller_direction")
    return MillerDirection(
        indices=np.asarray(payload["indices"], dtype=np.int64),
        phase=_deserialize_phase(payload["phase"]),
    )


def _serialize_miller_bravais_plane(plane: MillerBravaisPlane) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.miller_bravais_plane"),
        "indices": _as_int_list(plane.indices),
        "phase": _serialize_phase(plane.phase),
    }


def _deserialize_miller_bravais_plane(payload: dict[str, Any]) -> MillerBravaisPlane:
    _require_schema(payload, "pytex.core.miller_bravais_plane")
    return MillerBravaisPlane(
        indices=np.asarray(payload["indices"], dtype=np.int64),
        phase=_deserialize_phase(payload["phase"]),
    )


def _serialize_miller_bravais_direction(direction: MillerBravaisDirection) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.miller_bravais_direction"),
        "indices": _as_int_list(direction.indices),
        "phase": _serialize_phase(direction.phase),
    }


def _deserialize_miller_bravais_direction(payload: dict[str, Any]) -> MillerBravaisDirection:
    _require_schema(payload, "pytex.core.miller_bravais_direction")
    return MillerBravaisDirection(
        indices=np.asarray(payload["indices"], dtype=np.int64),
        phase=_deserialize_phase(payload["phase"]),
    )


def _serialize_miller_plane_set(planes: MillerPlaneSet) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.miller_plane_set"),
        "indices": _as_int_list(planes.indices),
        "phase": _serialize_phase(planes.phase),
    }


def _deserialize_miller_plane_set(payload: dict[str, Any]) -> MillerPlaneSet:
    _require_schema(payload, "pytex.core.miller_plane_set")
    return MillerPlaneSet(
        indices=np.asarray(payload["indices"], dtype=np.int64),
        phase=_deserialize_phase(payload["phase"]),
    )


def _serialize_miller_direction_set(directions: MillerDirectionSet) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.miller_direction_set"),
        "indices": _as_int_list(directions.indices),
        "phase": _serialize_phase(directions.phase),
    }


def _deserialize_miller_direction_set(payload: dict[str, Any]) -> MillerDirectionSet:
    _require_schema(payload, "pytex.core.miller_direction_set")
    return MillerDirectionSet(
        indices=np.asarray(payload["indices"], dtype=np.int64),
        phase=_deserialize_phase(payload["phase"]),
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


def _serialize_kernel(kernel: KernelSpec) -> dict[str, Any]:
    return {
        **_base_payload("pytex.texture.kernel_spec"),
        "name": kernel.name,
        "halfwidth_deg": kernel.halfwidth_deg,
    }


def _deserialize_kernel(payload: dict[str, Any]) -> KernelSpec:
    _require_schema(payload, "pytex.texture.kernel_spec")
    return KernelSpec(name=str(payload["name"]), halfwidth_deg=float(payload["halfwidth_deg"]))


def _serialize_odf_component_fit(fit: ODFComponentFit) -> dict[str, Any]:
    return {
        **_base_payload(ODF_COMPONENT_FIT_SCHEMA),
        "components": [
            {
                "name": component.name,
                "bunge_euler_deg": list(component.bunge_euler_deg),
                "miller_label": component.miller_label,
                "notes": component.notes,
            }
            for component in fit.components
        ],
        "fractions": _as_float_list(fit.fractions),
        "random_fraction": fit.random_fraction,
        "kernel": _serialize_kernel(fit.kernel),
        "observed_density": _as_float_list(fit.observed_density),
        "predicted_density": _as_float_list(fit.predicted_density),
        "solver_message": fit.solver_message,
    }


def _deserialize_odf_component_fit(payload: dict[str, Any]) -> ODFComponentFit:
    _require_schema(payload, ODF_COMPONENT_FIT_SCHEMA)
    return ODFComponentFit(
        components=tuple(
            TextureComponent(
                name=component["name"],
                bunge_euler_deg=tuple(component["bunge_euler_deg"]),
                miller_label=component.get("miller_label", ""),
                notes=component.get("notes", ""),
            )
            for component in payload["components"]
        ),
        fractions=np.asarray(payload["fractions"], dtype=np.float64),
        random_fraction=payload["random_fraction"],
        kernel=_deserialize_kernel(payload["kernel"]),
        observed_density=np.asarray(payload["observed_density"], dtype=np.float64),
        predicted_density=np.asarray(payload["predicted_density"], dtype=np.float64),
        solver_message=payload.get("solver_message", ""),
    )


def _require_pole_figure_sampling(value: Any) -> PoleFigureSampling:
    """Validate a serialized ``sampling`` tag before it reaches the constructor.

    The tag decides which resampling estimator is correct, so an unrecognized
    value must fail at the contract boundary rather than be silently coerced to
    a default that would change the science.
    """

    if value not in ("scattered_poles", "sampled_density"):
        raise ValueError(
            "Pole-figure payload 'sampling' must be 'scattered_poles' or 'sampled_density'; "
            f"got {value!r}."
        )
    return cast("PoleFigureSampling", value)


def _serialize_pole_figure(pole_figure: PoleFigure) -> dict[str, Any]:
    return {
        **_base_payload("pytex.texture.pole_figure"),
        "pole": _serialize_crystal_plane(pole_figure.pole),
        "sample_directions": _as_float_list(pole_figure.sample_directions),
        "intensities": _as_float_list(pole_figure.intensities),
        "specimen_frame": _serialize_reference_frame(pole_figure.specimen_frame),
        "antipodal": pole_figure.antipodal,
        "includes_symmetry_family": pole_figure.includes_symmetry_family,
        "sampling": pole_figure.sampling,
        "sample_symmetry": None
        if pole_figure.sample_symmetry is None
        else _serialize_symmetry(pole_figure.sample_symmetry),
        "provenance": _serialize_provenance(pole_figure.provenance),
    }


def _deserialize_pole_figure(payload: dict[str, Any]) -> PoleFigure:
    _require_schema(payload, "pytex.texture.pole_figure")
    return PoleFigure(
        pole=_deserialize_crystal_plane(payload["pole"]),
        sample_directions=np.asarray(payload["sample_directions"], dtype=np.float64),
        intensities=np.asarray(payload["intensities"], dtype=np.float64),
        specimen_frame=_deserialize_reference_frame(payload["specimen_frame"]),
        antipodal=bool(payload["antipodal"]),
        # Added after the first contract version; older payloads described
        # family pole figures, which is the default.
        includes_symmetry_family=bool(payload.get("includes_symmetry_family", True)),
        # Also added later. Older payloads predate the distinction and came
        # overwhelmingly from `from_orientations`, so the pole-cloud reading is
        # the faithful default for them.
        sampling=_require_pole_figure_sampling(payload.get("sampling", "scattered_poles")),
        sample_symmetry=None
        if payload.get("sample_symmetry") is None
        else _deserialize_symmetry(payload["sample_symmetry"]),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_pole_figure_defocus_calibration(
    calibration: PoleFigureDefocusCalibration,
) -> dict[str, Any]:
    return {
        **_base_payload("pytex.texture.pole_figure_defocus_calibration"),
        "pole": _serialize_crystal_plane(calibration.pole),
        "tilt_deg": _as_float_list(calibration.tilt_deg),
        "defocus_factors": _as_float_list(calibration.defocus_factors),
        "ring_intensities": _as_float_list(calibration.ring_intensities),
        "azimuthal_relative_std": _as_float_list(calibration.azimuthal_relative_std),
        "ring_counts": _as_int_list(calibration.ring_counts),
        "reference_tilt_deg": calibration.reference_tilt_deg,
        "reference_intensity": calibration.reference_intensity,
        "background": calibration.background,
        "reducer": calibration.reducer,
        "synthetic": calibration.synthetic,
        "provenance": _serialize_provenance(calibration.provenance),
    }


def _deserialize_pole_figure_defocus_calibration(
    payload: dict[str, Any],
) -> PoleFigureDefocusCalibration:
    _require_schema(payload, "pytex.texture.pole_figure_defocus_calibration")
    return PoleFigureDefocusCalibration(
        pole=_deserialize_crystal_plane(payload["pole"]),
        tilt_deg=np.asarray(payload["tilt_deg"], dtype=np.float64),
        defocus_factors=np.asarray(payload["defocus_factors"], dtype=np.float64),
        ring_intensities=np.asarray(payload["ring_intensities"], dtype=np.float64),
        azimuthal_relative_std=np.asarray(payload["azimuthal_relative_std"], dtype=np.float64),
        ring_counts=np.asarray(payload["ring_counts"], dtype=np.int64),
        reference_tilt_deg=float(payload["reference_tilt_deg"]),
        reference_intensity=float(payload["reference_intensity"]),
        background=float(payload.get("background", 0.0)),
        reducer=cast(Any, payload.get("reducer", "mean")),
        synthetic=bool(payload.get("synthetic", False)),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_inverse_pole_figure(ipf: InversePoleFigure) -> dict[str, Any]:
    return {
        **_base_payload("pytex.texture.inverse_pole_figure"),
        "sample_direction": _as_float_list(ipf.sample_direction),
        "crystal_directions": _as_float_list(ipf.crystal_directions),
        "intensities": _as_float_list(ipf.intensities),
        "crystal_frame": _serialize_reference_frame(ipf.crystal_frame),
        "specimen_frame": _serialize_reference_frame(ipf.specimen_frame),
        "antipodal": ipf.antipodal,
        "crystal_symmetry": None
        if ipf.crystal_symmetry is None
        else _serialize_symmetry(ipf.crystal_symmetry),
        "provenance": _serialize_provenance(ipf.provenance),
    }


def _deserialize_inverse_pole_figure(payload: dict[str, Any]) -> InversePoleFigure:
    _require_schema(payload, "pytex.texture.inverse_pole_figure")
    return InversePoleFigure(
        sample_direction=np.asarray(payload["sample_direction"], dtype=np.float64),
        crystal_directions=np.asarray(payload["crystal_directions"], dtype=np.float64),
        intensities=np.asarray(payload["intensities"], dtype=np.float64),
        crystal_frame=_deserialize_reference_frame(payload["crystal_frame"]),
        specimen_frame=_deserialize_reference_frame(payload["specimen_frame"]),
        antipodal=bool(payload["antipodal"]),
        crystal_symmetry=None
        if payload.get("crystal_symmetry") is None
        else _deserialize_symmetry(payload["crystal_symmetry"]),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_odf(odf: ODF) -> dict[str, Any]:
    return {
        **_base_payload("pytex.texture.odf"),
        "orientations": _serialize_orientation_set(odf.orientations),
        "weights": _as_float_list(odf.weights),
        "kernel": _serialize_kernel(odf.kernel),
        "specimen_symmetry": None
        if odf.specimen_symmetry is None
        else _serialize_symmetry(odf.specimen_symmetry),
        "provenance": _serialize_provenance(odf.provenance),
    }


def _deserialize_odf(payload: dict[str, Any]) -> ODF:
    _require_schema(payload, "pytex.texture.odf")
    return ODF(
        orientations=_deserialize_orientation_set(payload["orientations"]),
        weights=np.asarray(payload["weights"], dtype=np.float64),
        kernel=_deserialize_kernel(payload["kernel"]),
        specimen_symmetry=None
        if payload.get("specimen_symmetry") is None
        else _deserialize_symmetry(payload["specimen_symmetry"]),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_odf_inversion_report(report: ODFInversionReport) -> dict[str, Any]:
    return {
        **_base_payload("pytex.texture.odf_inversion_report"),
        "odf": _serialize_odf(report.odf),
        "residual_norm": report.residual_norm,
        "objective_history": _as_float_list(report.objective_history),
        "iterations": report.iterations,
        "converged": report.converged,
        "regularization": report.regularization,
        "observation_count": report.observation_count,
        "dictionary_size": report.dictionary_size,
        "relative_residual_norm": report.relative_residual_norm,
        "mean_absolute_error": report.mean_absolute_error,
        "max_absolute_error": report.max_absolute_error,
        "predicted_intensities": _as_float_list(report.predicted_intensities),
        "dictionary_coverage_ratio": report.dictionary_coverage_ratio,
        "provenance": _serialize_provenance(report.provenance),
    }


def _deserialize_odf_inversion_report(payload: dict[str, Any]) -> ODFInversionReport:
    _require_schema(payload, "pytex.texture.odf_inversion_report")
    return ODFInversionReport(
        odf=_deserialize_odf(payload["odf"]),
        residual_norm=float(payload["residual_norm"]),
        objective_history=np.asarray(payload["objective_history"], dtype=np.float64),
        iterations=int(payload["iterations"]),
        converged=bool(payload["converged"]),
        regularization=float(payload["regularization"]),
        observation_count=int(payload["observation_count"]),
        dictionary_size=int(payload["dictionary_size"]),
        relative_residual_norm=float(payload["relative_residual_norm"]),
        mean_absolute_error=float(payload["mean_absolute_error"]),
        max_absolute_error=float(payload["max_absolute_error"]),
        predicted_intensities=np.asarray(payload["predicted_intensities"], dtype=np.float64),
        dictionary_coverage_ratio=float(payload["dictionary_coverage_ratio"]),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_harmonic_odf(odf: HarmonicODF) -> dict[str, Any]:
    return {
        **_base_payload("pytex.texture.harmonic_odf"),
        "coefficients": _as_float_list(odf.coefficients),
        "basis_terms": [
            {
                "degree": term.degree,
                "sample_order": term.sample_order,
                "crystal_order": term.crystal_order,
                "component": term.component,
            }
            for term in odf.basis_terms
        ],
        "basis_transform": _as_float_list(odf.basis_transform),
        "quadrature_orientations": _serialize_orientation_set(odf.quadrature_orientations),
        "quadrature_weights": _as_float_list(odf.quadrature_weights),
        "quadrature_basis_values": _as_float_list(odf.quadrature_basis_values),
        "degree_bandlimit": odf.degree_bandlimit,
        "crystal_symmetry": None
        if odf.crystal_symmetry is None
        else _serialize_symmetry(odf.crystal_symmetry),
        "specimen_symmetry": None
        if odf.specimen_symmetry is None
        else _serialize_symmetry(odf.specimen_symmetry),
        "phase": None if odf.phase is None else _serialize_phase(odf.phase),
        "pole_kernel": _serialize_kernel(odf.pole_kernel),
        "even_degrees_only": odf.even_degrees_only,
        "provenance": _serialize_provenance(odf.provenance),
    }


def _deserialize_harmonic_odf(payload: dict[str, Any]) -> HarmonicODF:
    _require_schema(payload, "pytex.texture.harmonic_odf")
    return HarmonicODF(
        coefficients=np.asarray(payload["coefficients"], dtype=np.float64),
        basis_terms=tuple(
            HarmonicBasisTerm(
                degree=int(term["degree"]),
                sample_order=int(term["sample_order"]),
                crystal_order=int(term["crystal_order"]),
                component=str(term["component"]),
            )
            for term in payload["basis_terms"]
        ),
        basis_transform=np.asarray(payload["basis_transform"], dtype=np.float64),
        quadrature_orientations=_deserialize_orientation_set(payload["quadrature_orientations"]),
        quadrature_weights=np.asarray(payload["quadrature_weights"], dtype=np.float64),
        quadrature_basis_values=np.asarray(payload["quadrature_basis_values"], dtype=np.float64),
        degree_bandlimit=int(payload["degree_bandlimit"]),
        crystal_symmetry=None
        if payload.get("crystal_symmetry") is None
        else _deserialize_symmetry(payload["crystal_symmetry"]),
        specimen_symmetry=None
        if payload.get("specimen_symmetry") is None
        else _deserialize_symmetry(payload["specimen_symmetry"]),
        phase=None if payload.get("phase") is None else _deserialize_phase(payload["phase"]),
        pole_kernel=_deserialize_kernel(payload["pole_kernel"]),
        even_degrees_only=bool(payload["even_degrees_only"]),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_crystal_map_phase(entry: CrystalMapPhase) -> dict[str, Any]:
    return {
        "phase_id": entry.phase_id,
        "name": entry.name,
        "symmetry": _serialize_symmetry(entry.symmetry),
        "phase": None if entry.phase is None else _serialize_phase(entry.phase),
        "aliases": list(entry.aliases),
        "provenance": _serialize_provenance(entry.provenance),
    }


def _deserialize_crystal_map_phase(payload: dict[str, Any]) -> CrystalMapPhase:
    phase = None if payload.get("phase") is None else _deserialize_phase(payload["phase"])
    symmetry = phase.symmetry if phase is not None else _deserialize_symmetry(payload["symmetry"])
    return CrystalMapPhase(
        phase_id=int(payload["phase_id"]),
        name=str(payload["name"]),
        symmetry=symmetry,
        phase=phase,
        aliases=tuple(str(value) for value in payload.get("aliases", ())),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_crystal_map(crystal_map: CrystalMap) -> dict[str, Any]:
    return {
        **_base_payload("pytex.ebsd.crystal_map"),
        "coordinates": _as_float_list(crystal_map.coordinates),
        "orientations": _serialize_orientation_set(crystal_map.orientations),
        "map_frame": _serialize_reference_frame(crystal_map.map_frame),
        "phase_entries": [
            _serialize_crystal_map_phase(entry) for entry in crystal_map.phase_entries
        ],
        "phase_ids": None if crystal_map.phase_ids is None else _as_int_list(crystal_map.phase_ids),
        "grid_shape": None
        if crystal_map.grid_shape is None
        else [int(value) for value in crystal_map.grid_shape],
        "grid_kind": crystal_map.grid_kind,
        "row_lengths": None
        if crystal_map.row_lengths is None
        else [int(value) for value in crystal_map.row_lengths],
        "step_sizes": None
        if crystal_map.step_sizes is None
        else [float(value) for value in crystal_map.step_sizes],
        "properties": {
            name: _as_float_list(values)
            for name, values in cast("Mapping[str, np.ndarray]", crystal_map.properties).items()
        },
        "acquisition_geometry": None
        if crystal_map.acquisition_geometry is None
        else _serialize_acquisition_geometry(crystal_map.acquisition_geometry),
        "calibration_record": None
        if crystal_map.calibration_record is None
        else _serialize_calibration_record(crystal_map.calibration_record),
        "measurement_quality": None
        if crystal_map.measurement_quality is None
        else _serialize_measurement_quality(crystal_map.measurement_quality),
        "provenance": _serialize_provenance(crystal_map.provenance),
    }


def _deserialize_crystal_map(payload: dict[str, Any]) -> CrystalMap:
    _require_schema(payload, "pytex.ebsd.crystal_map")
    return CrystalMap(
        coordinates=np.asarray(payload["coordinates"], dtype=np.float64),
        orientations=_deserialize_orientation_set(payload["orientations"]),
        map_frame=_deserialize_reference_frame(payload["map_frame"]),
        phase_entries=tuple(
            _deserialize_crystal_map_phase(entry) for entry in payload.get("phase_entries", ())
        ),
        phase_ids=None
        if payload.get("phase_ids") is None
        else np.asarray(payload["phase_ids"], dtype=np.int64),
        grid_shape=None
        if payload.get("grid_shape") is None
        else tuple(int(value) for value in payload["grid_shape"]),
        grid_kind=payload.get("grid_kind"),
        row_lengths=None
        if payload.get("row_lengths") is None
        else tuple(int(value) for value in payload["row_lengths"]),
        step_sizes=None
        if payload.get("step_sizes") is None
        else tuple(float(value) for value in payload["step_sizes"]),
        properties={
            str(name): np.asarray(values, dtype=np.float64)
            for name, values in payload.get("properties", {}).items()
        },
        acquisition_geometry=None
        if payload.get("acquisition_geometry") is None
        else _deserialize_acquisition_geometry(payload["acquisition_geometry"]),
        calibration_record=None
        if payload.get("calibration_record") is None
        else _deserialize_calibration_record(payload["calibration_record"]),
        measurement_quality=None
        if payload.get("measurement_quality") is None
        else _deserialize_measurement_quality(payload["measurement_quality"]),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_texture_report(report: TextureReport) -> dict[str, Any]:
    return {
        **_base_payload("pytex.ebsd.texture_report"),
        "odf": _serialize_odf(report.odf),
        "pole_figures": [
            _serialize_pole_figure(pole_figure) for pole_figure in report.pole_figures
        ],
        "inverse_pole_figures": [
            _serialize_inverse_pole_figure(ipf) for ipf in report.inverse_pole_figures
        ],
        "provenance": _serialize_provenance(report.provenance),
    }


def _deserialize_texture_report(payload: dict[str, Any]) -> TextureReport:
    _require_schema(payload, "pytex.ebsd.texture_report")
    return TextureReport(
        odf=_deserialize_odf(payload["odf"]),
        pole_figures=tuple(
            _deserialize_pole_figure(pole_figure) for pole_figure in payload.get("pole_figures", ())
        ),
        inverse_pole_figures=tuple(
            _deserialize_inverse_pole_figure(ipf) for ipf in payload.get("inverse_pole_figures", ())
        ),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_orientation_relationship(
    relationship: OrientationRelationship,
) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.orientation_relationship"),
        "name": relationship.name,
        "parent_phase": _serialize_phase(relationship.parent_phase),
        "child_phase": _serialize_phase(relationship.child_phase),
        "parent_to_child_rotation": _serialize_rotation(relationship.parent_to_child_rotation),
        "parallel_directions": [
            {
                "parent": _serialize_crystal_direction(parent),
                "child": _serialize_crystal_direction(child),
            }
            for parent, child in relationship.parallel_directions
        ],
        "parallel_planes": [
            {
                "parent": _serialize_crystal_plane(parent),
                "child": _serialize_crystal_plane(child),
            }
            for parent, child in relationship.parallel_planes
        ],
        "provenance": _serialize_provenance(relationship.provenance),
    }


def _deserialize_orientation_relationship(payload: dict[str, Any]) -> OrientationRelationship:
    _require_schema(payload, "pytex.core.orientation_relationship")
    parent_phase = _deserialize_phase(payload["parent_phase"])
    child_phase = _deserialize_phase(payload["child_phase"])
    return OrientationRelationship(
        name=payload["name"],
        parent_phase=parent_phase,
        child_phase=child_phase,
        parent_to_child_rotation=_deserialize_rotation(payload["parent_to_child_rotation"]),
        # Typed payloads carry crystal-direction dicts; legacy payloads carried
        # bare Cartesian float triples in the respective crystal frames.
        parallel_directions=tuple(
            (
                _deserialize_crystal_direction(item["parent"])
                if isinstance(item["parent"], dict)
                else CrystalDirection.from_cartesian(item["parent"], phase=parent_phase),
                _deserialize_crystal_direction(item["child"])
                if isinstance(item["child"], dict)
                else CrystalDirection.from_cartesian(item["child"], phase=child_phase),
            )
            for item in payload.get("parallel_directions", [])
        ),
        parallel_planes=tuple(
            (
                _deserialize_crystal_plane(item["parent"]),
                _deserialize_crystal_plane(item["child"]),
            )
            for item in payload.get("parallel_planes", [])
        ),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_transformation_variant(variant: TransformationVariant) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.transformation_variant"),
        "orientation_relationship": _serialize_orientation_relationship(
            variant.orientation_relationship
        ),
        "variant_index": variant.variant_index,
        "parent_operator_index": variant.parent_operator_index,
        "child_operator_index": variant.child_operator_index,
        "parent_to_child_rotation": _serialize_rotation(variant.parent_to_child_rotation),
        "habit_plane_pairs": [
            {
                "parent": _serialize_crystal_plane(parent),
                "child": _serialize_crystal_plane(child),
            }
            for parent, child in variant.habit_plane_pairs
        ],
        "provenance": _serialize_provenance(variant.provenance),
    }


def _deserialize_transformation_variant(payload: dict[str, Any]) -> TransformationVariant:
    _require_schema(payload, "pytex.core.transformation_variant")
    return TransformationVariant(
        orientation_relationship=_deserialize_orientation_relationship(
            payload["orientation_relationship"]
        ),
        variant_index=int(payload["variant_index"]),
        parent_operator_index=int(payload["parent_operator_index"]),
        child_operator_index=int(payload["child_operator_index"]),
        parent_to_child_rotation=_deserialize_rotation(payload["parent_to_child_rotation"]),
        habit_plane_pairs=tuple(
            (
                _deserialize_crystal_plane(item["parent"]),
                _deserialize_crystal_plane(item["child"]),
            )
            for item in payload.get("habit_plane_pairs", [])
        ),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_phase_transformation_record(
    record: PhaseTransformationRecord,
) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.phase_transformation_record"),
        "name": record.name,
        "orientation_relationship": _serialize_orientation_relationship(
            record.orientation_relationship
        ),
        "parent_orientation": _serialize_orientation(record.parent_orientation),
        "child_orientations": _serialize_orientation_set(record.child_orientations),
        "variant_indices": None
        if record.variant_indices is None
        else _as_int_list(record.variant_indices),
        "provenance": _serialize_provenance(record.provenance),
        "notes": list(record.notes),
    }


def _deserialize_phase_transformation_record(payload: dict[str, Any]) -> PhaseTransformationRecord:
    _require_schema(payload, "pytex.core.phase_transformation_record")
    variant_indices = payload.get("variant_indices")
    return PhaseTransformationRecord(
        name=payload["name"],
        orientation_relationship=_deserialize_orientation_relationship(
            payload["orientation_relationship"]
        ),
        parent_orientation=_deserialize_orientation(payload["parent_orientation"]),
        child_orientations=_deserialize_orientation_set(payload["child_orientations"]),
        variant_indices=None
        if variant_indices is None
        else np.asarray(variant_indices, dtype=np.int64),
        provenance=_deserialize_provenance(payload.get("provenance")),
        notes=tuple(payload.get("notes", [])),
    )


def _serialize_radiation(radiation: RadiationSpec) -> dict[str, Any]:
    return {
        **_base_payload("pytex.diffraction.radiation_spec"),
        "name": radiation.name,
        "wavelength_angstrom": radiation.wavelength_angstrom,
        "kalpha2_wavelength_angstrom": radiation.kalpha2_wavelength_angstrom,
        "kalpha2_relative_intensity": radiation.kalpha2_relative_intensity,
        "anode": radiation.anode,
        "kind": radiation.kind,
        "polarization_perpendicular_fraction": radiation.polarization_perpendicular_fraction,
    }


def _deserialize_radiation(payload: dict[str, Any]) -> RadiationSpec:
    _require_schema(payload, "pytex.diffraction.radiation_spec")
    return RadiationSpec(
        name=payload["name"],
        wavelength_angstrom=float(payload["wavelength_angstrom"]),
        kalpha2_wavelength_angstrom=(
            None
            if payload.get("kalpha2_wavelength_angstrom") is None
            else float(payload["kalpha2_wavelength_angstrom"])
        ),
        kalpha2_relative_intensity=float(payload.get("kalpha2_relative_intensity", 0.5)),
        anode=payload.get("anode"),
        kind=str(payload.get("kind", "xray")),
        polarization_perpendicular_fraction=float(
            payload.get("polarization_perpendicular_fraction", 0.5)
        ),
    )


def _serialize_powder_reflection(reflection: PowderReflection) -> dict[str, Any]:
    return {
        **_base_payload("pytex.diffraction.powder_reflection"),
        "miller_indices": _as_int_list(reflection.miller_indices),
        "d_spacing_angstrom": reflection.d_spacing_angstrom,
        "two_theta_deg": reflection.two_theta_deg,
        "intensity": reflection.intensity,
        "structure_factor_amplitude": reflection.structure_factor_amplitude,
        "multiplicity": reflection.multiplicity,
        "structure_factor_real": reflection.structure_factor_real,
        "structure_factor_imag": reflection.structure_factor_imag,
        "lorentz_polarization_factor": reflection.lorentz_polarization_factor,
        "intensity_model": reflection.intensity_model,
    }


def _deserialize_powder_reflection(payload: dict[str, Any]) -> PowderReflection:
    _require_schema(payload, "pytex.diffraction.powder_reflection")
    return PowderReflection(
        miller_indices=np.asarray(payload["miller_indices"], dtype=np.int64),
        d_spacing_angstrom=float(payload["d_spacing_angstrom"]),
        two_theta_deg=float(payload["two_theta_deg"]),
        intensity=float(payload["intensity"]),
        structure_factor_amplitude=float(payload["structure_factor_amplitude"]),
        multiplicity=int(payload["multiplicity"]),
        structure_factor_real=None
        if payload.get("structure_factor_real") is None
        else float(payload["structure_factor_real"]),
        structure_factor_imag=None
        if payload.get("structure_factor_imag") is None
        else float(payload["structure_factor_imag"]),
        lorentz_polarization_factor=None
        if payload.get("lorentz_polarization_factor") is None
        else float(payload["lorentz_polarization_factor"]),
        intensity_model=str(payload.get("intensity_model", "xray_atomic_number")),
    )


def _serialize_powder_pattern(pattern: PowderPattern) -> dict[str, Any]:
    return {
        **_base_payload("pytex.diffraction.powder_pattern"),
        "phase": _serialize_phase(pattern.phase),
        "radiation": _serialize_radiation(pattern.radiation),
        "reflections": [
            _serialize_powder_reflection(reflection) for reflection in pattern.reflections
        ],
        "two_theta_grid_deg": _as_float_list(pattern.two_theta_grid_deg),
        "intensity_grid": _as_float_list(pattern.intensity_grid),
        "broadening_fwhm_deg": pattern.broadening_fwhm_deg,
        "provenance": _serialize_provenance(pattern.provenance),
    }


def _deserialize_powder_pattern(payload: dict[str, Any]) -> PowderPattern:
    _require_schema(payload, "pytex.diffraction.powder_pattern")
    return PowderPattern(
        phase=_deserialize_phase(payload["phase"]),
        radiation=_deserialize_radiation(payload["radiation"]),
        reflections=tuple(
            _deserialize_powder_reflection(item) for item in payload.get("reflections", [])
        ),
        two_theta_grid_deg=np.asarray(payload["two_theta_grid_deg"], dtype=np.float64),
        intensity_grid=np.asarray(payload["intensity_grid"], dtype=np.float64),
        broadening_fwhm_deg=payload.get("broadening_fwhm_deg"),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_measured_powder_pattern(
    pattern: MeasuredPowderPattern,
) -> dict[str, Any]:
    return {
        **_base_payload("pytex.diffraction.measured_powder_pattern"),
        "name": pattern.name,
        "two_theta_deg": _as_float_list(pattern.two_theta_deg),
        "intensity": _as_float_list(pattern.intensity),
        "standard_uncertainty": (
            None
            if pattern.standard_uncertainty is None
            else _as_float_list(pattern.standard_uncertainty)
        ),
        "intensity_unit": pattern.intensity_unit,
        "radiation": (
            None if pattern.radiation is None else _serialize_radiation(pattern.radiation)
        ),
        "synthetic": pattern.synthetic,
        "metadata": dict(pattern.metadata),
        "provenance": _serialize_provenance(pattern.provenance),
    }


def _deserialize_measured_powder_pattern(payload: dict[str, Any]) -> MeasuredPowderPattern:
    _require_schema(payload, "pytex.diffraction.measured_powder_pattern")
    uncertainty = payload.get("standard_uncertainty")
    radiation = payload.get("radiation")
    return MeasuredPowderPattern(
        name=str(payload["name"]),
        two_theta_deg=np.asarray(payload["two_theta_deg"], dtype=np.float64),
        intensity=np.asarray(payload["intensity"], dtype=np.float64),
        standard_uncertainty=(
            None if uncertainty is None else np.asarray(uncertainty, dtype=np.float64)
        ),
        intensity_unit=cast(Any, payload.get("intensity_unit", "counts")),
        radiation=None if radiation is None else _deserialize_radiation(radiation),
        synthetic=bool(payload.get("synthetic", False)),
        metadata=dict(payload.get("metadata", {})),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_powder_pattern_comparison(
    comparison: PowderPatternComparison,
) -> dict[str, Any]:
    return {
        **_base_payload("pytex.diffraction.powder_pattern_comparison"),
        "measured": _serialize_measured_powder_pattern(comparison.measured),
        "simulated": _serialize_powder_pattern(comparison.simulated),
        "two_theta_deg": _as_float_list(comparison.two_theta_deg),
        "observed_intensity": _as_float_list(comparison.observed_intensity),
        "calculated_intensity": _as_float_list(comparison.calculated_intensity),
        "residual_intensity": _as_float_list(comparison.residual_intensity),
        "scale_factor": comparison.scale_factor,
        "background_offset": comparison.background_offset,
        "profile_r_factor": comparison.profile_r_factor,
        "weighted_profile_r_factor": comparison.weighted_profile_r_factor,
        "correlation_coefficient": comparison.correlation_coefficient,
        "weight_model": comparison.weight_model,
        "fitted_background": comparison.fitted_background,
    }


def _deserialize_powder_pattern_comparison(
    payload: dict[str, Any],
) -> PowderPatternComparison:
    _require_schema(payload, "pytex.diffraction.powder_pattern_comparison")
    return PowderPatternComparison(
        measured=_deserialize_measured_powder_pattern(payload["measured"]),
        simulated=_deserialize_powder_pattern(payload["simulated"]),
        two_theta_deg=np.asarray(payload["two_theta_deg"], dtype=np.float64),
        observed_intensity=np.asarray(payload["observed_intensity"], dtype=np.float64),
        calculated_intensity=np.asarray(payload["calculated_intensity"], dtype=np.float64),
        residual_intensity=np.asarray(payload["residual_intensity"], dtype=np.float64),
        scale_factor=float(payload["scale_factor"]),
        background_offset=float(payload["background_offset"]),
        profile_r_factor=float(payload["profile_r_factor"]),
        weighted_profile_r_factor=float(payload["weighted_profile_r_factor"]),
        correlation_coefficient=float(payload["correlation_coefficient"]),
        weight_model=cast(Any, payload["weight_model"]),
        fitted_background=bool(payload["fitted_background"]),
    )


def _serialize_saed_spot(spot: SAEDSpot) -> dict[str, Any]:
    return {
        **_base_payload("pytex.diffraction.saed_spot"),
        "miller_indices": _as_int_list(spot.miller_indices),
        "reciprocal_vector_crystal": _as_float_list(spot.reciprocal_vector_crystal),
        "reciprocal_vector_detector": _as_float_list(spot.reciprocal_vector_detector),
        "detector_coordinates": _as_float_list(spot.detector_coordinates),
        "intensity": spot.intensity,
        "excitation_error_inv_angstrom": spot.excitation_error_inv_angstrom,
        "label": spot.label,
    }


def _deserialize_saed_spot(payload: dict[str, Any]) -> SAEDSpot:
    _require_schema(payload, "pytex.diffraction.saed_spot")
    return SAEDSpot(
        miller_indices=np.asarray(payload["miller_indices"], dtype=np.int64),
        reciprocal_vector_crystal=np.asarray(
            payload["reciprocal_vector_crystal"], dtype=np.float64
        ),
        reciprocal_vector_detector=np.asarray(
            payload["reciprocal_vector_detector"], dtype=np.float64
        ),
        detector_coordinates=np.asarray(payload["detector_coordinates"], dtype=np.float64),
        intensity=float(payload["intensity"]),
        excitation_error_inv_angstrom=float(payload["excitation_error_inv_angstrom"]),
        label=payload.get("label"),
    )


def _serialize_saed_pattern(pattern: SAEDPattern) -> dict[str, Any]:
    return {
        **_base_payload("pytex.diffraction.saed_pattern"),
        "phase": _serialize_phase(pattern.phase),
        "zone_axis": _serialize_zone_axis(pattern.zone_axis),
        "detector_frame": _serialize_reference_frame(pattern.detector_frame),
        "reciprocal_frame": _serialize_reference_frame(pattern.reciprocal_frame),
        "camera_constant_mm_angstrom": pattern.camera_constant_mm_angstrom,
        "spots": [_serialize_saed_spot(spot) for spot in pattern.spots],
        "zone_basis_crystal": _as_float_list(pattern.zone_basis_crystal),
        "provenance": _serialize_provenance(pattern.provenance),
    }


def _deserialize_saed_pattern(payload: dict[str, Any]) -> SAEDPattern:
    _require_schema(payload, "pytex.diffraction.saed_pattern")
    return SAEDPattern(
        phase=_deserialize_phase(payload["phase"]),
        zone_axis=_deserialize_zone_axis(payload["zone_axis"]),
        detector_frame=_deserialize_reference_frame(payload["detector_frame"]),
        reciprocal_frame=_deserialize_reference_frame(payload["reciprocal_frame"]),
        camera_constant_mm_angstrom=float(payload["camera_constant_mm_angstrom"]),
        spots=tuple(_deserialize_saed_spot(item) for item in payload.get("spots", [])),
        zone_basis_crystal=np.asarray(payload["zone_basis_crystal"], dtype=np.float64),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_diffraction_geometry(geometry: DiffractionGeometry) -> dict[str, Any]:
    return {
        **_base_payload("pytex.diffraction.diffraction_geometry"),
        "detector_frame": _serialize_reference_frame(geometry.detector_frame),
        "specimen_frame": _serialize_reference_frame(geometry.specimen_frame),
        "laboratory_frame": _serialize_reference_frame(geometry.laboratory_frame),
        "beam_energy_kev": geometry.beam_energy_kev,
        "camera_length_mm": geometry.camera_length_mm,
        "pattern_center": _as_float_list(geometry.pattern_center),
        "detector_pixel_size_um": list(geometry.detector_pixel_size_um),
        "detector_shape": list(geometry.detector_shape),
        "beam_direction_lab": _as_float_list(geometry.beam_direction_lab),
        "specimen_to_lab_matrix": _as_float_list(geometry.specimen_to_lab_matrix),
        "tilt_degrees": list(geometry.tilt_degrees),
        "acquisition_geometry": None
        if geometry.acquisition_geometry is None
        else _serialize_acquisition_geometry(geometry.acquisition_geometry),
        "calibration_record": None
        if geometry.calibration_record is None
        else _serialize_calibration_record(geometry.calibration_record),
        "measurement_quality": None
        if geometry.measurement_quality is None
        else _serialize_measurement_quality(geometry.measurement_quality),
        "scattering_setup": None
        if geometry.scattering_setup is None
        else _serialize_scattering_setup(geometry.scattering_setup),
        "provenance": _serialize_provenance(geometry.provenance),
    }


def _deserialize_diffraction_geometry(payload: dict[str, Any]) -> DiffractionGeometry:
    _require_schema(payload, "pytex.diffraction.diffraction_geometry")
    return DiffractionGeometry(
        detector_frame=_deserialize_reference_frame(payload["detector_frame"]),
        specimen_frame=_deserialize_reference_frame(payload["specimen_frame"]),
        laboratory_frame=_deserialize_reference_frame(payload["laboratory_frame"]),
        beam_energy_kev=float(payload["beam_energy_kev"]),
        camera_length_mm=float(payload["camera_length_mm"]),
        pattern_center=np.asarray(payload["pattern_center"], dtype=np.float64),
        detector_pixel_size_um=(
            float(payload["detector_pixel_size_um"][0]),
            float(payload["detector_pixel_size_um"][1]),
        ),
        detector_shape=(
            int(payload["detector_shape"][0]),
            int(payload["detector_shape"][1]),
        ),
        beam_direction_lab=np.asarray(payload["beam_direction_lab"], dtype=np.float64),
        specimen_to_lab_matrix=np.asarray(payload["specimen_to_lab_matrix"], dtype=np.float64),
        tilt_degrees=(
            float(payload.get("tilt_degrees", (0.0, 0.0, 0.0))[0]),
            float(payload.get("tilt_degrees", (0.0, 0.0, 0.0))[1]),
            float(payload.get("tilt_degrees", (0.0, 0.0, 0.0))[2]),
        ),
        acquisition_geometry=None
        if payload.get("acquisition_geometry") is None
        else _deserialize_acquisition_geometry(payload["acquisition_geometry"]),
        calibration_record=None
        if payload.get("calibration_record") is None
        else _deserialize_calibration_record(payload["calibration_record"]),
        measurement_quality=None
        if payload.get("measurement_quality") is None
        else _deserialize_measurement_quality(payload["measurement_quality"]),
        scattering_setup=None
        if payload.get("scattering_setup") is None
        else _deserialize_scattering_setup(payload["scattering_setup"]),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_diffraction_pattern(pattern: DiffractionPattern) -> dict[str, Any]:
    return {
        **_base_payload("pytex.diffraction.diffraction_pattern"),
        "coordinates_px": _as_float_list(pattern.coordinates_px),
        "intensities": _as_float_list(pattern.intensities),
        "geometry": _serialize_diffraction_geometry(pattern.geometry),
        "phase": _serialize_phase(pattern.phase),
        "orientation": None
        if pattern.orientation is None
        else _serialize_orientation(pattern.orientation),
        "provenance": _serialize_provenance(pattern.provenance),
    }


def _deserialize_diffraction_pattern(payload: dict[str, Any]) -> DiffractionPattern:
    _require_schema(payload, "pytex.diffraction.diffraction_pattern")
    phase = _deserialize_phase(payload["phase"])
    orientation = None
    if payload.get("orientation") is not None:
        orientation_payload = payload["orientation"]
        if orientation_payload.get("phase") == payload["phase"]:
            symmetry = None
            if orientation_payload.get("symmetry") is not None:
                if orientation_payload["symmetry"] == payload["phase"]["symmetry"]:
                    symmetry = phase.symmetry
                else:
                    symmetry = _deserialize_symmetry(orientation_payload["symmetry"])
            orientation = Orientation(
                rotation=_deserialize_rotation(orientation_payload["rotation"]),
                crystal_frame=_deserialize_reference_frame(orientation_payload["crystal_frame"]),
                specimen_frame=_deserialize_reference_frame(orientation_payload["specimen_frame"]),
                symmetry=symmetry,
                phase=phase,
                provenance=_deserialize_provenance(orientation_payload.get("provenance")),
            )
        else:
            orientation = _deserialize_orientation(orientation_payload)
    return DiffractionPattern(
        coordinates_px=np.asarray(payload["coordinates_px"], dtype=np.float64),
        intensities=np.asarray(payload["intensities"], dtype=np.float64),
        geometry=_deserialize_diffraction_geometry(payload["geometry"]),
        phase=phase,
        orientation=orientation,
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


_SERIALIZERS: dict[type[Any], Callable[[Any], dict[str, Any]]] = {
    ProvenanceRecord: _serialize_provenance_record,
    ReferenceFrame: _serialize_reference_frame,
    FrameTransform: _serialize_frame_transform,
    MeasurementQuality: _serialize_measurement_quality,
    CalibrationRecord: _serialize_calibration_record,
    PatternCenter: _serialize_pattern_center,
    EBSDDetectorGeometry: _serialize_ebsd_detector_geometry,
    EBSDCalibrationGeometry: _serialize_ebsd_calibration_geometry,
    ScatteringSetup: _serialize_scattering_setup,
    AcquisitionGeometry: _serialize_acquisition_geometry,
    SymmetrySpec: _serialize_symmetry,
    SpaceGroupSpec: _serialize_space_group,
    Basis: _serialize_basis,
    Lattice: _serialize_lattice,
    AtomicSite: _serialize_atomic_site,
    UnitCell: _serialize_unit_cell,
    Phase: _serialize_phase,
    MillerPlane: _serialize_miller_plane,
    MillerDirection: _serialize_miller_direction,
    MillerBravaisPlane: _serialize_miller_bravais_plane,
    MillerBravaisDirection: _serialize_miller_bravais_direction,
    MillerPlaneSet: _serialize_miller_plane_set,
    MillerDirectionSet: _serialize_miller_direction_set,
    MillerIndex: _serialize_miller_index,
    CrystalDirection: _serialize_crystal_direction,
    CrystalPlane: _serialize_crystal_plane,
    ReciprocalLatticeVector: _serialize_reciprocal_vector,
    ZoneAxis: _serialize_zone_axis,
    Rotation: _serialize_rotation,
    Orientation: _serialize_orientation,
    Misorientation: _serialize_misorientation,
    OrientationSet: _serialize_orientation_set,
    KernelSpec: _serialize_kernel,
    PoleFigure: _serialize_pole_figure,
    PoleFigureDefocusCalibration: _serialize_pole_figure_defocus_calibration,
    InversePoleFigure: _serialize_inverse_pole_figure,
    ODF: _serialize_odf,
    ODFComponentFit: _serialize_odf_component_fit,
    ODFInversionReport: _serialize_odf_inversion_report,
    HarmonicODF: _serialize_harmonic_odf,
    CrystalMap: _serialize_crystal_map,
    TextureReport: _serialize_texture_report,
    OrientationRelationship: _serialize_orientation_relationship,
    TransformationVariant: _serialize_transformation_variant,
    PhaseTransformationRecord: _serialize_phase_transformation_record,
    RadiationSpec: _serialize_radiation,
    PowderReflection: _serialize_powder_reflection,
    PowderPattern: _serialize_powder_pattern,
    MeasuredPowderPattern: _serialize_measured_powder_pattern,
    PowderPatternComparison: _serialize_powder_pattern_comparison,
    FiniteThicknessShapeFactor: _serialize_finite_thickness_shape_factor,
    SAEDSpot: _serialize_saed_spot,
    SAEDPattern: _serialize_saed_pattern,
    DiffractionGeometry: _serialize_diffraction_geometry,
    DiffractionPattern: _serialize_diffraction_pattern,
}

_DESERIALIZERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "pytex.core.provenance_record": _deserialize_provenance,
    "pytex.core.reference_frame": _deserialize_reference_frame,
    "pytex.core.frame_transform": _deserialize_frame_transform,
    "pytex.core.measurement_quality": _deserialize_measurement_quality,
    "pytex.core.calibration_record": _deserialize_calibration_record,
    "pytex.core.pattern_center": _deserialize_pattern_center,
    "pytex.core.ebsd_detector_geometry": _deserialize_ebsd_detector_geometry,
    "pytex.core.ebsd_calibration_geometry": _deserialize_ebsd_calibration_geometry,
    "pytex.core.scattering_setup": _deserialize_scattering_setup,
    "pytex.core.acquisition_geometry": _deserialize_acquisition_geometry,
    "pytex.core.symmetry_spec": _deserialize_symmetry,
    "pytex.core.space_group_spec": _deserialize_space_group,
    "pytex.core.basis": _deserialize_basis,
    "pytex.core.lattice": _deserialize_lattice,
    "pytex.core.atomic_site": _deserialize_atomic_site,
    "pytex.core.unit_cell": _deserialize_unit_cell,
    "pytex.core.phase": _deserialize_phase,
    "pytex.core.miller_plane": _deserialize_miller_plane,
    "pytex.core.miller_direction": _deserialize_miller_direction,
    "pytex.core.miller_bravais_plane": _deserialize_miller_bravais_plane,
    "pytex.core.miller_bravais_direction": _deserialize_miller_bravais_direction,
    "pytex.core.miller_plane_set": _deserialize_miller_plane_set,
    "pytex.core.miller_direction_set": _deserialize_miller_direction_set,
    "pytex.core.miller_index": _deserialize_miller_index,
    "pytex.core.crystal_direction": _deserialize_crystal_direction,
    "pytex.core.crystal_plane": _deserialize_crystal_plane,
    "pytex.core.reciprocal_lattice_vector": _deserialize_reciprocal_vector,
    "pytex.core.zone_axis": _deserialize_zone_axis,
    "pytex.core.rotation": _deserialize_rotation,
    "pytex.core.orientation": _deserialize_orientation,
    "pytex.core.misorientation": _deserialize_misorientation,
    "pytex.core.orientation_set": _deserialize_orientation_set,
    "pytex.texture.kernel_spec": _deserialize_kernel,
    "pytex.texture.pole_figure": _deserialize_pole_figure,
    "pytex.texture.pole_figure_defocus_calibration": (_deserialize_pole_figure_defocus_calibration),
    "pytex.texture.inverse_pole_figure": _deserialize_inverse_pole_figure,
    "pytex.texture.odf": _deserialize_odf,
    ODF_COMPONENT_FIT_SCHEMA: _deserialize_odf_component_fit,
    "pytex.texture.odf_inversion_report": _deserialize_odf_inversion_report,
    "pytex.texture.harmonic_odf": _deserialize_harmonic_odf,
    "pytex.ebsd.crystal_map": _deserialize_crystal_map,
    "pytex.ebsd.texture_report": _deserialize_texture_report,
    "pytex.core.orientation_relationship": _deserialize_orientation_relationship,
    "pytex.core.transformation_variant": _deserialize_transformation_variant,
    "pytex.core.phase_transformation_record": _deserialize_phase_transformation_record,
    "pytex.diffraction.radiation_spec": _deserialize_radiation,
    "pytex.diffraction.powder_reflection": _deserialize_powder_reflection,
    "pytex.diffraction.powder_pattern": _deserialize_powder_pattern,
    "pytex.diffraction.measured_powder_pattern": _deserialize_measured_powder_pattern,
    "pytex.diffraction.powder_pattern_comparison": _deserialize_powder_pattern_comparison,
    "pytex.diffraction.finite_thickness_shape_factor": (_deserialize_finite_thickness_shape_factor),
    "pytex.diffraction.saed_spot": _deserialize_saed_spot,
    "pytex.diffraction.saed_pattern": _deserialize_saed_pattern,
    "pytex.diffraction.diffraction_geometry": _deserialize_diffraction_geometry,
    "pytex.diffraction.diffraction_pattern": _deserialize_diffraction_pattern,
}


def to_json_contract(obj: Any) -> dict[str, Any]:
    """Serialize a PyTex object to its canonical JSON contract payload.

    Purpose
    -------
    The machine-readable interchange form of a stable result object: a plain
    dict carrying a ``schema_id`` alongside the data, so a consumer knows how
    to interpret it and which schema to validate it against.

    Raises ``TypeError`` for a type with no registered serializer, rather
    than emitting a partial payload that would not round-trip.
    """

    for cls, serializer in _SERIALIZERS.items():
        if isinstance(obj, cls):
            payload = serializer(obj)
            if payload is None:
                raise TypeError(f"Serializer for {cls.__name__} returned None.")
            return payload
    raise TypeError(f"No JSON contract serializer registered for {type(obj).__name__}.")


def from_json_contract(payload: dict[str, Any]) -> Any:
    """Reconstruct a PyTex object from a JSON contract payload.

    Dispatches on the payload's ``schema_id``. A payload with no string
    ``schema_id``, or one naming an unregistered schema, raises — an
    unidentified payload cannot be safely guessed at.
    """

    schema_id = payload.get("schema_id")
    if not isinstance(schema_id, str):
        raise ValueError("JSON contract payload must contain a string schema_id.")
    deserializer = _DESERIALIZERS.get(schema_id)
    if deserializer is None:
        raise ValueError(f"No JSON contract deserializer registered for schema_id '{schema_id}'.")
    return deserializer(payload)


def write_json_contract(obj: Any, path: str | Path) -> Path:
    """Write an object's JSON contract to a file.

    Keys are sorted and the output indented, so contract files are stable
    under regeneration and diff cleanly in version control.

    Returns
    -------
    Path
        The path written.
    """

    output_path = Path(path)
    output_path.write_text(
        json.dumps(to_json_contract(obj), indent=2, sort_keys=True), encoding="utf-8"
    )
    return output_path


def read_json_contract(path: str | Path) -> Any:
    """Read a JSON contract file and reconstruct the object.

    The inverse of :func:`write_json_contract`. A file that does not decode
    to a JSON object raises.
    """

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("JSON contract file must decode to an object.")
    return from_json_contract(payload)
