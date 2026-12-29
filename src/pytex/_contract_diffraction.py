"""Contracts for orientation relationships, transformation variants and records,
powder patterns and diffraction patterns.

Private part of :mod:`pytex.contracts`, which re-exports its public names.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np

from pytex._contract_crystal import (
    _deserialize_crystal_direction,
    _deserialize_crystal_plane,
    _deserialize_phase,
    _deserialize_symmetry,
    _deserialize_zone_axis,
    _serialize_crystal_direction,
    _serialize_crystal_plane,
    _serialize_phase,
    _serialize_zone_axis,
)
from pytex._contract_frames import (
    _as_float_list,
    _as_int_list,
    _base_payload,
    _deserialize_acquisition_geometry,
    _deserialize_calibration_record,
    _deserialize_measurement_quality,
    _deserialize_provenance,
    _deserialize_reference_frame,
    _deserialize_scattering_setup,
    _require_schema,
    _serialize_acquisition_geometry,
    _serialize_calibration_record,
    _serialize_measurement_quality,
    _serialize_provenance,
    _serialize_reference_frame,
    _serialize_scattering_setup,
)
from pytex._contract_orientations import (
    _deserialize_orientation,
    _deserialize_orientation_set,
    _deserialize_rotation,
    _serialize_orientation,
    _serialize_orientation_set,
    _serialize_rotation,
)
from pytex.core import (
    CrystalDirection,
    Orientation,
    OrientationRelationship,
    PhaseTransformationRecord,
    TransformationVariant,
)
from pytex.diffraction import (
    DiffractionGeometry,
    DiffractionPattern,
    MeasuredPowderPattern,
    PowderPattern,
    PowderPatternComparison,
    PowderReflection,
    RadiationSpec,
    SAEDPattern,
    SAEDSpot,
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
