"""The contract registry and the functions that read and write contracts.

Private part of :mod:`pytex.contracts`, which re-exports its public names.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pytex._contract_crystal import (
    _deserialize_atomic_site,
    _deserialize_basis,
    _deserialize_crystal_direction,
    _deserialize_crystal_plane,
    _deserialize_lattice,
    _deserialize_miller_bravais_direction,
    _deserialize_miller_bravais_plane,
    _deserialize_miller_direction,
    _deserialize_miller_direction_set,
    _deserialize_miller_index,
    _deserialize_miller_plane,
    _deserialize_miller_plane_set,
    _deserialize_phase,
    _deserialize_reciprocal_vector,
    _deserialize_space_group,
    _deserialize_symmetry,
    _deserialize_unit_cell,
    _deserialize_zone_axis,
    _serialize_atomic_site,
    _serialize_basis,
    _serialize_crystal_direction,
    _serialize_crystal_plane,
    _serialize_lattice,
    _serialize_miller_bravais_direction,
    _serialize_miller_bravais_plane,
    _serialize_miller_direction,
    _serialize_miller_direction_set,
    _serialize_miller_index,
    _serialize_miller_plane,
    _serialize_miller_plane_set,
    _serialize_phase,
    _serialize_reciprocal_vector,
    _serialize_space_group,
    _serialize_symmetry,
    _serialize_unit_cell,
    _serialize_zone_axis,
)
from pytex._contract_diffraction import (
    _deserialize_diffraction_geometry,
    _deserialize_diffraction_pattern,
    _deserialize_measured_powder_pattern,
    _deserialize_orientation_relationship,
    _deserialize_phase_transformation_record,
    _deserialize_powder_pattern,
    _deserialize_powder_pattern_comparison,
    _deserialize_powder_reflection,
    _deserialize_radiation,
    _deserialize_saed_pattern,
    _deserialize_saed_spot,
    _deserialize_transformation_variant,
    _serialize_diffraction_geometry,
    _serialize_diffraction_pattern,
    _serialize_measured_powder_pattern,
    _serialize_orientation_relationship,
    _serialize_phase_transformation_record,
    _serialize_powder_pattern,
    _serialize_powder_pattern_comparison,
    _serialize_powder_reflection,
    _serialize_radiation,
    _serialize_saed_pattern,
    _serialize_saed_spot,
    _serialize_transformation_variant,
)
from pytex._contract_frames import (
    _deserialize_acquisition_geometry,
    _deserialize_calibration_record,
    _deserialize_finite_thickness_shape_factor,
    _deserialize_frame_transform,
    _deserialize_measurement_quality,
    _deserialize_provenance,
    _deserialize_reference_frame,
    _deserialize_scattering_setup,
    _serialize_acquisition_geometry,
    _serialize_calibration_record,
    _serialize_finite_thickness_shape_factor,
    _serialize_frame_transform,
    _serialize_measurement_quality,
    _serialize_provenance_record,
    _serialize_reference_frame,
    _serialize_scattering_setup,
)
from pytex._contract_orientations import (
    _deserialize_ebsd_calibration_geometry,
    _deserialize_ebsd_detector_geometry,
    _deserialize_misorientation,
    _deserialize_orientation,
    _deserialize_orientation_set,
    _deserialize_pattern_center,
    _deserialize_rotation,
    _serialize_ebsd_calibration_geometry,
    _serialize_ebsd_detector_geometry,
    _serialize_misorientation,
    _serialize_orientation,
    _serialize_orientation_set,
    _serialize_pattern_center,
    _serialize_rotation,
)
from pytex._contract_texture import (
    _deserialize_crystal_map,
    _deserialize_harmonic_odf,
    _deserialize_inverse_pole_figure,
    _deserialize_kernel,
    _deserialize_odf,
    _deserialize_odf_component_fit,
    _deserialize_odf_inversion_report,
    _deserialize_pole_figure,
    _deserialize_pole_figure_defocus_calibration,
    _deserialize_texture_report,
    _serialize_crystal_map,
    _serialize_harmonic_odf,
    _serialize_inverse_pole_figure,
    _serialize_kernel,
    _serialize_odf,
    _serialize_odf_component_fit,
    _serialize_odf_inversion_report,
    _serialize_pole_figure,
    _serialize_pole_figure_defocus_calibration,
    _serialize_texture_report,
)
from pytex.core import (
    AcquisitionGeometry,
    AtomicSite,
    Basis,
    CalibrationRecord,
    CrystalDirection,
    CrystalPlane,
    EBSDCalibrationGeometry,
    EBSDDetectorGeometry,
    FrameTransform,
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
)
from pytex.diffraction import (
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
from pytex.ebsd import CrystalMap, TextureReport
from pytex.texture import (
    ODF,
    ODF_COMPONENT_FIT_SCHEMA,
    HarmonicODF,
    InversePoleFigure,
    KernelSpec,
    ODFComponentFit,
    ODFInversionReport,
    PoleFigure,
    PoleFigureDefocusCalibration,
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
