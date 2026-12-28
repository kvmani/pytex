from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from pytex import (
    JSON_CONTRACT_SCHEMA_VERSION,
    AcquisitionGeometry,
    AtomicSite,
    CalibrationRecord,
    CrystalDirection,
    CrystalPlane,
    DiffractionGeometry,
    DiffractionPattern,
    FrameDomain,
    FrameTransform,
    Handedness,
    Lattice,
    MeasurementQuality,
    MillerDirection,
    MillerDirectionSet,
    MillerIndex,
    MillerPlane,
    MillerPlaneSet,
    Orientation,
    OrientationRelationship,
    OrientationSet,
    Phase,
    PhaseTransformationRecord,
    ProvenanceRecord,
    ReferenceFrame,
    Rotation,
    ScatteringSetup,
    SymmetrySpec,
    UnitCell,
    ZoneAxis,
    from_json_contract,
    generate_saed_pattern,
    generate_xrd_pattern,
    get_phase_fixture,
    read_json_contract,
    to_json_contract,
    write_json_contract,
)


def _core_context() -> tuple[ReferenceFrame, ReferenceFrame, ReferenceFrame, ReferenceFrame, Phase]:
    crystal = ReferenceFrame(
        name="crystal",
        domain=FrameDomain.CRYSTAL,
        axes=("a", "b", "c"),
        handedness=Handedness.RIGHT,
        metadata={"role": "crystal"},
        provenance=ProvenanceRecord.minimal("test", note="frame fixture"),
    )
    specimen = ReferenceFrame(
        name="specimen",
        domain=FrameDomain.SPECIMEN,
        axes=("x", "y", "z"),
        handedness=Handedness.RIGHT,
    )
    detector = ReferenceFrame(
        name="detector",
        domain=FrameDomain.DETECTOR,
        axes=("u", "v", "n"),
        handedness=Handedness.RIGHT,
    )
    lab = ReferenceFrame(
        name="lab",
        domain=FrameDomain.LABORATORY,
        axes=("X", "Y", "Z"),
        handedness=Handedness.RIGHT,
    )
    lattice = Lattice(3.52387, 3.52387, 3.52387, 90.0, 90.0, 90.0, crystal_frame=crystal)
    symmetry = SymmetrySpec.from_point_group(
        "m-3m",
        reference_frame=crystal,
        provenance=ProvenanceRecord.minimal("test", note="symmetry fixture"),
    )
    unit_cell = UnitCell(
        lattice=lattice,
        sites=(
            AtomicSite("Ni1", "Ni", np.array([0.0, 0.0, 0.0])),
            AtomicSite("Ni2", "Ni", np.array([0.0, 0.5, 0.5])),
            AtomicSite("Ni3", "Ni", np.array([0.5, 0.0, 0.5])),
            AtomicSite("Ni4", "Ni", np.array([0.5, 0.5, 0.0])),
        ),
        provenance=ProvenanceRecord.minimal("test", note="unit cell fixture"),
    )
    phase = Phase(
        name="nickel-fcc",
        lattice=lattice,
        symmetry=symmetry,
        crystal_frame=crystal,
        unit_cell=unit_cell,
        chemical_formula="Ni",
        aliases=("Ni", "fcc-nickel"),
        provenance=ProvenanceRecord.minimal("test", note="phase fixture"),
    )
    return crystal, specimen, detector, lab, phase


def _sample_diffraction_geometry() -> tuple[DiffractionGeometry, Phase]:
    _, specimen, detector, lab, phase = _core_context()
    acquisition = AcquisitionGeometry(
        specimen_frame=specimen,
        modality="tem",
        detector_frame=detector,
        laboratory_frame=lab,
        specimen_to_detector=FrameTransform(
            source=specimen,
            target=detector,
            rotation_matrix=np.eye(3),
        ),
        specimen_to_laboratory=FrameTransform(
            source=specimen,
            target=lab,
            rotation_matrix=np.eye(3),
        ),
        calibration_record=CalibrationRecord(source="fit", status="calibrated", residual_error=0.1),
        measurement_quality=MeasurementQuality(confidence=0.95, valid_fraction=0.99),
        metadata={"kind": "tem"},
    )
    geometry = DiffractionGeometry(
        detector_frame=detector,
        specimen_frame=specimen,
        laboratory_frame=lab,
        beam_energy_kev=200.0,
        camera_length_mm=150.0,
        pattern_center=np.array([0.5, 0.5, 1.0]),
        detector_pixel_size_um=(50.0, 50.0),
        detector_shape=(512, 512),
        acquisition_geometry=acquisition,
        calibration_record=acquisition.calibration_record,
        measurement_quality=acquisition.measurement_quality,
        scattering_setup=ScatteringSetup(laboratory_frame=lab, beam_energy_kev=200.0),
        provenance=ProvenanceRecord.minimal("test", note="geometry fixture"),
    )
    return geometry, phase


def test_core_json_contract_round_trip() -> None:
    crystal, specimen, _, _, phase = _core_context()
    orientation = Orientation(
        rotation=Rotation.from_bunge_euler(35.0, 45.0, 10.0),
        crystal_frame=crystal,
        specimen_frame=specimen,
        symmetry=phase.symmetry,
        phase=phase,
        provenance=ProvenanceRecord.minimal("test", note="orientation fixture"),
    )
    orientation_set = OrientationSet.from_orientations(
        [
            orientation,
            Orientation(
                rotation=Rotation.from_bunge_euler(15.0, 25.0, 70.0),
                crystal_frame=crystal,
                specimen_frame=specimen,
                symmetry=phase.symmetry,
                phase=phase,
                provenance=orientation.provenance,
            ),
        ]
    )
    objects = [
        crystal,
        FrameTransform(source=crystal, target=crystal, rotation_matrix=np.eye(3)),
        phase.lattice,
        phase.unit_cell.sites[0],
        phase.unit_cell,
        phase,
        MillerPlane([2, 0, 0], phase=phase),
        MillerDirection([1, 1, 0], phase=phase),
        MillerPlaneSet([[2, 0, 0], [1, 1, 1]], phase=phase),
        MillerDirectionSet([[1, 0, 0], [1, 1, 0]], phase=phase),
        MillerIndex([1, 1, 1], phase=phase),
        CrystalDirection([1.0, 1.0, 0.0], phase=phase),
        CrystalPlane(MillerIndex([1, 1, 1], phase=phase), phase=phase),
        ZoneAxis([1, 1, 1], phase=phase),
        Rotation.from_axis_angle([0.0, 0.0, 1.0], np.deg2rad(30.0)),
        orientation,
        orientation.misorientation_to(orientation, reduce_by_symmetry=False),
        orientation_set,
        OrientationRelationship(
            name="demo_or",
            parent_phase=phase,
            child_phase=Phase(
                name="bcc-child",
                lattice=Lattice(2.87, 2.87, 2.87, 90.0, 90.0, 90.0, crystal_frame=crystal),
                symmetry=phase.symmetry,
                crystal_frame=crystal,
            ),
            parent_to_child_rotation=Rotation.identity(),
        ),
    ]

    for obj in objects:
        payload = to_json_contract(obj)
        assert payload["schema_version"] == JSON_CONTRACT_SCHEMA_VERSION
        restored = from_json_contract(payload)
        assert to_json_contract(restored) == payload


def test_transformation_json_contract_round_trip() -> None:
    crystal, specimen, _, _, phase = _core_context()
    child_phase = Phase(
        name="bcc-child",
        lattice=Lattice(2.87, 2.87, 2.87, 90.0, 90.0, 90.0, crystal_frame=crystal),
        symmetry=phase.symmetry,
        crystal_frame=crystal,
    )
    relationship = OrientationRelationship(
        name="demo_or",
        parent_phase=phase,
        child_phase=child_phase,
        parent_to_child_rotation=Rotation.from_bunge_euler(10.0, 5.0, 0.0),
    )
    variant = relationship.generate_variants()[0]
    record = PhaseTransformationRecord(
        name="demo_record",
        orientation_relationship=relationship,
        parent_orientation=Orientation(
            rotation=Rotation.identity(),
            crystal_frame=crystal,
            specimen_frame=specimen,
            symmetry=phase.symmetry,
            phase=phase,
        ),
        child_orientations=OrientationSet.from_orientations(
            [
                Orientation(
                    rotation=variant.parent_to_child_rotation,
                    crystal_frame=crystal,
                    specimen_frame=specimen,
                    symmetry=child_phase.symmetry,
                    phase=child_phase,
                )
            ]
        ),
        variant_indices=np.array([variant.variant_index], dtype=np.int64),
    )
    for obj in (relationship, variant, record):
        payload = to_json_contract(obj)
        restored = from_json_contract(payload)
        assert to_json_contract(restored) == payload


def test_diffraction_json_contract_round_trip(tmp_path: Path) -> None:
    geometry, phase = _sample_diffraction_geometry()
    zone_axis = ZoneAxis([0, 0, 1], phase=phase)
    saed = generate_saed_pattern(phase, zone_axis, camera_constant_mm_angstrom=180.0, max_index=3)
    xrd = generate_xrd_pattern(phase, max_index=4)
    pattern = DiffractionPattern(
        coordinates_px=np.array([[200.0, 220.0], [256.0, 260.0], [310.0, 240.0]]),
        intensities=np.array([10.0, 4.0, 7.0]),
        geometry=geometry,
        phase=phase,
        orientation=Orientation(
            rotation=Rotation.identity(),
            crystal_frame=phase.crystal_frame,
            specimen_frame=geometry.specimen_frame,
            symmetry=phase.symmetry,
            phase=phase,
        ),
    )
    for obj in (geometry, xrd.radiation, xrd.reflections[0], xrd, saed.spots[0], saed, pattern):
        payload = to_json_contract(obj)
        restored = from_json_contract(payload)
        assert to_json_contract(restored) == payload

    output = tmp_path / "saed_pattern.json"
    write_json_contract(saed, output)
    restored = read_json_contract(output)
    assert to_json_contract(restored) == to_json_contract(saed)


@pytest.mark.parametrize("named_setting", [False, True])
def test_json_phase_preserves_the_mirror_normal(tmp_path: Path, named_setting: bool) -> None:
    crystal, _, _, _, _ = _core_context()
    # A quarter turn about x takes the canonical mirror normal z onto -y.
    # The proper subgroup is trivial in either setting, so it cannot encode this.
    quarter_turn = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    symmetry = SymmetrySpec.from_point_group(
        "1m1" if named_setting else "m",
        reference_frame=crystal,
        setting_rotation=None if named_setting else quarter_turn,
    )
    lattice = Lattice(4, 5, 6, 90, 105, 90, crystal_frame=crystal)
    phase = Phase(name="b-unique mirror", lattice=lattice, symmetry=symmetry, crystal_frame=crystal)
    recovered = read_json_contract(write_json_contract(phase, tmp_path / "phase.json"))

    direction = np.array([0, 1, 0])
    np.testing.assert_allclose(
        recovered.symmetry.family_vectors(direction), [direction, -direction], atol=1e-12
    )
    np.testing.assert_allclose(recovered.symmetry.setting, symmetry.setting)


def test_legacy_json_recovers_named_mirror_but_keeps_bare_mirror_canonical() -> None:
    for symbol, normal in [("1m1", [0, 1, 0]), ("m", [0, 0, 1])]:
        payload = to_json_contract(SymmetrySpec.from_point_group(symbol))
        payload.pop("setting_rotation", None)
        recovered = from_json_contract(payload)
        np.testing.assert_allclose(
            recovered.family_vectors(normal), [normal, -np.asarray(normal)], atol=1e-12
        )


def test_fixture_loaded_phase_round_trips_via_json_contract() -> None:
    crystal = ReferenceFrame(
        "crystal",
        FrameDomain.CRYSTAL,
        ("a", "b", "c"),
        Handedness.RIGHT,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="No _symmetry_equiv_pos_as_xyz.*")
        warnings.filterwarnings("ignore", message="Issues encountered while parsing CIF:.*")
        warnings.filterwarnings("ignore", message="dict interface is deprecated.*")
        phase = get_phase_fixture("zr_hcp").load_phase(crystal_frame=crystal)
    payload = to_json_contract(phase)
    restored = from_json_contract(payload)
    assert to_json_contract(restored) == payload
