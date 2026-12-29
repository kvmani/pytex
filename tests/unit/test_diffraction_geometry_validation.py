"""``DiffractionGeometry`` and ``KinematicSimulation.simulate_spots`` refuse an inconsistent setup.

The geometry is the single authority on where a diffracted beam lands, so it checks every field
and every context record against the others when it is made. Each test below is one of those
checks, with the message that names what is wrong. ``test_domain_models.py`` covers the valid
geometries and the first refusals; these are the ones no test reached.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pytex.core import (
    AcquisitionGeometry,
    CalibrationRecord,
    FrameDomain,
    FrameTransform,
    Handedness,
    Lattice,
    MeasurementQuality,
    Orientation,
    Phase,
    ReferenceFrame,
    Rotation,
    ScatteringSetup,
    SymmetrySpec,
    ZoneAxis,
)
from pytex.diffraction import DiffractionGeometry, KinematicSimulation

CRYSTAL = ReferenceFrame("crystal", FrameDomain.CRYSTAL, ("a", "b", "c"), Handedness.RIGHT)
SPECIMEN = ReferenceFrame("specimen", FrameDomain.SPECIMEN, ("x", "y", "z"), Handedness.RIGHT)
DETECTOR = ReferenceFrame("detector", FrameDomain.DETECTOR, ("u", "v", "n"), Handedness.RIGHT)
LAB = ReferenceFrame("lab", FrameDomain.LABORATORY, ("X", "Y", "Z"), Handedness.RIGHT)
OTHER_SPECIMEN = ReferenceFrame("sample", FrameDomain.SPECIMEN, ("x", "y", "z"), Handedness.RIGHT)
OTHER_LAB = ReferenceFrame("room", FrameDomain.LABORATORY, ("X", "Y", "Z"), Handedness.RIGHT)


def _geometry(**changes: Any) -> DiffractionGeometry:
    fields: dict[str, Any] = {
        "detector_frame": DETECTOR,
        "specimen_frame": SPECIMEN,
        "laboratory_frame": LAB,
        "beam_energy_kev": 20.0,
        "camera_length_mm": 100.0,
        "pattern_center": np.array([0.5, 0.5, 0.7]),
        "detector_pixel_size_um": (60.0, 60.0),
        "detector_shape": (480, 480),
    }
    fields.update(changes)
    return DiffractionGeometry(**fields)


def _acquisition(**changes: Any) -> AcquisitionGeometry:
    specimen = changes.pop("specimen_frame", SPECIMEN)
    lab = changes.pop("laboratory_frame", LAB)
    to_lab = changes.pop(
        "specimen_to_laboratory",
        FrameTransform(source=specimen, target=lab, rotation_matrix=np.eye(3)),
    )
    fields: dict[str, Any] = {
        "specimen_frame": specimen,
        "modality": "tem",
        "detector_frame": DETECTOR,
        "laboratory_frame": lab,
        "specimen_to_detector": FrameTransform(
            source=specimen, target=DETECTOR, rotation_matrix=np.eye(3)
        ),
        "specimen_to_laboratory": to_lab,
    }
    fields.update(changes)
    return AcquisitionGeometry(**fields)


def _quarter_turn_about_z() -> np.ndarray:
    return np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"specimen_frame": CRYSTAL}, r"specimen_frame must belong to the specimen domain"),
        ({"laboratory_frame": SPECIMEN}, r"laboratory_frame must belong to the laboratory"),
        ({"beam_energy_kev": 0.0}, r"beam_energy_kev must be strictly positive"),
        ({"camera_length_mm": -1.0}, r"camera_length_mm must be strictly positive"),
        ({"detector_pixel_size_um": (60.0,)}, r"detector_pixel_size_um must have length 2"),
        ({"detector_shape": (480, 480, 3)}, r"detector_shape must have length 2"),
        ({"detector_pixel_size_um": (60.0, 0.0)}, r"pixel_size_um values must be strictly"),
        ({"detector_shape": (480, 0)}, r"detector_shape values must be strictly positive"),
        ({"tilt_degrees": (0.0, 0.0)}, r"tilt_degrees must contain exactly three values"),
        ({"pattern_center": np.array([0.5, np.nan, 0.7])}, r"pattern_center must be finite"),
        ({"pattern_center": np.array([1.2, 0.5, 0.7])}, r"x and y components must lie in"),
        ({"pattern_center": np.array([0.5, 0.5, 0.0])}, r"z component must be positive"),
        ({"specimen_to_lab_matrix": np.diag([1.0, 1.0, -1.0])}, r"must be a rotation matrix"),
    ],
)
def test_the_geometry_refuses_an_impossible_field(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _geometry(**changes)


def test_the_geometry_refuses_an_acquisition_record_on_another_specimen() -> None:
    acquisition = _acquisition(specimen_frame=OTHER_SPECIMEN)
    with pytest.raises(ValueError, match=r"acquisition_geometry\.specimen_frame must match"):
        _geometry(acquisition_geometry=acquisition)


def test_the_geometry_refuses_an_acquisition_record_in_another_laboratory() -> None:
    acquisition = _acquisition(laboratory_frame=OTHER_LAB)
    with pytest.raises(ValueError, match=r"acquisition_geometry\.laboratory_frame must match"):
        _geometry(acquisition_geometry=acquisition)


def test_the_geometry_needs_a_specimen_to_laboratory_transform_without_translation() -> None:
    shifted = FrameTransform(
        source=SPECIMEN,
        target=LAB,
        rotation_matrix=np.eye(3),
        translation_vector=np.array([0.0, 0.0, 1.0]),
    )
    with pytest.raises(ValueError, match=r"requires a zero-translation specimen_to_laboratory"):
        _geometry(acquisition_geometry=_acquisition(specimen_to_laboratory=shifted))


def test_the_geometry_refuses_a_specimen_rotation_its_acquisition_record_contradicts() -> None:
    turned = FrameTransform(source=SPECIMEN, target=LAB, rotation_matrix=_quarter_turn_about_z())
    with pytest.raises(ValueError, match=r"specimen_to_lab_matrix must match the acquisition"):
        _geometry(acquisition_geometry=_acquisition(specimen_to_laboratory=turned))


def test_the_geometry_refuses_an_acquisition_record_that_names_no_laboratory() -> None:
    # The record must name the geometry's own laboratory frame, which is never the specimen
    # frame, so a record the geometry accepts always carries the specimen-to-laboratory
    # transform that the rotation check compares.
    acquisition = _acquisition(laboratory_frame=None, specimen_to_laboratory=None)
    with pytest.raises(ValueError, match=r"acquisition_geometry\.laboratory_frame must match"):
        _geometry(acquisition_geometry=acquisition)


def test_the_geometry_refuses_a_calibration_its_acquisition_record_contradicts() -> None:
    recorded = CalibrationRecord(source="pattern-fit", status="refined", residual_error=0.2)
    stated = CalibrationRecord(source="manual", status="nominal")
    with pytest.raises(ValueError, match=r"calibration_record must match the acquisition"):
        _geometry(
            acquisition_geometry=_acquisition(calibration_record=recorded),
            calibration_record=stated,
        )


def test_the_geometry_refuses_a_quality_record_its_acquisition_record_contradicts() -> None:
    recorded = MeasurementQuality(confidence=0.9, valid_fraction=0.98, masked_fraction=0.02)
    stated = MeasurementQuality(confidence=0.5, valid_fraction=0.9, masked_fraction=0.1)
    with pytest.raises(ValueError, match=r"measurement_quality must match the acquisition"):
        _geometry(
            acquisition_geometry=_acquisition(measurement_quality=recorded),
            measurement_quality=stated,
        )


@pytest.mark.parametrize(
    ("setup", "message"),
    [
        (
            {"laboratory_frame": OTHER_LAB},
            r"scattering_setup\.laboratory_frame must match",
        ),
        (
            {"radiation_type": "xray"},
            r"supports only electron or generic scattering setups",
        ),
        (
            {"incident_beam_direction": np.array([1.0, 0.0, 0.0])},
            r"beam_direction_lab must match the scattering setup",
        ),
        (
            {"beam_energy_kev": 30.0},
            r"beam_energy_kev must match the scattering setup",
        ),
    ],
)
def test_the_geometry_refuses_a_scattering_setup_that_disagrees(
    setup: dict[str, Any], message: str
) -> None:
    fields: dict[str, Any] = {
        "laboratory_frame": LAB,
        "beam_energy_kev": 20.0,
        "incident_beam_direction": np.array([0.0, 0.0, 1.0]),
    }
    fields.update(setup)
    with pytest.raises(ValueError, match=message):
        _geometry(scattering_setup=ScatteringSetup(**fields))


# ------------------------------------------------------------------------------ simulate_spots


def _phase() -> Phase:
    lattice = Lattice(3.0, 3.0, 3.0, 90.0, 90.0, 90.0, crystal_frame=CRYSTAL)
    return Phase(
        name="demo",
        lattice=lattice,
        symmetry=SymmetrySpec.identity(reference_frame=CRYSTAL),
        crystal_frame=CRYSTAL,
    )


def _spot_geometry() -> DiffractionGeometry:
    return _geometry(
        beam_energy_kev=200.0,
        camera_length_mm=150.0,
        detector_pixel_size_um=(50.0, 50.0),
        detector_shape=(1024, 1024),
    )


def _orientation(**changes: Any) -> Orientation:
    fields: dict[str, Any] = {
        "rotation": Rotation.identity(),
        "crystal_frame": CRYSTAL,
        "specimen_frame": SPECIMEN,
        "symmetry": SymmetrySpec.identity(reference_frame=CRYSTAL),
    }
    fields.update(changes)
    return Orientation(**fields)


MILLER = np.array([[1, 0, 0], [-1, 0, 0], [0, 0, 1]])


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"excitation_sigma_inv_angstrom": 0.0}, r"excitation_sigma_inv_angstrom must be"),
        ({"foil_thickness_angstrom": np.inf}, r"foil_thickness_angstrom must be finite"),
        ({"foil_thickness_angstrom": -5.0}, r"foil_thickness_angstrom must be finite"),
    ],
)
def test_the_simulation_refuses_impossible_settings(
    settings: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        KinematicSimulation.simulate_spots(_spot_geometry(), _phase(), MILLER, **settings)


def test_the_simulation_refuses_an_orientation_from_another_crystal_frame() -> None:
    other_crystal = ReferenceFrame("other", FrameDomain.CRYSTAL, ("a", "b", "c"))
    orientation = _orientation(
        crystal_frame=other_crystal,
        symmetry=SymmetrySpec.identity(reference_frame=other_crystal),
    )
    with pytest.raises(ValueError, match=r"orientation\.crystal_frame must match phase"):
        KinematicSimulation.simulate_spots(
            _spot_geometry(), _phase(), MILLER, orientation=orientation
        )


def test_the_simulation_refuses_an_orientation_to_another_specimen_frame() -> None:
    orientation = _orientation(specimen_frame=OTHER_SPECIMEN)
    with pytest.raises(ValueError, match=r"orientation\.specimen_frame must match geometry"):
        KinematicSimulation.simulate_spots(
            _spot_geometry(), _phase(), MILLER, orientation=orientation
        )


def test_a_zone_that_holds_none_of_the_reflections_gives_an_empty_pattern() -> None:
    phase = _phase()
    simulation = KinematicSimulation.simulate_spots(
        _spot_geometry(),
        phase,
        np.array([[0, 0, 1], [0, 0, 2]]),
        zone_axis=ZoneAxis(indices=np.array([0, 0, 1]), phase=phase),
        max_excitation_error_inv_angstrom=0.2,
    )
    assert simulation.spots == ()
    assert simulation.reflection_families == ()


def test_the_simulation_refuses_an_orientation_of_another_phase() -> None:
    lattice = Lattice(4.0, 4.0, 4.0, 90.0, 90.0, 90.0, crystal_frame=CRYSTAL)
    other = Phase(
        name="other",
        lattice=lattice,
        symmetry=SymmetrySpec.identity(reference_frame=CRYSTAL),
        crystal_frame=CRYSTAL,
    )
    with pytest.raises(ValueError, match=r"orientation\.phase must match phase when specified"):
        KinematicSimulation.simulate_spots(
            _spot_geometry(), _phase(), MILLER, orientation=_orientation(phase=other)
        )
