"""Construction-time validation of ``CrystalMap`` (quality program Q3.1).

Each case starts from a valid two-phase 2 x 2 map and breaks exactly one
invariant, then checks that construction fails with the message that names it.
Together they pin every check in ``CrystalMap.__post_init__``, in the order the
checks run, so splitting that function into named steps cannot change which
inputs are accepted or what a user is told when one is not.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from pytex import (
    AcquisitionGeometry,
    CalibrationRecord,
    CrystalMap,
    CrystalMapPhase,
    FrameDomain,
    FrameTransform,
    Handedness,
    Lattice,
    MeasurementQuality,
    OrientationSet,
    Phase,
    ReferenceFrame,
    Rotation,
    SymmetrySpec,
)


def _frame(name: str, domain: FrameDomain, axes: tuple[str, str, str]) -> ReferenceFrame:
    return ReferenceFrame(name=name, domain=domain, axes=axes, handedness=Handedness.RIGHT)


CRYSTAL = _frame("crystal", FrameDomain.CRYSTAL, ("a", "b", "c"))
OTHER_CRYSTAL = _frame("crystal_2", FrameDomain.CRYSTAL, ("a", "b", "c"))
SPECIMEN = _frame("specimen", FrameDomain.SPECIMEN, ("x", "y", "z"))
OTHER_SPECIMEN = _frame("specimen_2", FrameDomain.SPECIMEN, ("x", "y", "z"))
MAP = _frame("map", FrameDomain.MAP, ("x", "y", "z"))
OTHER_MAP = _frame("map_2", FrameDomain.MAP, ("x", "y", "z"))


def _phase(name: str, a: float, frame: ReferenceFrame = CRYSTAL) -> Phase:
    return Phase(
        name=name,
        lattice=Lattice(a, a, a, 90.0, 90.0, 90.0, crystal_frame=frame),
        symmetry=SymmetrySpec.from_point_group("m-3m", reference_frame=frame),
        crystal_frame=frame,
    )


FCC = _phase("fcc", 3.5)
BCC = _phase("bcc", 2.9)


def _entry(phase_id: int, phase: Phase, name: str | None = None) -> CrystalMapPhase:
    return CrystalMapPhase(
        phase_id=phase_id, name=name or phase.name, symmetry=phase.symmetry, phase=phase
    )


def _orientations(count: int = 4, phase: Phase | None = None) -> OrientationSet:
    quaternions = np.array(
        [Rotation.from_bunge_euler(10.0 * index, 0.0, 0.0).quaternion for index in range(count)]
    )
    return OrientationSet.from_quaternions(
        quaternions,
        crystal_frame=CRYSTAL,
        specimen_frame=SPECIMEN,
        phase=phase,
        symmetry=None if phase is None else phase.symmetry,
    )


def _valid() -> dict[str, Any]:
    return {
        "coordinates": np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        "orientations": _orientations(),
        "map_frame": SPECIMEN,
        "phase_entries": (_entry(0, FCC), _entry(1, BCC)),
        "phase_ids": np.array([0, 0, 1, 1]),
        "grid_shape": (2, 2),
        "step_sizes": (1.0, 1.0),
    }


def _hexagonal(**changes: Any) -> dict[str, Any]:
    kwargs = _valid()
    kwargs.update(grid_shape=None, grid_kind="hexagonal", row_lengths=(2, 2))
    kwargs.update(changes)
    return kwargs


def _single_phase(**changes: Any) -> dict[str, Any]:
    kwargs = _valid()
    kwargs.update(phase_entries=(_entry(0, FCC),), phase_ids=None)
    kwargs.update(changes)
    return kwargs


def _acquisition(map_frame: ReferenceFrame | None = None, **extra: Any) -> AcquisitionGeometry:
    transform = (
        None
        if map_frame is None
        else FrameTransform(source=SPECIMEN, target=map_frame, rotation_matrix=np.eye(3))
    )
    return AcquisitionGeometry(
        specimen_frame=SPECIMEN, map_frame=map_frame, specimen_to_map=transform, **extra
    )


def _with(**changes: Any) -> dict[str, Any]:
    kwargs = _valid()
    kwargs.update(changes)
    return kwargs


CASES: list[tuple[str, Callable[[], dict[str, Any]], str]] = [
    ("coordinate shape", lambda: _with(coordinates=np.zeros((4, 1))),
     r"coordinates must have shape \(n, 2\) or \(n, 3\)"),
    ("coordinate count", lambda: _with(coordinates=np.zeros((3, 2))),
     "coordinates and orientations must have matching lengths"),
    ("map frame domain", lambda: _with(map_frame=CRYSTAL), "map or specimen domain"),
    ("duplicate phase id", lambda: _with(phase_entries=(_entry(0, FCC), _entry(0, BCC))),
     "phase_id values must be unique"),
    ("duplicate phase name",
     lambda: _with(phase_entries=(
         _entry(0, FCC), CrystalMapPhase(phase_id=1, name="fcc", symmetry=BCC.symmetry)
     )),
     "names must be unique"),
    ("phase crystal frame",
     lambda: _with(phase_entries=(_entry(0, FCC), _entry(1, _phase("bcc", 2.9, OTHER_CRYSTAL)))),
     "must share OrientationSet.crystal_frame"),
    ("multiphase with orientation phase", lambda: _with(orientations=_orientations(phase=FCC)),
     "Multiphase CrystalMap instances require OrientationSet.phase and"),
    ("phase id count", lambda: _with(phase_ids=np.array([0, 0, 1])),
     "phase_ids must have one entry per orientation"),
    ("negative phase id", lambda: _with(phase_ids=np.array([0, 0, -1, 1])),
     "phase_ids must be non-negative"),
    ("phase ids without entries", lambda: _with(phase_entries=()),
     "phase_ids requires CrystalMap.phase_entries"),
    ("undeclared phase id", lambda: _with(phase_ids=np.array([0, 0, 1, 5])),
     "phase_ids must refer only to declared phase_ids"),
    ("multiphase without ids", lambda: _with(phase_ids=None),
     "Multiphase CrystalMap instances require CrystalMap.phase_ids"),
    ("single phase disagrees with orientations",
     lambda: _single_phase(orientations=_orientations(phase=BCC)),
     r"phase_entries\[0\].phase must match OrientationSet.phase"),
    ("acquisition specimen frame",
     lambda: _with(acquisition_geometry=AcquisitionGeometry(specimen_frame=OTHER_SPECIMEN)),
     "acquisition_geometry.specimen_frame must match"),
    ("acquisition map frame",
     lambda: _with(map_frame=MAP, acquisition_geometry=_acquisition(OTHER_MAP)),
     "acquisition_geometry.map_frame when provided"),
    ("map frame without acquisition map frame",
     lambda: _with(map_frame=MAP, acquisition_geometry=_acquisition()),
     "must equal the specimen frame when no acquisition"),
    ("calibration disagreement",
     lambda: _with(
         calibration_record=CalibrationRecord(source="map"),
         acquisition_geometry=AcquisitionGeometry(
             specimen_frame=SPECIMEN, calibration_record=CalibrationRecord(source="geometry")
         ),
     ),
     "calibration_record must match the acquisition geometry"),
    ("measurement quality disagreement",
     lambda: _with(
         measurement_quality=MeasurementQuality(confidence=0.5),
         acquisition_geometry=AcquisitionGeometry(
             specimen_frame=SPECIMEN, measurement_quality=MeasurementQuality(confidence=0.9)
         ),
     ),
     "measurement_quality must match the acquisition geometry"),
    ("grid dimensionality", lambda: _with(grid_shape=(2, 2, 1)),
     "grid_shape must match the coordinate dimensionality"),
    ("grid sign", lambda: _with(grid_shape=(-2, -2)),
     "grid_shape entries must be strictly positive"),
    ("grid cell count", lambda: _with(grid_shape=(4, 2)),
     "grid_shape must contain exactly one cell per orientation"),
    ("grid kind", lambda: _with(grid_kind="triangular"), "grid_kind must be 'square', 'hexagonal'"),
    ("row length sign", lambda: _hexagonal(row_lengths=(0, 4)),
     "row_lengths entries must be strictly positive"),
    ("empty row lengths", lambda: _hexagonal(row_lengths=()),
     "row_lengths entries must be strictly positive"),
    ("row length count", lambda: _hexagonal(row_lengths=(1, 2)),
     "row_lengths must contain exactly one entry per orientation"),
    ("row length step", lambda: _hexagonal(row_lengths=(1, 3)),
     "hexagonal row lengths may differ by at most one point"),
    ("square without grid", lambda: _with(grid_shape=None, grid_kind="square"),
     "square topology requires grid_shape"),
    ("square with row lengths", lambda: _with(grid_kind="square", row_lengths=(2, 2)),
     "square topology does not use row_lengths"),
    ("hexagonal in 3-D", lambda: _hexagonal(coordinates=np.zeros((4, 3)), step_sizes=None),
     "hexagonal topology requires 2-D coordinates"),
    ("hexagonal with grid", lambda: _hexagonal(grid_shape=(2, 2)),
     "hexagonal topology uses row_lengths, not rectangular grid_shape"),
    ("row lengths without hexagonal kind", lambda: _with(grid_shape=None, row_lengths=(2, 2)),
     "row_lengths requires grid_kind='hexagonal'"),
    ("step dimensionality", lambda: _with(step_sizes=(1.0, 1.0, 1.0)),
     "step_sizes must match the coordinate dimensionality"),
    ("step sign", lambda: _with(step_sizes=(1.0, 0.0)),
     "step_sizes entries must be strictly positive"),
]


@pytest.mark.parametrize(("change", "message"), [(c[1], c[2]) for c in CASES],
                         ids=[c[0] for c in CASES])
def test_each_broken_invariant_is_refused_with_its_message(
    change: Callable[[], dict[str, Any]], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        CrystalMap(**change())


def test_the_valid_map_is_normalized_and_frozen() -> None:
    crystal_map = CrystalMap(**_with(grid_shape=[2, 2], step_sizes=[1, 2]))
    assert crystal_map.grid_shape == (2, 2)
    assert crystal_map.grid_kind == "square"  # implied by a rectangular grid
    assert crystal_map.step_sizes == (1.0, 2.0)
    assert all(isinstance(step, float) for step in crystal_map.step_sizes)
    assert crystal_map.coordinates.flags.writeable is False
    assert crystal_map.phase_ids is not None and crystal_map.phase_ids.flags.writeable is False
    assert crystal_map.phase_ids.dtype == np.int64
    assert isinstance(crystal_map.phase_entries, tuple)


def test_a_single_phase_map_assigns_its_phase_to_every_point() -> None:
    crystal_map = CrystalMap(**_single_phase(phase_entries=(_entry(7, FCC),)))
    assert crystal_map.phase_ids is not None
    assert crystal_map.phase_ids.tolist() == [7, 7, 7, 7]
    assert crystal_map.phase_ids.flags.writeable is False


def test_a_map_without_phases_or_topology_is_accepted_as_is() -> None:
    crystal_map = CrystalMap(
        coordinates=np.zeros((4, 3)), orientations=_orientations(), map_frame=SPECIMEN
    )
    assert crystal_map.phase_ids is None
    assert crystal_map.grid_shape is None and crystal_map.grid_kind is None
    assert crystal_map.row_lengths is None and crystal_map.step_sizes is None


def test_a_hexagonal_map_keeps_integer_row_lengths() -> None:
    coordinates = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2], [1.5, np.sqrt(3) / 2]])
    crystal_map = CrystalMap(**_hexagonal(coordinates=coordinates, row_lengths=[2.0, 2.0]))
    assert crystal_map.row_lengths == (2, 2)
    assert crystal_map.grid_kind == "hexagonal"


def test_consistent_acquisition_metadata_is_accepted() -> None:
    calibration = CalibrationRecord(source="shared")
    quality = MeasurementQuality(confidence=0.8)
    crystal_map = CrystalMap(
        **_with(
            map_frame=MAP,
            calibration_record=calibration,
            measurement_quality=quality,
            acquisition_geometry=_acquisition(
                MAP, calibration_record=calibration, measurement_quality=quality
            ),
        )
    )
    assert crystal_map.map_frame == MAP
