"""Edge cases and error paths of the JSON contracts (quality program Q1.1).

The round trips in ``test_json_contracts.py`` cover the common types. These
tests cover what a malformed or foreign payload does (it must be refused with a
message naming the problem, never half-read) and the types and branches the
round trips miss: hexagonal four-index indices, reciprocal vectors and bases,
and a payload edited so that an orientation's symmetry or a plane's phase no
longer agrees with the rest, which must be refused rather than read into an
inconsistent object.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pytex import (
    JSON_CONTRACT_SCHEMA_VERSION,
    CrystalPlane,
    DiffractionPattern,
    MillerBravaisDirection,
    MillerBravaisPlane,
    MillerIndex,
    Orientation,
    ReciprocalLatticeVector,
    Rotation,
    SymmetrySpec,
    from_json_contract,
    get_phase_fixture,
    read_json_contract,
    to_json_contract,
)
from pytex.core import crystal_frame, specimen_frame


@pytest.fixture(scope="module")
def hcp() -> Any:
    return get_phase_fixture("zr_hcp").load_phase(crystal_frame=crystal_frame())


@pytest.fixture(scope="module")
def fcc() -> Any:
    return get_phase_fixture("ni_fcc").load_phase(crystal_frame=crystal_frame())


def _round_trip(obj: Any) -> Any:
    payload = to_json_contract(obj)
    assert payload["schema_version"] == JSON_CONTRACT_SCHEMA_VERSION
    json.dumps(payload, allow_nan=False)  # the payload is strict JSON
    restored = from_json_contract(payload)
    assert to_json_contract(restored) == payload
    return restored


def test_four_index_planes_and_directions_round_trip(hcp: Any) -> None:
    plane = _round_trip(MillerBravaisPlane([1, 0, -1, 2], phase=hcp))
    direction = _round_trip(MillerBravaisDirection([2, -1, -1, 0], phase=hcp))
    assert plane.indices.tolist() == [1, 0, -1, 2]
    assert direction.indices.tolist() == [2, -1, -1, 0]
    assert plane.phase.symmetry.point_group == "6/mmm"


def test_reciprocal_vectors_and_bases_round_trip(fcc: Any) -> None:
    vector = _round_trip(ReciprocalLatticeVector(coordinates=[1.0, 1.0, 1.0], phase=fcc))
    np.testing.assert_array_equal(vector.coordinates, [1.0, 1.0, 1.0])
    for basis in (fcc.lattice.direct_basis(), fcc.lattice.reciprocal_basis()):
        restored = _round_trip(basis)
        np.testing.assert_array_equal(restored.matrix, basis.matrix)
        assert restored.kind == basis.kind


def test_a_tampered_plane_phase_is_refused_not_silently_mixed(fcc: Any, hcp: Any) -> None:
    payload = to_json_contract(CrystalPlane(MillerIndex([1, 1, 1], phase=fcc), phase=fcc))
    payload["phase"] = to_json_contract(hcp)
    with pytest.raises(ValueError, match=r"CrystalPlane.miller.phase must match"):
        from_json_contract(payload)


def _cubic_orientation(fcc: Any) -> Orientation:
    return Orientation(
        rotation=Rotation.from_bunge_euler(10.0, 20.0, 30.0),
        crystal_frame=fcc.crystal_frame,
        specimen_frame=specimen_frame(),
        symmetry=fcc.symmetry,
        phase=fcc,
    )


def test_a_tampered_orientation_symmetry_is_refused(fcc: Any) -> None:
    payload = to_json_contract(_cubic_orientation(fcc))
    payload["symmetry"] = to_json_contract(
        SymmetrySpec.from_point_group("432", reference_frame=fcc.crystal_frame)
    )
    with pytest.raises(ValueError, match=r"Orientation.phase.symmetry must match"):
        from_json_contract(payload)


def test_a_diffraction_pattern_orientation_resists_tampering() -> None:
    from tests.unit.test_json_contracts import _sample_diffraction_geometry

    geometry, phase = _sample_diffraction_geometry()
    pattern = DiffractionPattern(
        coordinates_px=np.array([[200.0, 220.0], [256.0, 260.0]]),
        intensities=np.array([10.0, 4.0]),
        geometry=geometry,
        phase=phase,
        orientation=Orientation(
            rotation=Rotation.from_bunge_euler(0.0, 45.0, 0.0),
            crystal_frame=phase.crystal_frame,
            specimen_frame=geometry.specimen_frame,
            symmetry=phase.symmetry,
            phase=phase,
        ),
    )
    _round_trip(pattern)
    payload = to_json_contract(pattern)
    payload["orientation"]["symmetry"] = to_json_contract(
        SymmetrySpec.identity(reference_frame=phase.crystal_frame)
    )
    with pytest.raises(ValueError, match=r"Orientation.phase.symmetry must match"):
        from_json_contract(payload)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"schema_id": "pytex.core.lattice"}, "Expected schema_id 'pytex.core.rotation'"),
        ({"schema_version": "0.0.0"}, "Unsupported schema_version '0.0.0'"),
    ],
)
def test_a_payload_of_the_wrong_kind_or_version_is_refused(
    change: dict[str, str], message: str
) -> None:
    payload = to_json_contract(Rotation.identity())
    payload.update(change)
    from pytex._contract_orientations import _deserialize_rotation

    with pytest.raises(ValueError, match=message):
        _deserialize_rotation(payload)


def test_from_json_contract_needs_a_known_string_schema_id() -> None:
    with pytest.raises(ValueError, match="must contain a string schema_id"):
        from_json_contract({"schema_id": 7})
    with pytest.raises(ValueError, match="must contain a string schema_id"):
        from_json_contract({})
    with pytest.raises(ValueError, match=r"No JSON contract deserializer.*pytex\.core\.nothing"):
        from_json_contract({"schema_id": "pytex.core.nothing"})


def test_to_json_contract_refuses_an_unregistered_type() -> None:
    with pytest.raises(TypeError, match="No JSON contract serializer registered for dict"):
        to_json_contract({"not": "a pytex object"})


def test_a_contract_file_must_hold_an_object(tmp_path: Path) -> None:
    path = tmp_path / "list.json"
    path.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="must decode to an object"):
        read_json_contract(path)
