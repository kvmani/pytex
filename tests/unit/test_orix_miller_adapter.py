from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from pytex import (
    BasisKind,
    CrystalDirection,
    FrameDomain,
    Handedness,
    Lattice,
    MillerDirection,
    MillerDirectionSet,
    MillerPlane,
    MillerPlaneSet,
    Phase,
    ReferenceFrame,
    Rotation,
    SymmetrySpec,
    direction_from_orix_miller,
    from_orix_miller,
    plane_from_orix_miller,
    to_orix_direction,
    to_orix_miller_direction,
    to_orix_miller_plane,
    to_orix_phase,
    to_orix_rotation,
)


def _make_phase() -> Phase:
    crystal = ReferenceFrame(
        name="crystal",
        domain=FrameDomain.CRYSTAL,
        axes=("a", "b", "c"),
        handedness=Handedness.RIGHT,
    )
    lattice = Lattice(3.6, 3.6, 3.6, 90.0, 90.0, 90.0, crystal_frame=crystal)
    symmetry = SymmetrySpec.from_point_group("m-3m", reference_frame=crystal)
    return Phase("fcc_demo", lattice=lattice, symmetry=symmetry, crystal_frame=crystal)


def test_orix_miller_adapter_round_trip_for_scalars_and_sets() -> None:
    phase = _make_phase()

    plane = MillerPlane.from_hkl([1, 0, 0], phase=phase)
    direction = MillerDirection.from_uvw([1, 1, 0], phase=phase)
    plane_set = MillerPlaneSet.from_hkl([[1, 0, 0], [1, 1, 1]], phase=phase)
    direction_set = MillerDirectionSet.from_uvw([[1, 0, 0], [1, 1, 0]], phase=phase)

    orix_phase = to_orix_phase(phase)
    assert getattr(orix_phase, "name", None) == phase.name

    recovered_plane = from_orix_miller(to_orix_miller_plane(plane), phase=phase)
    recovered_direction = from_orix_miller(to_orix_miller_direction(direction), phase=phase)
    recovered_plane_set = from_orix_miller(to_orix_miller_plane(plane_set), phase=phase)
    recovered_direction_set = from_orix_miller(to_orix_miller_direction(direction_set), phase=phase)

    assert isinstance(recovered_plane, MillerPlane)
    assert isinstance(recovered_direction, MillerDirection)
    assert isinstance(recovered_plane_set, MillerPlaneSet)
    assert isinstance(recovered_direction_set, MillerDirectionSet)
    assert_array_equal(recovered_plane.indices, plane.indices)
    assert_array_equal(recovered_direction.indices, direction.indices)
    assert_array_equal(recovered_plane_set.indices, plane_set.indices)
    assert_array_equal(recovered_direction_set.indices, direction_set.indices)


def test_orix_rotation_adapter_preserves_scalar_first_quaternion_ordering() -> None:
    rotation = Rotation.from_axis_angle([0.0, 0.0, 1.0], np.pi / 3.0)

    orix_rotation = to_orix_rotation(rotation)
    quaternions = np.asarray(
        getattr(orix_rotation, "data", orix_rotation),
        dtype=np.float64,
    ).reshape(-1, 4)

    assert_allclose(quaternions[0], rotation.quaternion, atol=1e-12)


def test_exported_hexagonal_vectors_retain_direct_and_reciprocal_metric() -> None:
    crystal = _make_phase().crystal_frame
    phase = Phase(
        "hexagonal",
        lattice=Lattice(3, 3, 5, 90, 90, 120, crystal_frame=crystal),
        symmetry=SymmetrySpec.from_point_group("6/mmm", reference_frame=crystal),
        crystal_frame=crystal,
    )
    plane = MillerPlane.from_hkl([1, 0, 1], phase=phase)
    direction = MillerDirection.from_uvw([1, 1, 1], phase=phase)

    # For this cell |a + b| = a and c is perpendicular to the basal plane.
    assert_allclose(to_orix_miller_direction(direction).norm, np.sqrt(9 + 25))
    assert_allclose(to_orix_miller_plane(plane).norm, np.sqrt(4 / 27 + 1 / 25))


def test_scalar_orix_direction_preserves_reciprocal_basis_in_an_orthorhombic_cell() -> None:
    from orix.vector import Miller

    crystal = _make_phase().crystal_frame
    phase = Phase(
        "orthorhombic",
        lattice=Lattice(2, 3, 5, 90, 90, 90, crystal_frame=crystal),
        symmetry=SymmetrySpec.from_point_group("mmm", reference_frame=crystal),
        crystal_frame=crystal,
    )
    # Reciprocal [1.5, 1, 2] has Cartesian components h/a, k/b and l/c.
    expected = np.array([3 / 4, 1 / 3, 2 / 5])
    source = CrystalDirection([1.5, 1, 2], phase=phase, basis_kind=BasisKind.RECIPROCAL)
    exported = to_orix_direction(source)
    assert exported.coordinate_format == "hkl"
    assert_allclose(exported.data[0], expected, atol=1e-12)

    incoming = Miller(hkl=[1.5, 1, 2], phase=to_orix_phase(phase))
    recovered = direction_from_orix_miller(incoming, phase=phase)
    assert recovered.basis_kind is BasisKind.RECIPROCAL
    assert_allclose(recovered.coordinates, [1.5, 1, 2], atol=1e-12)
    assert_allclose(recovered.unit_vector, expected / np.linalg.norm(expected), atol=1e-12)


def test_scalar_orix_direction_validates_four_index_fallback_before_casting() -> None:
    crystal = _make_phase().crystal_frame
    phase = Phase(
        "hexagonal",
        lattice=Lattice(3, 3, 5, 90, 90, 120, crystal_frame=crystal),
        symmetry=SymmetrySpec.from_point_group("6/mmm", reference_frame=crystal),
        crystal_frame=crystal,
    )
    almost_integral = SimpleNamespace(UVTW=[2 - 1e-12, -1, -1, 0])
    direction = direction_from_orix_miller(almost_integral, phase=phase)
    assert_allclose(direction.unit_vector, [1, 0, 0], atol=1e-12)
    with pytest.raises(ValueError, match="integer Miller indices"):
        direction_from_orix_miller(SimpleNamespace(UVTW=[1.5, -1, -0.5, 0]), phase=phase)


@pytest.mark.parametrize("attr, indices", [("hkl", [1, 2, 1]), ("hkil", [1, 2, -3, 1])])
def test_plane_import_distinguishes_roundoff_from_fractional_indices(
    attr: str, indices: list[int],
) -> None:
    phase = _make_phase()
    values = np.array(indices, dtype=float)
    values[0] -= 1e-12
    incoming = SimpleNamespace(**{attr: values})
    assert_array_equal(plane_from_orix_miller(incoming, phase=phase).miller.indices, [1, 2, 1])
    values[0] = 1.5
    with pytest.raises(ValueError, match="integer Miller indices"):
        plane_from_orix_miller(incoming, phase=phase)
