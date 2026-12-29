from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pytex.core import (
    EulerSet,
    FrameDomain,
    Handedness,
    QuaternionSet,
    ReferenceFrame,
    RotationSet,
    VectorSet,
)


def make_frame(name: str = "specimen") -> ReferenceFrame:
    return ReferenceFrame(
        name=name,
        domain=FrameDomain.SPECIMEN,
        axes=("x", "y", "z"),
        handedness=Handedness.RIGHT,
    )


def test_vector_set_is_read_only_and_preserves_frame() -> None:
    frame = make_frame()
    vectors = VectorSet(values=[[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]], reference_frame=frame)
    assert vectors.reference_frame == frame
    assert vectors.values.flags.writeable is False
    assert_allclose(vectors.normalized().values, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def test_euler_set_round_trips_through_rotation_set() -> None:
    eulers = EulerSet(angles=[[45.0, 35.0, 15.0], [90.0, 10.0, 5.0]], convention="bunge")
    rotation_set = eulers.to_rotation_set()
    recovered = rotation_set.as_euler_set(convention="bunge", degrees=True)
    assert recovered.convention == "bunge"
    assert_allclose(
        RotationSet.from_euler_set(recovered).as_matrices(),
        rotation_set.as_matrices(),
        atol=1e-8,
    )


def test_quaternion_set_normalizes_input() -> None:
    quaternion_set = QuaternionSet(quaternions=[[2.0, 0.0, 0.0, 0.0]])
    assert_allclose(quaternion_set.quaternions, [[1.0, 0.0, 0.0, 0.0]])


def test_rotation_set_applies_pairwise_to_vector_set() -> None:
    frame = make_frame()
    rotation_set = EulerSet(
        angles=[[90.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        convention="bunge",
        degrees=True,
    ).to_rotation_set()
    vectors = VectorSet(values=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], reference_frame=frame)
    rotated = rotation_set.apply(vectors)
    assert isinstance(rotated, VectorSet)
    assert rotated.reference_frame == frame
    assert rotated.values.shape == (2, 3)


def test_rotation_set_rejects_mismatched_vector_count() -> None:
    rotation_set = EulerSet(angles=[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]).to_rotation_set()
    with pytest.raises(ValueError):
        rotation_set.apply([[1.0, 0.0, 0.0]])


def test_rotation_set_axis_angle_round_trip_is_vectorized() -> None:
    rotation_set = RotationSet.from_axes_angles(
        axes=np.array([[0.0, 0.0, 1.0], [1.0, 1.0, 0.0]]),
        angles_rad=np.array([np.pi / 2.0, np.pi / 3.0]),
    )
    axes, angles = rotation_set.to_axes_angles()
    recovered = RotationSet.from_axes_angles(axes, angles)
    assert_allclose(recovered.as_matrices(), rotation_set.as_matrices(), atol=1e-8)


def test_rotation_set_rodrigues_round_trip_matches_axis_angle_behavior() -> None:
    rotation_set = RotationSet.from_axes_angles(
        axes=np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
        angles_rad=np.array([np.pi / 2.0, np.pi]),
    )
    standard = rotation_set.to_rodrigues()
    frank = rotation_set.to_rodrigues(frank=True)
    recovered_standard = RotationSet.from_rodrigues(standard)
    recovered_frank = RotationSet.from_rodrigues(frank, frank=True)
    assert_allclose(recovered_standard.as_matrices(), rotation_set.as_matrices(), atol=1e-8)
    assert_allclose(recovered_frank.as_matrices(), rotation_set.as_matrices(), atol=1e-8)
    assert_allclose(standard[0], [0.0, 0.0, 1.0], atol=1e-8)
    assert_allclose(frank[0], [0.0, 0.0, 1.0, 1.0], atol=1e-8)
    assert np.isinf(frank[1, 3])


def test_rotation_set_from_matrices_matches_original_rotations() -> None:
    original = EulerSet(angles=[[45.0, 35.0, 15.0], [90.0, 0.0, 0.0]]).to_rotation_set()
    recovered = RotationSet.from_matrices(original.as_matrices())
    assert_allclose(recovered.as_matrices(), original.as_matrices(), atol=1e-8)


# --- Q1.2: invariants, analytic values and error paths of the batch types ---

from hypothesis import example, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from pytex.core import Rotation  # noqa: E402
from pytex.core.batches import normalize_euler_convention_name  # noqa: E402
from tests.hypothesis_budget import examples  # noqa: E402

_ANGLE = st.floats(min_value=-360.0, max_value=360.0, allow_nan=False, allow_infinity=False)
_TRIPLES = st.lists(st.tuples(_ANGLE, _ANGLE, _ANGLE), min_size=1, max_size=6)


def _bunge_passive_matrix(phi1: float, big_phi: float, phi2: float) -> np.ndarray:
    """Bunge (1982), Texture Analysis in Materials Science, eq. 2.16 (angles in degrees)."""

    c1, s1 = np.cos(np.radians(phi1)), np.sin(np.radians(phi1))
    c, s = np.cos(np.radians(big_phi)), np.sin(np.radians(big_phi))
    c2, s2 = np.cos(np.radians(phi2)), np.sin(np.radians(phi2))
    return np.array(
        [
            [c1 * c2 - s1 * s2 * c, s1 * c2 + c1 * s2 * c, s2 * s],
            [-c1 * s2 - s1 * c2 * c, -s1 * s2 + c1 * c2 * c, c2 * s],
            [s1 * s, -c1 * s, c],
        ]
    )


@pytest.mark.parametrize(
    ("alias", "canonical"),
    [
        ("bunge", "bunge"),
        (" Bunge_ZXZ ", "bunge"),
        ("ZXZ", "bunge"),
        ("matthies", "matthies"),
        ("matthies_zyz", "matthies"),
        ("abg", "abg"),
        ("ABG_ZYZ", "abg"),
        ("zyz", "abg"),
    ],
)
def test_euler_convention_aliases_resolve(alias: str, canonical: str) -> None:
    assert normalize_euler_convention_name(alias) == canonical


def test_unknown_euler_convention_lists_the_supported_names() -> None:
    with pytest.raises(ValueError, match=r"Unsupported Euler convention 'roe'.*bunge"):
        normalize_euler_convention_name("roe")
    with pytest.raises(ValueError, match="Unsupported Euler convention"):
        EulerSet(angles=[[0.0, 0.0, 0.0]], convention="xyz")


def test_bunge_rotation_matrix_is_the_transpose_of_bunges_passive_matrix() -> None:
    triples = [(30.0, 40.0, 50.0), (0.0, 90.0, 0.0), (270.0, 135.0, 10.0), (12.0, 0.0, 78.0)]
    matrices = EulerSet(angles=triples, convention="bunge").to_rotation_set().as_matrices()
    for matrix, triple in zip(matrices, triples, strict=True):
        assert_allclose(matrix, _bunge_passive_matrix(*triple).T, atol=1e-14)


@settings(max_examples=examples(40))
@given(_TRIPLES, st.sampled_from(["bunge", "matthies", "abg"]), st.booleans())
def test_vectorized_euler_conversion_matches_the_scalar_rotation(
    triples: list[tuple[float, float, float]], convention: str, degrees: bool
) -> None:
    angles = np.asarray(triples) if degrees else np.radians(triples)
    batch = EulerSet(angles=angles, convention=convention, degrees=degrees).to_rotation_set()
    for matrix, row in zip(batch.as_matrices(), angles, strict=True):
        scalar = Rotation.from_euler(*row, convention=convention, degrees=degrees)
        assert_allclose(matrix, scalar.as_matrix(), atol=1e-12)


@settings(max_examples=examples(40))
@given(_TRIPLES, st.sampled_from(["bunge", "matthies"]), st.booleans())
# Found by the explore profile: Phi = 1.19e-7 degrees has |sin Phi| = 2.1e-9,
# below the documented degeneracy threshold, so Phi is reported as exactly 0.
@example([(0.0, 1.192092896e-07, 0.0)], "bunge", True)
def test_euler_angles_round_trip_to_the_same_rotations(
    triples: list[tuple[float, float, float]], convention: str, degrees: bool
) -> None:
    rotations = EulerSet(angles=triples, convention="bunge").to_rotation_set()
    eulers = rotations.as_euler_set(convention=convention, degrees=degrees)
    assert eulers.convention == convention
    assert eulers.degrees is degrees
    # Below |sin Phi| = 1e-8 (orientation._EULER_DEGENERATE_SIN) the outer angles
    # are combined and Phi is snapped to 0 or pi by design, which moves a matrix
    # entry by at most about that much; elsewhere the round trip is exact to
    # rounding.
    assert_allclose(eulers.to_rotation_set().as_matrices(), rotations.as_matrices(), atol=2e-8)


@settings(max_examples=examples(40))
@given(_TRIPLES)
def test_rotation_matrices_are_proper_orthogonal_and_apply_inverts(
    triples: list[tuple[float, float, float]],
) -> None:
    rotations = EulerSet(angles=triples).to_rotation_set()
    matrices = rotations.as_matrices()
    identity = np.broadcast_to(np.eye(3), matrices.shape)
    assert_allclose(np.einsum("nij,nkj->nik", matrices, matrices), identity, atol=1e-12)
    assert_allclose(np.linalg.det(matrices), 1.0, atol=1e-12)
    vectors = np.tile([0.3, -1.2, 2.0], (len(rotations), 1))
    rotated = rotations.apply(vectors)
    assert_allclose(rotated, np.einsum("nij,nj->ni", matrices, vectors), atol=1e-12)
    assert_allclose(rotations.apply_inverse(rotated), vectors, atol=1e-12)
    assert_allclose(np.linalg.norm(rotated, axis=1), np.linalg.norm(vectors, axis=1))


def test_a_shared_vector_is_rotated_by_every_rotation() -> None:
    rotations = RotationSet.from_axes_angles(
        [[0.0, 0.0, 1.0]] * 4, np.radians([0.0, 90.0, 180.0, 270.0])
    )
    rotated = rotations.apply([1.0, 0.0, 0.0])
    assert_allclose(rotated, [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], atol=1e-15)
    assert rotated.flags.writeable is False
    back = rotations.apply_inverse([0.0, 1.0, 0.0])
    assert_allclose(back, [[0, 1, 0], [1, 0, 0], [0, -1, 0], [-1, 0, 0]], atol=1e-15)
    assert back.flags.writeable is False


def test_apply_inverse_keeps_the_vector_set_frame() -> None:
    frame = make_frame("crystal")
    rotations = RotationSet.from_axes_angles([[1.0, 0.0, 0.0]] * 2, np.radians([90.0, -90.0]))
    vectors = VectorSet(values=[[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], reference_frame=frame)
    back = rotations.apply_inverse(vectors)
    assert isinstance(back, VectorSet)
    assert back.reference_frame == frame
    assert_allclose(back.values, [[0, 0, -1], [0, 0, 1]], atol=1e-15)


@pytest.mark.parametrize("method", ["apply", "apply_inverse"])
def test_apply_rejects_wrong_shapes_and_row_counts(method: str) -> None:
    rotations = RotationSet(quaternions=[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    operation = getattr(rotations, method)
    with pytest.raises(ValueError, match=r"shape \(3,\) or \(n, 3\)"):
        operation([[1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="same number of rows"):
        operation([[1.0, 0.0, 0.0]] * 3)
    vectors = VectorSet(values=[[1.0, 0.0, 0.0]] * 3, reference_frame=make_frame())
    with pytest.raises(ValueError, match="same number of rows"):
        operation(vectors)


def test_indexing_returns_a_row_or_a_typed_batch() -> None:
    frame = make_frame()
    vectors = VectorSet(values=[[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]],
                        reference_frame=frame)
    assert len(vectors) == 3
    assert_allclose(vectors[1], [0.0, 2.0, 0.0])
    assert isinstance(vectors[1:], VectorSet) and vectors[1:].reference_frame == frame
    assert_allclose(vectors.subset([True, False, True]).as_array(), [[1, 0, 0], [0, 0, 3]])

    eulers = EulerSet(angles=[[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]], convention="matthies",
                      degrees=True)
    assert len(eulers) == 2
    assert_allclose(eulers[0], [10.0, 20.0, 30.0])
    tail = eulers[1:]
    assert isinstance(tail, EulerSet) and (tail.convention, tail.degrees) == ("matthies", True)
    picked = eulers.subset([1])
    assert picked.convention == "matthies"
    assert_allclose(picked.as_array(), [[40.0, 50.0, 60.0]])

    quaternions = QuaternionSet(quaternions=[[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 2.0]])
    assert len(quaternions) == 2
    assert_allclose(quaternions[1], [0.0, 0.0, 0.0, 1.0])
    assert isinstance(quaternions[:1], QuaternionSet)
    assert_allclose(quaternions.subset([1]).as_array(), [[0.0, 0.0, 0.0, 1.0]])
    assert_allclose(quaternions.to_rotation_set().quaternions, quaternions.quaternions)

    rotations = quaternions.to_rotation_set()
    assert isinstance(rotations[1], Rotation)
    assert isinstance(rotations[0:2], RotationSet)
    assert_allclose(rotations.subset([0]).quaternions, [[1.0, 0.0, 0.0, 0.0]])
    assert_allclose(rotations.as_quaternion_set().quaternions, rotations.quaternions)


def test_rotation_set_from_rotations_round_trips() -> None:
    singles = [Rotation.from_euler(10.0, 20.0, 30.0), Rotation.from_euler(0.0, 90.0, 45.0)]
    batch = RotationSet.from_rotations(singles)
    assert_allclose(batch.as_matrices(), [rotation.as_matrix() for rotation in singles], atol=1e-15)


def test_rotation_set_from_no_rotations_is_refused_clearly() -> None:
    with pytest.raises(ValueError, match="at least one rotation"):
        RotationSet.from_rotations([])


def test_rodrigues_frank_form_keeps_a_half_turn_invertible() -> None:
    rotations = RotationSet.from_axes_angles([[0.0, 0.0, 1.0], [1.0, 1.0, 0.0]],
                                             [np.pi, np.pi / 3])
    frank = rotations.to_rodrigues(frank=True)
    assert frank.shape == (2, 4)
    assert_allclose(frank[0, :3], [0.0, 0.0, 1.0], atol=1e-15)
    assert np.isinf(frank[0, 3]) or frank[0, 3] > 1e15
    recovered = RotationSet.from_rodrigues(frank, frank=True)
    assert_allclose(recovered.as_matrices(), rotations.as_matrices(), atol=1e-12)
    assert rotations.to_rodrigues().shape == (2, 3)
