from __future__ import annotations

import math

import numpy as np
import pytest

from pytex import (
    FrameDomain,
    Handedness,
    MisorientationDistribution,
    OrientationSet,
    ReferenceFrame,
    Rotation,
    SymmetrySpec,
)


def _frames() -> tuple[ReferenceFrame, ReferenceFrame]:
    crystal = ReferenceFrame(
        name="crystal",
        domain=FrameDomain.CRYSTAL,
        axes=("a", "b", "c"),
        handedness=Handedness.RIGHT,
    )
    specimen = ReferenceFrame(
        name="specimen",
        domain=FrameDomain.SPECIMEN,
        axes=("x", "y", "z"),
        handedness=Handedness.RIGHT,
    )
    return crystal, specimen


def _cubic_symmetry(crystal: ReferenceFrame) -> SymmetrySpec:
    return SymmetrySpec.from_point_group("m-3m", reference_frame=crystal)


def test_random_baseline_matches_cubic_mackenzie_shape() -> None:
    crystal, _ = _frames()
    symmetry = _cubic_symmetry(crystal)
    mdf = MisorientationDistribution.random_baseline(symmetry, count=6000, seed=3)
    # The cubic disorientation is bounded by ~62.8 deg; the MacKenzie mean is
    # near 42-45 deg and the distribution peaks close to 45 deg.
    assert mdf.max_angle_deg <= 62.8 + 1e-6
    assert mdf.max_angle_deg > 55.0
    assert 38.0 < mdf.mean_angle_deg < 46.0
    density, edges = mdf.histogram(bins=20, angle_range=(0.0, 62.8))
    peak_center = 0.5 * (edges[int(np.argmax(density))] + edges[int(np.argmax(density)) + 1])
    assert 40.0 < peak_center < 50.0


def test_random_baseline_is_reproducible() -> None:
    crystal, _ = _frames()
    symmetry = _cubic_symmetry(crystal)
    first = MisorientationDistribution.random_baseline(symmetry, count=500, seed=7)
    second = MisorientationDistribution.random_baseline(symmetry, count=500, seed=7)
    np.testing.assert_allclose(first.angles_deg, second.angles_deg)


def test_uncorrelated_mdf_of_identical_orientations_is_zero() -> None:
    crystal, specimen = _frames()
    symmetry = _cubic_symmetry(crystal)
    orientations = OrientationSet.from_quaternions(
        np.tile(Rotation.identity().quaternion, (4, 1)),
        crystal_frame=crystal,
        specimen_frame=specimen,
        symmetry=symmetry,
    )
    mdf = MisorientationDistribution.from_orientations(orientations)
    assert mdf.count == 6  # C(4, 2) unique pairs
    assert mdf.max_angle_deg == pytest.approx(0.0, abs=1e-9)


def test_mdf_recovers_known_pair_misorientation() -> None:
    crystal, specimen = _frames()
    symmetry = _cubic_symmetry(crystal)
    tilt = Rotation.from_axis_angle(np.array([0.0, 0.0, 1.0]), math.radians(30.0))
    orientations = OrientationSet.from_quaternions(
        np.array([Rotation.identity().quaternion, tilt.quaternion]),
        crystal_frame=crystal,
        specimen_frame=specimen,
        symmetry=symmetry,
    )
    mdf = MisorientationDistribution.from_orientations(orientations)
    assert mdf.count == 1
    # 30 deg about <001> is already the disorientation for cubic symmetry.
    assert mdf.angles_deg[0] == pytest.approx(30.0, abs=1e-6)


def test_correlated_pairs_flag_and_selection() -> None:
    crystal, specimen = _frames()
    symmetry = _cubic_symmetry(crystal)
    angles = [0.0, 10.0, 25.0, 40.0]
    orientations = OrientationSet.from_quaternions(
        np.array(
            [
                Rotation.from_axis_angle(np.array([0.0, 0.0, 1.0]), math.radians(a)).quaternion
                for a in angles
            ]
        ),
        crystal_frame=crystal,
        specimen_frame=specimen,
        symmetry=symmetry,
    )
    pairs = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int64)
    mdf = MisorientationDistribution.from_orientations(orientations, pairs=pairs)
    assert mdf.correlated is True
    assert mdf.count == 3
    np.testing.assert_allclose(sorted(mdf.angles_deg), [10.0, 15.0, 15.0], atol=1e-6)


def _explicit_double_coset_angles_deg(relative: np.ndarray, operators: np.ndarray) -> np.ndarray:
    """Reference reduction written out term by term: min over S_a, S_b of angle(S_a M S_b)."""

    best = np.full(relative.shape[0], np.inf)
    for left in operators:
        for right in operators:
            traces = np.trace(left @ relative @ right, axis1=1, axis2=2)
            best = np.minimum(best, np.arccos(np.clip((traces - 1.0) * 0.5, -1.0, 1.0)))
    return np.degrees(best)


@pytest.mark.parametrize("point_group", ["m-3m", "6/mmm"])
def test_all_pairs_distribution_matches_explicit_reduction(point_group: str) -> None:
    crystal, specimen = _frames()
    symmetry = SymmetrySpec.from_point_group(point_group, reference_frame=crystal)
    rng = np.random.default_rng(11)
    quaternions = rng.normal(size=(40, 4))
    orientations = OrientationSet.from_quaternions(
        quaternions / np.linalg.norm(quaternions, axis=1, keepdims=True),
        crystal_frame=crystal,
        specimen_frame=specimen,
        symmetry=symmetry,
    )
    matrices = orientations.as_matrices()
    left, right = np.triu_indices(40, k=1)
    relative = np.einsum("sji,sjk->sik", matrices[left], matrices[right])
    expected = _explicit_double_coset_angles_deg(relative, np.asarray(symmetry.operators))
    mdf = MisorientationDistribution.from_orientations(orientations)
    np.testing.assert_allclose(mdf.angles_deg, expected, atol=1e-7)


def test_pair_blocks_do_not_change_the_distribution(monkeypatch: pytest.MonkeyPatch) -> None:
    import pytex.core.misorientation_distribution as module

    crystal, specimen = _frames()
    rng = np.random.default_rng(5)
    quaternions = rng.normal(size=(30, 4))
    orientations = OrientationSet.from_quaternions(
        quaternions / np.linalg.norm(quaternions, axis=1, keepdims=True),
        crystal_frame=crystal,
        specimen_frame=specimen,
        symmetry=_cubic_symmetry(crystal),
    )
    whole = MisorientationDistribution.from_orientations(orientations).angles_deg
    monkeypatch.setattr(module, "_PAIR_BLOCK_SIZE", 7)
    blocked = MisorientationDistribution.from_orientations(orientations).angles_deg
    # Block shape changes BLAS summation order, so agreement is to round-off.
    np.testing.assert_allclose(blocked, whole, rtol=0.0, atol=1e-12)


def test_all_pairs_distribution_memory_does_not_scale_with_group_order_squared() -> None:
    # 19,900 cubic pairs. Materializing the (pairs, 24, 24, 3, 3) symmetry-product
    # tensor, as the distribution once did, peaks at about 61.7 kB per pair
    # (1.2 GB here, about 31 GB at 1,000 orientations).
    import tracemalloc

    crystal, specimen = _frames()
    rng = np.random.default_rng(2)
    quaternions = rng.normal(size=(200, 4))
    orientations = OrientationSet.from_quaternions(
        quaternions / np.linalg.norm(quaternions, axis=1, keepdims=True),
        crystal_frame=crystal,
        specimen_frame=specimen,
        symmetry=_cubic_symmetry(crystal),
    )
    MisorientationDistribution.from_orientations(orientations)  # warm operator caches
    tracemalloc.start()
    try:
        mdf = MisorientationDistribution.from_orientations(orientations)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert mdf.count == 19_900
    assert peak / mdf.count < 2_000
