from __future__ import annotations

import math

import numpy as np
import pytest

from pytex import (
    CrystalMap,
    FrameDomain,
    Handedness,
    OrientationSet,
    ReferenceFrame,
    Rotation,
    SymmetrySpec,
)
from pytex.ebsd import (
    CSLType,
    brandon_tolerance_deg,
    classify_misorientations,
)


def _cubic_operators() -> np.ndarray:
    crystal = ReferenceFrame(
        name="crystal",
        domain=FrameDomain.CRYSTAL,
        axes=("a", "b", "c"),
        handedness=Handedness.RIGHT,
    )
    return SymmetrySpec.from_point_group("m-3m", reference_frame=crystal).operators


def test_brandon_tolerance_scales_inversely_with_sqrt_sigma() -> None:
    assert brandon_tolerance_deg(1) == pytest.approx(15.0)
    assert brandon_tolerance_deg(3) == pytest.approx(15.0 / math.sqrt(3))
    assert brandon_tolerance_deg(9) == pytest.approx(5.0)


def test_classify_ideal_csl_misorientations() -> None:
    operators = _cubic_operators()
    sigma3 = CSLType(3, 60.0, (1, 1, 1)).matrix()
    sigma5 = CSLType(5, 36.86, (1, 0, 0)).matrix()
    (match3,) = classify_misorientations(sigma3, operators=operators)
    (match5,) = classify_misorientations(sigma5, operators=operators)
    assert match3 is not None and match3.sigma == 3
    assert match3.deviation_deg == pytest.approx(0.0, abs=1e-6)
    assert match5 is not None and match5.sigma == 5


def test_classify_batch_preserves_per_row_assignment() -> None:
    # A batch (n > 1) exercises the vectorized reduction; each row must be
    # classified independently (regression against a batch-axis reshape bug).
    operators = _cubic_operators()
    batch = np.stack(
        [
            CSLType(3, 60.0, (1, 1, 1)).matrix(),
            CSLType(5, 36.86, (1, 0, 0)).matrix(),
            CSLType(9, 38.94, (1, 1, 0)).matrix(),
        ]
    )
    matches = classify_misorientations(batch, operators=operators)
    assert [m.sigma for m in matches if m is not None] == [3, 5, 9]
    assert all(m is not None and m.deviation_deg == pytest.approx(0.0, abs=1e-6) for m in matches)


def test_low_angle_boundary_is_unclassified_by_default() -> None:
    operators = _cubic_operators()
    low_angle = CSLType(1, 3.0, (1, 0, 0)).matrix()
    (match,) = classify_misorientations(low_angle, operators=operators)
    assert match is None
    # opting into Sigma1 assigns the low-angle boundary
    (match1,) = classify_misorientations(low_angle, operators=operators, include_sigma1=True)
    assert match1 is not None and match1.sigma == 1


def _sigma3_twin_map() -> CrystalMap:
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
    symmetry = SymmetrySpec.from_point_group("m-3m", reference_frame=crystal)
    axis = np.array([1.0, 1.0, 1.0])
    twin = Rotation.from_axis_angle(axis, math.radians(60.0))
    orientations = OrientationSet.from_quaternions(
        np.array([Rotation.identity().quaternion, twin.quaternion]),
        crystal_frame=crystal,
        specimen_frame=specimen,
        symmetry=symmetry,
    )
    return CrystalMap(
        coordinates=np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64),
        orientations=orientations,
        map_frame=specimen,
        grid_shape=(1, 2),
        step_sizes=(1.0, 1.0),
    )


def test_boundary_network_classifies_sigma3_twin() -> None:
    crystal_map = _sigma3_twin_map()
    segmentation = crystal_map.segment_grains(max_misorientation_deg=15.0, symmetry_aware=True)
    assert len(segmentation.grains) == 2
    network = segmentation.boundary_network()
    matches = network.classify_csl()
    assert len(matches) == network.count
    assert any(match is not None and match.sigma == 3 for match in matches)
    assert network.csl_fraction(3) == pytest.approx(1.0)
    assert len(network.select_csl(3)) == network.count


def test_twin_merge_unions_sigma3_related_grains() -> None:
    crystal_map = _sigma3_twin_map()
    segmentation = crystal_map.segment_grains(max_misorientation_deg=15.0, symmetry_aware=True)
    assert len(segmentation.grains) == 2
    merged = segmentation.boundary_network().twin_merge()
    # the two Sigma3-related grains collapse into a single parent grain
    assert len(merged.grains) == 1
    assert merged.grains[0].size == 2


def test_classify_csl_rejects_non_cubic_maps() -> None:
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
    symmetry = SymmetrySpec.from_point_group("6/mmm", reference_frame=crystal)
    tilted = Rotation.from_bunge_euler(30.0, 0.0, 0.0)
    orientations = OrientationSet.from_quaternions(
        np.array([Rotation.identity().quaternion, tilted.quaternion]),
        crystal_frame=crystal,
        specimen_frame=specimen,
        symmetry=symmetry,
    )
    crystal_map = CrystalMap(
        coordinates=np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64),
        orientations=orientations,
        map_frame=specimen,
        grid_shape=(1, 2),
        step_sizes=(1.0, 1.0),
    )
    segmentation = crystal_map.segment_grains(max_misorientation_deg=15.0, symmetry_aware=True)
    network = segmentation.boundary_network()
    with pytest.raises(ValueError, match="cubic"):
        network.classify_csl()


def test_csl_deviation_matches_explicit_reduction_near_sigma3() -> None:
    from pytex.core.orientation import matrices_to_quaternions
    from pytex.ebsd.csl import _reduced_deviation_deg

    operators = np.asarray(_cubic_operators())
    ideal = CSLType(3, 60.0, (1, 1, 1)).matrix()
    rng = np.random.default_rng(4)
    # Measured boundaries up to 4 degrees away from the ideal twin.
    tilt_angles = np.radians(rng.uniform(0.0, 4.0, 60))
    tilts = [
        Rotation.from_axis_angle(axis, angle).as_matrix()
        for axis, angle in zip(rng.normal(size=(60, 3)), tilt_angles, strict=True)
    ]
    measured = np.stack([tilt @ ideal for tilt in tilts])
    expected = np.full(len(measured), np.inf)
    for left in operators:
        for right in operators:
            traces = np.trace(left @ measured @ right @ ideal.T, axis1=1, axis2=2)
            expected = np.minimum(
                expected, np.degrees(np.arccos(np.clip((traces - 1.0) * 0.5, -1.0, 1.0)))
            )
    deviation = _reduced_deviation_deg(matrices_to_quaternions(measured), ideal, operators)
    np.testing.assert_allclose(deviation, expected, atol=1e-6)


def test_csl_classification_memory_does_not_scale_with_group_order_squared() -> None:
    # Each boundary once needed a (24, 24, 3, 3) product per CSL type: about
    # 61.7 kB per segment at peak, so 1.2 GB for these 20,000 segments.
    import tracemalloc

    operators = _cubic_operators()
    rng = np.random.default_rng(9)
    quaternions = rng.normal(size=(20_000, 4))
    quaternions /= np.linalg.norm(quaternions, axis=1, keepdims=True)
    from pytex.core.orientation import quaternions_to_matrices

    matrices = quaternions_to_matrices(quaternions)
    classify_misorientations(matrices[:1], operators=operators)  # warm operator caches
    tracemalloc.start()
    try:
        matches = classify_misorientations(matrices, operators=operators)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(matches) == 20_000
    assert peak / len(matches) < 16_000


@pytest.mark.parametrize("include_sigma1", [False, True])
def test_angle_prefilter_reproduces_the_unpruned_classification(include_sigma1: bool) -> None:
    """Skipping boundaries by disorientation angle must never change a match.

    Misorientations are drawn on shells around every catalogued ideal at
    deviations straddling its Brandon tolerance, plus random ones, and the
    classification is compared with the full group search applied to every
    boundary for every type.
    """

    from pytex.core.orientation import matrices_to_quaternions, quaternions_to_matrices
    from pytex.ebsd.csl import CUBIC_CSL_TYPES, _reduced_deviation_deg

    operators = _cubic_operators()
    rng = np.random.default_rng(11)
    batches = []
    for csl in CUBIC_CSL_TYPES:
        tolerance = brandon_tolerance_deg(csl.sigma)
        deviations = rng.uniform(0.2, 1.8, size=40) * tolerance
        axes = rng.normal(size=(40, 3))
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        perturb = [
            Rotation.from_axis_angle(axis, np.radians(angle)).as_matrix()
            for axis, angle in zip(axes, deviations, strict=True)
        ]
        side = rng.integers(0, operators.shape[0], size=(40, 2))
        batches.append(
            np.stack(
                [
                    operators[i] @ csl.matrix() @ p @ operators[j]
                    for p, (i, j) in zip(perturb, side, strict=True)
                ]
            )
        )
    random_q = rng.normal(size=(400, 4))
    random_q /= np.linalg.norm(random_q, axis=1, keepdims=True)
    batches.append(quaternions_to_matrices(random_q))
    matrices = np.concatenate(batches)

    matches = classify_misorientations(
        matrices, operators=operators, include_sigma1=include_sigma1
    )

    quaternions = matrices_to_quaternions(matrices)
    best = [(math.inf, None)] * matrices.shape[0]
    for csl in CUBIC_CSL_TYPES:
        if csl.sigma == 1 and not include_sigma1:
            continue
        tolerance = brandon_tolerance_deg(csl.sigma)
        deviation = _reduced_deviation_deg(quaternions, csl.matrix(), operators)
        for index, value in enumerate(deviation):
            current, current_csl = best[index]
            if value <= tolerance and (
                value < current
                or (value == current and current_csl is not None and csl.sigma < current_csl.sigma)
            ):
                best[index] = (float(value), csl)
    classified = sum(csl is not None for _, csl in best)
    assert classified > 300
    for match, (deviation, csl) in zip(matches, best, strict=True):
        if csl is None:
            assert match is None
        else:
            assert match is not None
            assert match.sigma == csl.sigma
            assert match.deviation_deg == pytest.approx(deviation, abs=1e-9)
