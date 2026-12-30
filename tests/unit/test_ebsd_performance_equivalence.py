"""Fast EBSD kernels must reproduce the straightforward algorithms they replace.

Each test here pins an optimized code path to a plain reference written for
clarity, not speed, on randomized multiphase maps that exercise every
tie-break the public docstrings promise. A speed-up that changes an answer is
a regression, however much faster it is.
"""

from __future__ import annotations

import numpy as np
import pytest

from pytex import (
    CrystalMap,
    CrystalMapPhase,
    FrameDomain,
    Handedness,
    Lattice,
    OrientationSet,
    Phase,
    ReferenceFrame,
    SymmetrySpec,
)
from pytex.core.orientation import quaternions_multiply

_BOUNDARY_ANGLE_ROUNDOFF_DEG = 1e-10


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


def _phase(name: str, point_group: str) -> Phase:
    crystal, _ = _frames()
    symmetry = SymmetrySpec.from_point_group(point_group, reference_frame=crystal)
    gamma = 120.0 if point_group == "6/mmm" else 90.0
    lattice = Lattice(3.0, 3.0, 3.0, 90.0, 90.0, gamma, crystal_frame=crystal)
    return Phase(name=name, lattice=lattice, symmetry=symmetry, crystal_frame=crystal)


def _random_quaternions(rng: np.random.Generator, count: int) -> np.ndarray:
    values = rng.normal(size=(count, 4))
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def noisy_grain_map(
    seed: int, *, rows: int = 18, cols: int = 22, noise: float = 0.15, two_phase: bool = True
) -> CrystalMap:
    """A raster of Voronoi grains with scatter, noise points and two phases."""

    rng = np.random.default_rng(seed)
    crystal, specimen = _frames()
    count = rows * cols
    seeds = rng.uniform(0, [cols, rows], size=(max(3, count // 40), 2))
    yy, xx = np.mgrid[0:rows, 0:cols]
    coordinates = np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float64)
    owner = np.argmin(
        np.linalg.norm(coordinates[:, None, :] - seeds[None, :, :], axis=2), axis=1
    )
    grain_quaternions = _random_quaternions(rng, seeds.shape[0])
    scatter = np.column_stack(
        [np.ones(count), rng.normal(scale=np.radians(1.0), size=(count, 3))]
    )
    quaternions = quaternions_multiply(grain_quaternions[owner], scatter)
    noisy = rng.random(count) < noise
    quaternions[noisy] = _random_quaternions(rng, int(noisy.sum()))
    quaternions /= np.linalg.norm(quaternions, axis=1, keepdims=True)
    cubic = _phase("cubic", "m-3m")
    hexagonal = _phase("hexagonal", "6/mmm")
    if two_phase:
        phase_ids = np.where(owner % 3 == 0, 4, 2).astype(np.int64)
        phase_ids[rng.random(count) < 0.03] = 4
        entries = (
            CrystalMapPhase(phase_id=2, name="cubic", symmetry=cubic.symmetry, phase=cubic),
            CrystalMapPhase(
                phase_id=4, name="hexagonal", symmetry=hexagonal.symmetry, phase=hexagonal
            ),
        )
        orientations = OrientationSet.from_quaternions(
            quaternions, crystal_frame=crystal, specimen_frame=specimen
        )
        return CrystalMap(
            coordinates=coordinates,
            orientations=orientations,
            map_frame=specimen,
            phase_entries=entries,
            phase_ids=phase_ids,
            grid_shape=(rows, cols),
            step_sizes=(1.0, 1.0),
        )
    orientations = OrientationSet.from_quaternions(
        quaternions, crystal_frame=crystal, specimen_frame=specimen, symmetry=cubic.symmetry
    )
    return CrystalMap(
        coordinates=coordinates,
        orientations=orientations,
        map_frame=specimen,
        grid_shape=(rows, cols),
        step_sizes=(1.0, 1.0),
    )


def _reference_merge_labels(
    segmentation, *, min_size: int, until_stable: bool, max_iterations: int | None
) -> np.ndarray:
    """The documented merge rule, applied one merge at a time from scratch."""

    crystal_map = segmentation.crystal_map
    pairs = crystal_map.neighbor_pairs(connectivity=segmentation.connectivity)
    pairs = pairs[crystal_map._same_phase_pair_mask(pairs)]
    angles = np.rad2deg(
        crystal_map._pair_misorientation_rad(pairs, symmetry_aware=segmentation.symmetry_aware)
    )
    labels = np.unique(segmentation.labels, return_inverse=True)[1]
    merges = 0
    limit = max_iterations
    if not until_stable:
        limit = 1 if limit is None else min(1, limit)
    while limit is None or merges < limit:
        sizes = np.bincount(labels)
        pair_labels = labels[pairs]
        crossing = pair_labels[:, 0] != pair_labels[:, 1]
        adjacent = set(pair_labels[crossing].ravel().tolist())
        small = [
            label for label in range(sizes.size) if sizes[label] < min_size and label in adjacent
        ]
        if not small:
            break
        source = min(small, key=lambda label: (sizes[label], label))
        touching = crossing & np.any(pair_labels == source, axis=1)
        others = np.where(
            pair_labels[touching, 0] == source, pair_labels[touching, 1], pair_labels[touching, 0]
        )
        counts = np.bincount(others, minlength=sizes.size)
        best = counts.max()
        candidates = np.flatnonzero(counts == best)
        if candidates.size > 1:
            sums = np.bincount(others, weights=angles[touching], minlength=sizes.size)
            means = sums[candidates] / best
            means = np.where(np.isfinite(means), means, np.inf)
            candidates = candidates[means <= means.min() + _BOUNDARY_ANGLE_ROUNDOFF_DEG]
        labels = labels.copy()
        labels[labels == source] = candidates[0]
        labels = np.unique(labels, return_inverse=True)[1]
        merges += 1
    return labels


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize(
    ("min_size", "until_stable", "max_iterations"),
    [(4, True, None), (9, True, None), (6, False, None), (6, True, 3), (30, True, None)],
)
def test_merge_small_grains_matches_rebuild_every_merge_reference(
    seed: int, min_size: int, until_stable: bool, max_iterations: int | None
) -> None:
    crystal_map = noisy_grain_map(seed, two_phase=seed % 2 == 0)
    segmentation = crystal_map.segment_grains(
        max_misorientation_deg=5.0, symmetry_aware=seed % 3 != 2
    )
    expected = _reference_merge_labels(
        segmentation, min_size=min_size, until_stable=until_stable, max_iterations=max_iterations
    )
    merged = segmentation.merge_small_grains(
        min_size=min_size, until_stable=until_stable, max_iterations=max_iterations
    )
    np.testing.assert_array_equal(merged.labels, expected)
    assert [grain.size for grain in merged.grains] == np.bincount(expected).tolist()
    rebuilt = crystal_map._segmentation_from_labels(
        expected,
        max_misorientation_deg=segmentation.max_misorientation_deg,
        symmetry_aware=segmentation.symmetry_aware,
        connectivity=segmentation.connectivity,
    )
    assert [g.reference_orientation_index for g in merged.grains] == [
        g.reference_orientation_index for g in rebuilt.grains
    ]


def _reference_majority_labels(segmentation, *, iterations: int, min_neighbor_votes: int):
    """Point-by-point majority vote: most frequent neighbour label, lowest on ties."""

    crystal_map = segmentation.crystal_map
    pairs = crystal_map.neighbor_pairs(connectivity=segmentation.connectivity)
    pairs = pairs[crystal_map._same_phase_pair_mask(pairs)]
    neighbours: list[list[int]] = [[] for _ in range(segmentation.labels.size)]
    for left, right in pairs.tolist():
        neighbours[left].append(right)
        neighbours[right].append(left)
    labels = np.array(segmentation.labels, copy=True)
    for _ in range(iterations):
        updated = labels.copy()
        for index, around in enumerate(neighbours):
            if not around:
                continue
            values, counts = np.unique(labels[around], return_counts=True)
            best = int(np.argmax(counts))
            if counts[best] >= min_neighbor_votes and values[best] != labels[index]:
                updated[index] = values[best]
        labels = updated
    return labels


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize(("iterations", "votes", "connectivity"), [(1, 3, 4), (3, 2, 4), (2, 5, 8)])
def test_majority_smoothed_matches_point_by_point_vote(
    seed: int, iterations: int, votes: int, connectivity: int
) -> None:
    crystal_map = noisy_grain_map(seed + 20, noise=0.3, two_phase=seed % 2 == 1)
    segmentation = crystal_map.segment_grains(
        max_misorientation_deg=5.0, connectivity=connectivity
    )
    voted = _reference_majority_labels(
        segmentation, iterations=iterations, min_neighbor_votes=votes
    )
    smoothed = segmentation.majority_smoothed(iterations=iterations, min_neighbor_votes=votes)
    # The public result renumbers connected same-label regions; two points share
    # a grain exactly when the reference vote gave them one label and a path joins them.
    pairs = crystal_map.neighbor_pairs(connectivity=connectivity)
    pairs = pairs[crystal_map._same_phase_pair_mask(pairs)]
    from pytex.ebsd._map_helpers import _connected_grain_labels

    joined = pairs[voted[pairs[:, 0]] == voted[pairs[:, 1]]]
    expected = _connected_grain_labels(voted.size, joined, source_labels=voted)
    np.testing.assert_array_equal(
        smoothed.labels, np.unique(expected, return_inverse=True)[1]
    )


def _angle_between_deg(first, second) -> float:
    pair = OrientationSet.from_quaternions(
        np.stack([first.rotation.quaternion, second.rotation.quaternion]),
        crystal_frame=first.crystal_frame,
        specimen_frame=first.specimen_frame,
        symmetry=first.symmetry,
    )
    return float(pair.spread_angles_deg(reference=second)[0])


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("symmetry_aware", [True, False])
def test_batched_grain_means_and_gos_match_the_per_grain_methods(
    seed: int, symmetry_aware: bool
) -> None:
    crystal_map = noisy_grain_map(seed + 60, noise=0.1, two_phase=seed % 2 == 0)
    segmentation = crystal_map.segment_grains(
        max_misorientation_deg=5.0, symmetry_aware=symmetry_aware
    ).merge_small_grains(min_size=5)
    means = segmentation.grain_mean_orientations()
    spreads = segmentation.grain_orientation_spread_deg()
    for grain in segmentation.grains:
        expected = segmentation.grain_mean_orientation(grain)
        mean = means[grain.grain_id]
        assert mean.symmetry is expected.symmetry
        assert mean.phase is expected.phase
        assert _angle_between_deg(mean, expected) < 1e-7
        members = crystal_map._same_phase_members(
            grain.member_indices, symmetry_aware=symmetry_aware
        )
        scalar_gos = float(
            np.mean(members.spread_angles_deg(reference=expected, symmetry_aware=symmetry_aware))
        )
        assert spreads[grain.grain_id] == pytest.approx(scalar_gos, abs=1e-8)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("symmetry_aware", [True, False])
def test_batched_spike_replacement_matches_the_per_spike_mean(
    seed: int, symmetry_aware: bool
) -> None:
    crystal_map = noisy_grain_map(seed + 80, noise=0.08, two_phase=seed % 2 == 1)
    cleaned = crystal_map.remove_wild_spikes(threshold_deg=5.0, symmetry_aware=symmetry_aware)
    # Spike removal's natural neighbourhood on a square grid is 8-connected.
    pairs = crystal_map.neighbor_pairs(connectivity=8)
    pairs = pairs[crystal_map._same_phase_pair_mask(pairs)]
    neighbours: list[list[int]] = [[] for _ in range(len(crystal_map.orientations))]
    for left, right in pairs.tolist():
        neighbours[left].append(right)
        neighbours[right].append(left)
    # Rebuilding the map renormalizes every quaternion, so compare by angle,
    # not bit for bit; a replaced spike moved by more than the threshold.
    overlap = np.abs(
        np.sum(cleaned.orientations.quaternions * crystal_map.orientations.quaternions, axis=1)
    )
    changed = np.flatnonzero(overlap < 1.0 - 1e-9)
    assert changed.size > 0
    for index in changed.tolist():
        # Spike replacement starts the mean at the first neighbour, as it always
        # has; the public mean_orientation now picks an order-independent start.
        expected = crystal_map._same_phase_members(
            np.asarray(neighbours[index]), symmetry_aware=symmetry_aware
        )._mean_orientation_from(0)
        np.testing.assert_allclose(
            np.abs(cleaned.orientations.quaternions[index] @ expected.rotation.quaternion),
            1.0,
            atol=1e-12,
        )
