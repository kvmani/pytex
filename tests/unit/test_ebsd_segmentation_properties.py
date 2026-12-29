"""Laws of grain segmentation that hold for any crystal map (quality program Q2.6).

Grain segmentation joins neighbouring points whose disorientation is below a
threshold and takes the connected components. Whatever the map, therefore:

* the grains partition the map: every point is in exactly one grain;
* the partition depends only on disorientations and adjacency, so it is
  unchanged when any point is described by a symmetry-equivalent orientation,
  when every orientation is turned by one specimen rotation, and when the map
  is translated;
* raising the threshold can only merge grains: the partition at a lower
  threshold refines the one at a higher threshold; and
* with ``symmetry_aware=False`` the raw misorientation is never smaller than
  the disorientation, so ignoring symmetry can only split grains; and
* area is additive: the grains' areas sum to the map's, and a grain formed by
  merging has the summed area of the grains it absorbed.

Expected values are these set relations, never prior program output. The maps
are small random grids of a few seed orientations with scatter, so boundaries
of every kind (low angle, high angle, symmetry-related) appear.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pytex import (
    CrystalMap,
    FrameDomain,
    Handedness,
    Lattice,
    OrientationSet,
    Phase,
    ReferenceFrame,
    SymmetrySpec,
)
from pytex.core.quaternions import matrices_to_quaternions, quaternions_multiply
from tests.hypothesis_budget import examples

CRYSTAL = ReferenceFrame(
    name="crystal", domain=FrameDomain.CRYSTAL, axes=("a", "b", "c"), handedness=Handedness.RIGHT
)
SPECIMEN = ReferenceFrame(
    name="specimen",
    domain=FrameDomain.SPECIMEN,
    axes=("x", "y", "z"),
    handedness=Handedness.RIGHT,
)


def _phase(point_group: str) -> Phase:
    symmetry = SymmetrySpec.from_point_group(point_group, reference_frame=CRYSTAL)
    if point_group == "6/mmm":
        lattice = Lattice(3.23, 3.23, 5.15, 90.0, 90.0, 120.0, crystal_frame=CRYSTAL)
    else:
        lattice = Lattice(3.6, 3.6, 3.6, 90.0, 90.0, 90.0, crystal_frame=CRYSTAL)
    return Phase(name="demo", lattice=lattice, symmetry=symmetry, crystal_frame=CRYSTAL)


def _random_quaternions(rng: np.random.Generator, count: int) -> np.ndarray:
    q = rng.normal(size=(count, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _scatter(rng: np.random.Generator, count: int, spread_deg: float) -> np.ndarray:
    axes = rng.normal(size=(count, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    half = np.deg2rad(rng.uniform(0.0, spread_deg, size=count)) / 2.0
    return np.column_stack([np.cos(half), axes * np.sin(half)[:, None]])


def _map(
    quaternions: np.ndarray, rows: int, cols: int, phase: Phase, *, origin=(0.0, 0.0)
) -> CrystalMap:
    y, x = np.mgrid[0:rows, 0:cols]
    coordinates = np.column_stack([x.ravel(), y.ravel()]).astype(np.float64)
    coordinates = coordinates * 0.5 + np.asarray(origin)
    orientations = OrientationSet.from_quaternions(
        quaternions, crystal_frame=CRYSTAL, specimen_frame=SPECIMEN, phase=phase
    )
    return CrystalMap(
        coordinates=coordinates,
        orientations=orientations,
        map_frame=SPECIMEN,
        grid_shape=(rows, cols),
        step_sizes=(0.5, 0.5),
    )


def _scene(seed: int, point_group: str) -> tuple[np.ndarray, int, int, Phase]:
    rng = np.random.default_rng(seed)
    rows, cols = int(rng.integers(2, 7)), int(rng.integers(2, 7))
    count = rows * cols
    seeds = _random_quaternions(rng, int(rng.integers(1, 5)))
    # Most points near one of the seeds, so grains of several points form.
    choice = rng.integers(0, len(seeds), size=count)
    quaternions = quaternions_multiply(seeds[choice], _scatter(rng, count, 8.0))
    return quaternions, rows, cols, _phase(point_group)


def _partition(labels: np.ndarray) -> list[frozenset[int]]:
    groups: dict[int, set[int]] = {}
    for index, label in enumerate(np.asarray(labels).tolist()):
        groups.setdefault(int(label), set()).add(index)
    return sorted((frozenset(group) for group in groups.values()), key=min)


def _refines(fine: list[frozenset[int]], coarse: list[frozenset[int]]) -> bool:
    return all(any(group <= other for other in coarse) for group in fine)


_SEEDS = st.integers(min_value=0, max_value=2**32 - 1)
_GROUPS = st.sampled_from(["m-3m", "6/mmm", "-1"])
_THRESHOLDS = st.floats(min_value=1.0, max_value=20.0)


@settings(max_examples=examples(30), deadline=None)
@given(_SEEDS, _GROUPS, _THRESHOLDS)
def test_the_grains_partition_the_map(seed: int, point_group: str, threshold: float) -> None:
    quaternions, rows, cols, phase = _scene(seed, point_group)
    segmentation = _map(quaternions, rows, cols, phase).segment_grains(
        max_misorientation_deg=threshold
    )
    members = np.concatenate([grain.member_indices for grain in segmentation.grains])
    assert sorted(members.tolist()) == list(range(rows * cols))
    assert sum(grain.size for grain in segmentation.grains) == rows * cols
    for grain in segmentation.grains:
        assert set(np.unique(segmentation.labels[grain.member_indices]).tolist()) == {
            int(segmentation.labels[grain.member_indices[0]])
        }


@settings(max_examples=examples(30), deadline=None)
@given(_SEEDS, _GROUPS, _THRESHOLDS, _SEEDS)
def test_segmentation_ignores_the_equivalent_description_of_each_point(
    seed: int, point_group: str, threshold: float, relabel_seed: int
) -> None:
    quaternions, rows, cols, phase = _scene(seed, point_group)
    operators = np.asarray(phase.symmetry.operators)
    rng = np.random.default_rng(relabel_seed)
    picks = rng.integers(0, len(operators), size=len(quaternions))
    chosen = matrices_to_quaternions(operators[picks])
    # g -> g s for a crystal symmetry operation s: the same crystal orientation.
    relabelled = quaternions_multiply(quaternions, chosen)
    reference = _map(quaternions, rows, cols, phase).segment_grains(
        max_misorientation_deg=threshold
    )
    other = _map(relabelled, rows, cols, phase).segment_grains(max_misorientation_deg=threshold)
    assert _partition(other.labels) == _partition(reference.labels)


@settings(max_examples=examples(30), deadline=None)
@given(_SEEDS, _GROUPS, _THRESHOLDS, _SEEDS)
def test_segmentation_ignores_a_common_specimen_rotation_and_a_translation(
    seed: int, point_group: str, threshold: float, turn_seed: int
) -> None:
    quaternions, rows, cols, phase = _scene(seed, point_group)
    rng = np.random.default_rng(turn_seed)
    turn = _random_quaternions(rng, 1)
    turned = quaternions_multiply(np.broadcast_to(turn, quaternions.shape), quaternions)
    reference = _map(quaternions, rows, cols, phase).segment_grains(
        max_misorientation_deg=threshold
    )
    moved = _map(turned, rows, cols, phase, origin=(-3.25, 117.5)).segment_grains(
        max_misorientation_deg=threshold
    )
    assert _partition(moved.labels) == _partition(reference.labels)


@settings(max_examples=examples(30), deadline=None)
@given(_SEEDS, _GROUPS, _THRESHOLDS, _THRESHOLDS)
def test_a_higher_threshold_only_merges_grains(
    seed: int, point_group: str, first: float, second: float
) -> None:
    low, high = sorted((first, second))
    quaternions, rows, cols, phase = _scene(seed, point_group)
    crystal_map = _map(quaternions, rows, cols, phase)
    fine = _partition(crystal_map.segment_grains(max_misorientation_deg=low).labels)
    coarse = _partition(crystal_map.segment_grains(max_misorientation_deg=high).labels)
    assert _refines(fine, coarse)
    assert len(coarse) <= len(fine)


@settings(max_examples=examples(30), deadline=None)
@given(_SEEDS, st.sampled_from(["m-3m", "6/mmm"]), _THRESHOLDS)
def test_ignoring_symmetry_can_only_split_grains(
    seed: int, point_group: str, threshold: float
) -> None:
    quaternions, rows, cols, phase = _scene(seed, point_group)
    crystal_map = _map(quaternions, rows, cols, phase)
    aware = _partition(crystal_map.segment_grains(max_misorientation_deg=threshold).labels)
    raw = _partition(
        crystal_map.segment_grains(max_misorientation_deg=threshold, symmetry_aware=False).labels
    )
    assert _refines(raw, aware)


@settings(max_examples=examples(30), deadline=None)
@given(_SEEDS, _GROUPS, _THRESHOLDS, _THRESHOLDS)
def test_grain_areas_are_additive_over_merging(
    seed: int, point_group: str, first: float, second: float
) -> None:
    # Area is an extensive statistic: the grains' areas add up to the map's,
    # and when a higher threshold merges grains, the merged grain's area is the
    # sum of the areas of the grains it absorbed. The equivalent diameter is
    # the diameter of the circle of the same area.
    low, high = sorted((first, second))
    quaternions, rows, cols, phase = _scene(seed, point_group)
    crystal_map = _map(quaternions, rows, cols, phase)
    pixel_area = 0.5 * 0.5
    fine = crystal_map.segment_grains(max_misorientation_deg=low)
    coarse = crystal_map.segment_grains(max_misorientation_deg=high)
    fine_areas = fine.grain_areas()
    for segmentation in (fine, coarse):
        areas = segmentation.grain_areas()
        assert sum(areas.values()) == pytest.approx(rows * cols * pixel_area)
        assert sum(segmentation.grain_sizes().values()) == rows * cols
        diameters = segmentation.grain_equivalent_diameters()
        for grain_id, area in areas.items():
            assert np.pi * diameters[grain_id] ** 2 / 4.0 == pytest.approx(area)
    fine_label_area = {
        int(fine.labels[grain.member_indices[0]]): fine_areas[grain.grain_id]
        for grain in fine.grains
    }
    for grain in coarse.grains:
        absorbed = {int(label) for label in fine.labels[grain.member_indices]}
        assert coarse.grain_areas()[grain.grain_id] == pytest.approx(
            sum(fine_label_area[label] for label in absorbed)
        )
