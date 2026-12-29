from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from pytex import CrystalMap, ProvenanceRecord, read_json_contract, write_json_contract
from pytex.adapters import read_ctf
from pytex.core import (
    FrameDomain,
    Handedness,
    Lattice,
    Orientation,
    OrientationRelationship,
    OrientationSet,
    Phase,
    ReferenceFrame,
    Rotation,
    SymmetrySpec,
)
from pytex.core._or_fitting import _symmetry_reduced_angle_between_deg
from pytex.experimental import reconstruct_parent_grains, reconstruct_parent_grains_from_graph


def _phases() -> tuple[Phase, Phase, ReferenceFrame]:
    parent_frame = ReferenceFrame(
        name="recon_parent",
        domain=FrameDomain.CRYSTAL,
        axes=("a", "b", "c"),
        handedness=Handedness.RIGHT,
    )
    child_frame = ReferenceFrame(
        name="recon_child",
        domain=FrameDomain.CRYSTAL,
        axes=("a", "b", "c"),
        handedness=Handedness.RIGHT,
    )
    specimen = ReferenceFrame(
        name="recon_specimen",
        domain=FrameDomain.SPECIMEN,
        axes=("x", "y", "z"),
        handedness=Handedness.RIGHT,
    )
    parent = Phase(
        "austenite",
        lattice=Lattice(3.6, 3.6, 3.6, 90.0, 90.0, 90.0, crystal_frame=parent_frame),
        symmetry=SymmetrySpec.from_point_group("m-3m", reference_frame=parent_frame),
        crystal_frame=parent_frame,
    )
    child = Phase(
        "ferrite",
        lattice=Lattice(2.87, 2.87, 2.87, 90.0, 90.0, 90.0, crystal_frame=child_frame),
        symmetry=SymmetrySpec.from_point_group("m-3m", reference_frame=child_frame),
        crystal_frame=child_frame,
    )
    return parent, child, specimen


def _planted_microstructure(
    *, noise_deg: float = 0.0, seed: int = 3
) -> tuple[OrientationSet, np.ndarray, np.ndarray, list[Orientation], OrientationRelationship]:
    """Three planted parents, five KS children each, chain adjacency plus cross edges."""

    parent_phase, child_phase, specimen = _phases()
    ks = OrientationRelationship.from_kurdjumov_sachs_correspondence(
        parent_phase=parent_phase, child_phase=child_phase
    )
    variants = ks.generate_variants()
    parent_orientations = [
        Orientation.from_euler(
            *euler, specimen_frame=specimen, symmetry=parent_phase.symmetry, phase=parent_phase
        )
        for euler in [(0.0, 0.0, 0.0), (10.0, 50.0, 20.0), (75.0, 33.0, 44.0)]
    ]
    rng = np.random.default_rng(seed)
    quaternions: list[np.ndarray] = []
    planted: list[int] = []
    for parent_index, parent_orientation in enumerate(parent_orientations):
        picks = rng.choice(len(variants), size=5, replace=False)
        for pick in picks:
            rotation = parent_orientation.rotation.compose(
                variants[int(pick)].parent_to_child_rotation.inverse()
            )
            if noise_deg > 0.0:
                axis = rng.normal(size=3)
                axis /= np.linalg.norm(axis)
                perturbation = Rotation.from_axis_angle(
                    axis, np.deg2rad(rng.normal(0.0, noise_deg))
                )
                rotation = perturbation.compose(rotation)
            quaternions.append(rotation.quaternion)
            planted.append(parent_index)
    children = OrientationSet(
        quaternions=np.stack(quaternions, axis=0),
        crystal_frame=child_phase.crystal_frame,
        specimen_frame=specimen,
        symmetry=child_phase.symmetry,
        phase=child_phase,
    )
    planted_labels = np.asarray(planted, dtype=np.int64)
    edges: list[tuple[int, int]] = []
    for parent_index in range(3):
        members = np.flatnonzero(planted_labels == parent_index)
        edges.extend(
            (int(a), int(b)) for a, b in pairwise(members)
        )
    # Two cross-parent edges that must be rejected by the fingerprint test.
    adjacency = np.asarray([*edges, (0, 5), (7, 12)], dtype=np.int64)
    return children, adjacency, planted_labels, parent_orientations, ks


def _partitions_equal(left: np.ndarray, right: np.ndarray) -> bool:
    count = left.size
    return all(
        (left[i] == left[j]) == (right[i] == right[j])
        for i in range(count)
        for j in range(count)
    )


def test_reconstruction_recovers_planted_partition_and_parents_exactly() -> None:
    children, adjacency, planted, parents, ks = _planted_microstructure()
    result = reconstruct_parent_grains(children, adjacency, ks, tolerance_deg=2.0)
    assert result.parent_count == 3
    assert _partitions_equal(result.parent_labels, planted)
    # The two cross-parent edges must have been rejected.
    assert result.edges_tested == adjacency.shape[0]
    assert result.edges_linked == adjacency.shape[0] - 2
    assert result.max_deviation_deg == pytest.approx(0.0, abs=1e-8)
    parent_symmetry = ks.parent_phase.symmetry
    for parent_index, parent_orientation in enumerate(parents):
        cluster = int(result.parent_labels[np.flatnonzero(planted == parent_index)[0]])
        # Canonical crystal->specimen parents are equivalent up to RIGHT
        # multiplication by parent crystal operators: P' = P S_p.
        distance = _symmetry_reduced_angle_between_deg(
            result.parent_orientations.as_matrices()[cluster],
            parent_orientation.rotation.as_matrix(),
            child_operators=np.eye(3, dtype=np.float64)[None, :, :],
            parent_operators=parent_symmetry.operators,
        )
        assert distance == pytest.approx(0.0, abs=1e-6)


def test_reconstruction_tolerates_orientation_noise() -> None:
    children, adjacency, planted, parents, ks = _planted_microstructure(noise_deg=0.3)
    result = reconstruct_parent_grains(children, adjacency, ks, tolerance_deg=3.0)
    assert result.parent_count == 3
    assert _partitions_equal(result.parent_labels, planted)
    # Residuals sit at the noise level, and the quaternion-averaged parent
    # estimate must beat any single member's noise (sigma/sqrt(n) behavior).
    assert result.mean_deviation_deg < 1.0
    parent_symmetry = ks.parent_phase.symmetry
    for parent_index, parent_orientation in enumerate(parents):
        cluster = int(result.parent_labels[np.flatnonzero(planted == parent_index)[0]])
        # Canonical crystal->specimen parents are equivalent up to RIGHT
        # multiplication by parent crystal operators: P' = P S_p.
        distance = _symmetry_reduced_angle_between_deg(
            result.parent_orientations.as_matrices()[cluster],
            parent_orientation.rotation.as_matrix(),
            child_operators=np.eye(3, dtype=np.float64)[None, :, :],
            parent_operators=parent_symmetry.operators,
        )
        assert distance < 0.5


def test_singleton_grains_are_reported_as_ambiguous() -> None:
    children, adjacency, _planted, _, ks = _planted_microstructure()
    # Drop every edge touching grain 0 so it becomes a singleton cluster.
    kept = adjacency[(adjacency[:, 0] != 0) & (adjacency[:, 1] != 0)]
    result = reconstruct_parent_grains(children, kept, ks, tolerance_deg=2.0)
    assert result.singleton_count >= 1
    text = result.describe()
    assert "singleton" in text
    assert "kurdjumov_sachs" in text


def test_reconstruction_validates_inputs() -> None:
    children, adjacency, _, _, ks = _planted_microstructure()
    with pytest.raises(ValueError, match="child phase"):
        parent_phase, _, specimen = _phases()
        wrong = OrientationSet(
            quaternions=children.quaternions,
            crystal_frame=parent_phase.crystal_frame,
            specimen_frame=specimen,
            symmetry=parent_phase.symmetry,
            phase=parent_phase,
        )
        reconstruct_parent_grains(wrong, adjacency, ks)
    with pytest.raises(ValueError, match="self-edges"):
        reconstruct_parent_grains(children, np.array([[1, 1]]), ks)
    with pytest.raises(ValueError, match="reference child_orientations"):
        reconstruct_parent_grains(children, np.array([[0, 99]]), ks)
    with pytest.raises(ValueError, match="tolerance_deg"):
        reconstruct_parent_grains(children, adjacency, ks, tolerance_deg=0.0)


def test_reconstruction_from_ebsd_grain_graph() -> None:
    parent_phase, child_phase, specimen = _phases()
    ks = OrientationRelationship.from_kurdjumov_sachs_correspondence(
        parent_phase=parent_phase, child_phase=child_phase
    )
    variants = ks.generate_variants()
    parent_orientations = [
        Orientation.from_euler(
            *euler, specimen_frame=specimen, symmetry=parent_phase.symmetry, phase=parent_phase
        )
        # General orientations: a cube-oriented parent makes some variant
        # pairs symmetry-degenerate as child orientations, and the second
        # parent is chosen so the cross-parent boundary disorientation sits
        # ~5 deg from every intervariant fingerprint angle.
        for euler in [(20.0, 30.0, 40.0), (65.0, 20.0, 50.0)]
    ]
    # 2x4 pixel map: columns 0-1 are two variants of parent 0, columns 2-3 two
    # variants of parent 1; each column is one grain (two identical pixels).
    column_rotations = [
        parent_orientations[0].rotation.compose(variants[0].parent_to_child_rotation.inverse()),
        parent_orientations[0].rotation.compose(variants[7].parent_to_child_rotation.inverse()),
        parent_orientations[1].rotation.compose(variants[2].parent_to_child_rotation.inverse()),
        parent_orientations[1].rotation.compose(variants[11].parent_to_child_rotation.inverse()),
    ]
    pixel_orientations = [
        Orientation(
            rotation=column_rotations[x],
            crystal_frame=child_phase.crystal_frame,
            specimen_frame=specimen,
            symmetry=child_phase.symmetry,
            phase=child_phase,
        )
        for _y in range(2)
        for x in range(4)
    ]
    coordinates = np.array(
        [[float(x), float(y)] for y in range(2) for x in range(4)], dtype=np.float64
    )
    crystal_map = CrystalMap(
        coordinates=coordinates,
        orientations=OrientationSet.from_orientations(pixel_orientations),
        map_frame=specimen,
        grid_shape=(2, 4),
        step_sizes=(1.0, 1.0),
    )
    segmentation = crystal_map.segment_grains(
        max_misorientation_deg=2.0, symmetry_aware=True, connectivity=4
    )
    graph = segmentation.grain_graph()
    assert len(graph.node_grain_ids) == 4
    result = reconstruct_parent_grains_from_graph(graph, ks, tolerance_deg=2.0)
    assert result.grain_ids is not None
    assert result.grain_ids.shape == result.parent_labels.shape
    assert result.parent_count == 2
    assert result.cluster_sizes.tolist() == [2, 2]
    assert result.max_deviation_deg == pytest.approx(0.0, abs=1e-6)


def _read_analytic_parent_ctf(
    tmp_path: Path,
    child_grid: np.ndarray,
    steps: tuple[float, float],
    scatter_deg: float = 0.0,
) -> tuple[CrystalMap, OrientationRelationship, Path]:
    parent_base, child_base, specimen = _phases()
    parent_frame, child_frame = parent_base.crystal_frame, child_base.crystal_frame
    parent = Phase(
        "orthorhombic_parent",
        lattice=Lattice(3, 4, 5, 90, 90, 90, crystal_frame=parent_frame),
        symmetry=SymmetrySpec.from_point_group("222", reference_frame=parent_frame),
        crystal_frame=parent_frame,
    )
    child = Phase(
        "triclinic_product",
        lattice=Lattice(3, 4, 5, 82, 87, 93, crystal_frame=child_frame),
        symmetry=SymmetrySpec.from_point_group("-1", reference_frame=child_frame),
        crystal_frame=child_frame,
    )
    relationship_provenance = ProvenanceRecord.minimal("analytic OR")
    relationship = OrientationRelationship(
        name="analytic 30 degree OR",
        parent_phase=parent,
        child_phase=child,
        parent_to_child_rotation=Rotation.from_axis_angle([0, 0, 1], np.pi / 6),
        provenance=relationship_provenance,
    )
    # For P = Rz(p) and R = Rz(30°), the identity and Rx(180°) parent
    # operators give C = Rz(p-30°) and C = Rz(p+30°) Rx(180°), respectively.
    # The scan uses two variants of each of the parents at p=20° and p=55°.
    # The final row supplies placeholder angles for the unindexed cells (-1).
    variant_angles = np.array([[350., 0.], [50., 180.], [25., 0.], [85., 180.], [0., 0.]])
    angles = variant_angles[child_grid]
    grain_biases = scatter_deg * np.array([1., -1., 1., -1.])
    for child_id, bias in enumerate(grain_biases):
        mask = child_grid == child_id
        # Specimen Z offsets add to phi1. The symmetric, zero-mean pixel
        # ramp keeps the grain mean at its planted bias for every grain size.
        pixel_offsets = np.linspace(-scatter_deg / 4, scatter_deg / 4, np.count_nonzero(mask))
        angles[mask, 0] += bias + pixel_offsets
    dx, dy = steps
    rows = [
        f"{int(child_grid[y, x] >= 0)}\t{x * dx}\t{y * dy}\t{phi1:.9f}\t{phi:.1f}\t0"
        for y, row in enumerate(angles)
        for x, (phi1, phi) in enumerate(row)
    ]
    source = tmp_path / "synthetic_parents.ctf"
    source.write_text(
        "Channel Text File\n"
        f"XCells\t{child_grid.shape[1]}\nYCells\t{child_grid.shape[0]}\nXStep\t{dx}\nYStep\t{dy}\n"
        "Phases\t1\n3;4;5\t82;87;93\ttriclinic_product\t1\n"
        "Phase\tX\tY\tEuler1\tEuler2\tEuler3\n"
        + "\n".join(rows) + "\n",
        encoding="utf-8",
    )
    scan = read_ctf(
        source, crystal_frame=child_frame, specimen_frame=specimen,
        map_frame=specimen, phase=child,
    )
    restored = read_json_contract(write_json_contract(scan.crystal_map, tmp_path / "scan.json"))
    assert isinstance(restored, CrystalMap)
    return restored, relationship, source


def _assert_orthorhombic_parent_matrix(actual: np.ndarray, degrees: float) -> None:
    # The four proper orthorhombic sign patterns are known independently.
    equivalent_signs = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    angle = np.deg2rad(degrees)
    cosine, sine = np.cos(angle), np.sin(angle)
    expected = np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])
    assert min(np.linalg.norm(actual - expected * signs) for signs in equivalent_signs) < 1e-8


@pytest.mark.parametrize(
    ("scatter_deg", "join_siblings"),
    [(0.0, True), (0.25, True), (0.45, True), (0.60, False)],
    ids=["exact", "half-degree-edge", "near-limit-edge", "above-limit-edge"],
)
@pytest.mark.parametrize(
    ("child_pixels", "steps", "boundary_lengths"),
    [
        ([[0, 1, 2, 3], [0, 1, 2, 3]], (1.0, 1.0), {(0, 1): 2, (1, 2): 2, (2, 3): 2}),
        (
            [[0, 0, 1, 2, 2], [0, 1, 1, 2, 3], [0, 0, 1, 3, 3]],
            (0.5, 2.0),
            {(0, 1): 7, (1, 2): 4, (1, 3): 2, (2, 3): 3},
        ),
        (
            [
                [0, 0, 0, 0, 2, 2, 2],
                [0, 0, 0, 0, 2, 2, 2],
                [0, 0, 0, 1, 2, 2, 3],
                [0, 0, 0, 1, 2, 3, 3],
                [0, 0, 0, 0, 2, 3, 3],
            ],
            (0.5, 2.0),
            {(0, 1): 5, (0, 2): 6, (1, 2): 4, (2, 3): 7},
        ),
    ],
    ids=["equal-width-strips", "irregular-grains", "two-pixel-sliver"],
)
def test_reconstruction_from_serialized_ctf_recovers_analytic_parents(
    tmp_path: Path,
    child_pixels: list[list[int]],
    steps: tuple[float, float],
    boundary_lengths: dict[tuple[int, int], float],
    scatter_deg: float,
    join_siblings: bool,
) -> None:
    child_grid = np.asarray(child_pixels)
    restored, relationship, source = _read_analytic_parent_ctf(
        tmp_path, child_grid, steps, scatter_deg,
    )
    segmentation = restored.segment_grains(max_misorientation_deg=2.0, connectivity=4)
    graph = segmentation.grain_graph()
    planted_children = child_grid.ravel()
    assert _partitions_equal(segmentation.labels.ravel(), planted_children)
    grain_to_child = dict(zip(segmentation.labels.ravel(), planted_children, strict=True))
    # Count shared faces independently of PyTex. The irregular interface
    # between grains 0 and 1 has three vertical and two horizontal faces, so its
    # length is 3 * 2 + 2 * 0.5 = 7, measured along the interfaces.
    actual_lengths = {
        tuple(sorted((grain_to_child[edge.left_grain_id], grain_to_child[edge.right_grain_id]))): (
            edge.total_length
        )
        for edge in graph.edges
    }
    assert actual_lengths == boundary_lengths
    result = reconstruct_parent_grains_from_graph(graph, relationship, tolerance_deg=1.0)

    assert result.grain_ids is not None
    assert result.edges_tested == len(boundary_lengths)
    # Each sibling edge has a 2*scatter_deg mismatch. The 1 degree limit
    # accepts 0.9 degrees but rejects 1.2 degrees, splitting both parents.
    assert result.edges_linked == (2 if join_siblings else 0)
    assert sorted(result.cluster_sizes.tolist()) == ([2, 2] if join_siblings else [1] * 4)
    grain_to_parent = dict(zip(result.grain_ids, result.parent_labels, strict=True))
    pixel_labels = np.array([grain_to_parent[label] for label in segmentation.labels.ravel()])
    expected_groups = planted_children // 2 if join_siblings else planted_children
    assert _partitions_equal(pixel_labels, expected_groups)
    max_residual = scatter_deg if join_siblings else 0.0
    assert result.max_deviation_deg == pytest.approx(max_residual, abs=1e-6)

    matrices = result.parent_orientations.as_matrices()
    grain_biases = scatter_deg * np.array([1., -1., 1., -1.])
    expected_angles = (
        [20.0, 55.0] if join_siblings else np.repeat([20., 55.], 2) + grain_biases
    )
    for index, degrees in enumerate(expected_angles):
        actual = matrices[pixel_labels[expected_groups == index][0]]
        _assert_orthorhombic_parent_matrix(actual, degrees)

    assert restored.provenance is not None
    assert restored.provenance.source_path == str(source)
    assert result.provenance == restored.provenance
    assert result.parent_orientations.provenance == restored.provenance
    override = ProvenanceRecord.minimal("explicit reconstruction source")
    result_with_override = reconstruct_parent_grains_from_graph(
        graph, relationship, tolerance_deg=1.0, provenance=override,
    )
    assert result_with_override.provenance == override


@pytest.mark.parametrize("severed", [False, True], ids=["one-hole", "severed"])
def test_reconstruction_from_masked_ctf_respects_observed_contacts(
    tmp_path: Path, severed: bool
) -> None:
    # Row-major cell IDs stay fixed across both masks. The sibling contacts
    # run vertically, along the 2 µm step, and the parent boundary runs
    # horizontally across the 0.5 µm step.
    child_grid = np.array([[0, 0, 0, 2, 2, 2], [0, 0, 0, 2, 2, 2], [1, 1, 1, 3, 3, 3]])
    expected_children = child_grid.ravel().copy()
    bottom_pairs = {(12, 13), (13, 14), (14, 15), (15, 16), (16, 17)}
    right_top_pairs = {(2, 3), (3, 4), (4, 5)}
    if severed:
        child_grid[0, 1] = -1
        child_grid[1, :] = -1
        expected_children[0] = 4  # Same orientation as cell 2, but isolated.
        expected_pairs = right_top_pairs | bottom_pairs
    else:
        child_grid[1, 1] = -1
        expected_pairs = right_top_pairs | bottom_pairs | {
            (0, 1), (1, 2), (8, 9), (9, 10), (10, 11),
            (0, 6), (2, 8), (3, 9), (4, 10), (5, 11),
            (6, 12), (8, 14), (9, 15), (10, 16), (11, 17),
        }
    restored, relationship, source = _read_analytic_parent_ctf(tmp_path, child_grid, (0.5, 2.0))
    observed = np.flatnonzero(child_grid.ravel() >= 0)
    assert restored.grid_shape is None
    assert restored.step_sizes == (0.5, 2.0)
    assert restored.provenance is not None
    assert restored.provenance.source_path == str(source)
    assert restored.provenance.metadata["dropped_unindexed_points"] == str(18 - observed.size)
    np.testing.assert_array_equal(
        restored.coordinates, np.column_stack([observed % 6 * 0.5, observed // 6 * 2.0])
    )
    adjacency = restored.neighbor_graph()
    observed_pairs = observed[adjacency.pairs]
    assert {tuple(pair) for pair in observed_pairs} == expected_pairs
    expected_distances = [0.5 if left // 6 == right // 6 else 2.0 for left, right in observed_pairs]
    np.testing.assert_array_equal(adjacency.distances, expected_distances)
    assert adjacency.mode == "coordinate_lattice"
    assert adjacency.max_distance is None
    eight_pairs = {tuple(pair) for pair in observed[restored.neighbor_pairs(connectivity=8)]}
    second_shell = {tuple(pair) for pair in observed[restored.neighbor_graph(order=2).pairs]}
    if severed:
        assert eight_pairs == expected_pairs
        assert all(left // 6 == right // 6 for left, right in second_shell)
        assert all(0 not in pair for pair in second_shell)
    else:
        assert (6, 13) in eight_pairs - expected_pairs
        assert (6, 8) not in eight_pairs
        assert (0, 12) in second_shell
    radius_graph = restored.neighbor_graph(max_distance=0.6)
    assert radius_graph.mode == "coordinate_radius"
    assert {tuple(pair) for pair in observed[radius_graph.pairs]} == {
        (left, right) for left, right in expected_pairs if left // 6 == right // 6
    }

    segmentation = restored.segment_grains(max_misorientation_deg=2.0, connectivity=4)
    expected_children = expected_children[observed]
    assert _partitions_equal(segmentation.labels, expected_children)
    graph = segmentation.grain_graph()
    grain_to_child = dict(zip(segmentation.labels, expected_children, strict=True))
    lengths = {
        tuple(sorted((grain_to_child[edge.left_grain_id], grain_to_child[edge.right_grain_id]))):
        edge.total_length
        for edge in graph.edges
    }
    if severed:
        assert lengths == {(0, 2): 2.0, (1, 3): 2.0}
    else:
        assert lengths == {(0, 2): 4.0, (1, 3): 2.0, (0, 1): 1.0, (2, 3): 1.5}
    result = reconstruct_parent_grains_from_graph(graph, relationship, tolerance_deg=1.0)
    assert result.grain_ids is not None
    assert result.edges_tested == (2 if severed else 4)
    assert result.edges_linked == (0 if severed else 2)
    assert sorted(result.cluster_sizes.tolist()) == ([1] * 5 if severed else [2, 2])
    grain_to_parent = dict(zip(result.grain_ids, result.parent_labels, strict=True))
    pixel_labels = np.array([grain_to_parent[label] for label in segmentation.labels])
    expected_parents = expected_children if severed else expected_children // 2
    assert _partitions_equal(pixel_labels, expected_parents)
    assert result.provenance == restored.provenance
    if not severed:
        matrices = result.parent_orientations.as_matrices()
        for parent_id, angle in enumerate((20.0, 55.0)):
            label = pixel_labels[expected_parents == parent_id][0]
            _assert_orthorhombic_parent_matrix(matrices[label], angle)


def test_lath_martensite_structure_full_24_variant_parent() -> None:
    """Literature-structure fixture: one austenite grain, all 24 KS variants.

    Reproduces the lath-martensite hierarchy of Morito et al.: 24 variants
    from one parent form four close-packed packets of six variants; the
    reconstruction must gather all 24 children into one parent, recover the
    parent orientation exactly, and variant selection must recover every
    planted index.
    """

    from pytex.core import (
        CrystalPlane,
        MillerIndex,
        PhaseTransformationRecord,
        select_variants,
        variant_close_packed_groups,
    )

    parent_phase, child_phase, specimen = _phases()
    ks = OrientationRelationship.from_kurdjumov_sachs_correspondence(
        parent_phase=parent_phase, child_phase=child_phase
    )
    variants = ks.generate_variants()
    assert len(variants) == 24
    parent_orientation = Orientation.from_euler(
        20.0, 30.0, 40.0, specimen_frame=specimen, symmetry=parent_phase.symmetry,
        phase=parent_phase,
    )
    quaternions = np.stack(
        [
            parent_orientation.rotation.compose(
                variant.parent_to_child_rotation.inverse()
            ).quaternion
            for variant in variants
        ],
        axis=0,
    )
    children = OrientationSet(
        quaternions=quaternions,
        crystal_frame=child_phase.crystal_frame,
        specimen_frame=specimen,
        symmetry=child_phase.symmetry,
        phase=child_phase,
    )
    # Packet structure: four close-packed packets of six variants each.
    packets = variant_close_packed_groups(
        ks,
        CrystalPlane(MillerIndex(np.array([1, 1, 1]), phase=parent_phase), phase=parent_phase),
    )
    assert packets.shape == (24,)
    assert np.bincount(packets).tolist() == [6, 6, 6, 6]
    # Reconstruction: chain adjacency over all 24 children -> one parent.
    adjacency = np.asarray(list(pairwise(range(24))), dtype=np.int64)
    result = reconstruct_parent_grains(children, adjacency, ks, tolerance_deg=2.0)
    assert result.parent_count == 1
    assert result.cluster_sizes.tolist() == [24]
    assert result.edges_linked == adjacency.shape[0]
    assert result.max_deviation_deg == pytest.approx(0.0, abs=1e-8)
    distance = _symmetry_reduced_angle_between_deg(
        result.parent_orientations.as_matrices()[0],
        parent_orientation.rotation.as_matrix(),
        child_operators=np.eye(3, dtype=np.float64)[None, :, :],
        parent_operators=parent_phase.symmetry.operators,
    )
    assert distance == pytest.approx(0.0, abs=1e-6)
    # Variant selection recovers every planted variant index.
    record = PhaseTransformationRecord(
        name="lath_block",
        orientation_relationship=ks,
        parent_orientation=parent_orientation,
        child_orientations=children,
    )
    report = select_variants(record)
    assert report.variant_indices.tolist() == [variant.variant_index for variant in variants]
    assert report.scores_deg.max() == pytest.approx(0.0, abs=1e-8)


def test_burgers_variant_groups_form_six_pairs() -> None:
    from pytex.core import CrystalPlane, MillerIndex, variant_close_packed_groups

    parent_phase, _, _ = _phases()
    hex_frame = ReferenceFrame(
        name="recon_hex_child",
        domain=FrameDomain.CRYSTAL,
        axes=("a", "b", "c"),
        handedness=Handedness.RIGHT,
    )
    alpha = Phase(
        "alpha_ti",
        lattice=Lattice(2.95, 2.95, 4.68, 90.0, 90.0, 120.0, crystal_frame=hex_frame),
        symmetry=SymmetrySpec.from_point_group("6/mmm", reference_frame=hex_frame),
        crystal_frame=hex_frame,
    )
    burgers = OrientationRelationship.from_burgers_correspondence(
        parent_phase=parent_phase, child_phase=alpha
    )
    groups = variant_close_packed_groups(
        burgers,
        CrystalPlane(MillerIndex(np.array([1, 1, 0]), phase=parent_phase), phase=parent_phase),
    )
    # Twelve Burgers variants inherit their basal plane from the six {110}
    # parent planes: six groups of two.
    assert groups.shape == (12,)
    assert np.bincount(groups).tolist() == [2, 2, 2, 2, 2, 2]


def test_variant_pole_figure_predicts_packet_plane_coincidence() -> None:
    """Each variant's child {011} pole set contains its packet's parent {111} pole.

    The defining KS parallelism ties every variant's (011) child plane to its
    close-packed parent {111} member, so the predicted specimen-frame poles
    must coincide — the textbook signature read off variant pole figures.
    """

    from pytex.core import CrystalPlane, MillerIndex, variant_pole_figure
    from pytex.core._or_characterization import _integer_index_orbit

    parent_phase, child_phase, specimen = _phases()
    ks = OrientationRelationship.from_kurdjumov_sachs_correspondence(
        parent_phase=parent_phase, child_phase=child_phase
    )
    parent_orientation = Orientation.from_euler(
        20.0, 30.0, 40.0, specimen_frame=specimen, symmetry=parent_phase.symmetry,
        phase=parent_phase,
    )
    child_plane = CrystalPlane(
        MillerIndex(np.array([0, 1, 1]), phase=child_phase), phase=child_phase
    )
    prediction = variant_pole_figure(parent_orientation, ks, child_plane)
    assert prediction.poles.values.shape == (24 * 6, 3)
    assert np.allclose(np.linalg.norm(prediction.poles.values, axis=1), 1.0)
    assert prediction.poles.reference_frame == specimen
    assert prediction.variant_count == 24
    members = _integer_index_orbit(
        np.array([1, 1, 1]), phase=parent_phase, reciprocal=True
    )
    reciprocal = parent_phase.lattice.reciprocal_basis().matrix
    parent_normals = members.astype(np.float64) @ reciprocal.T
    parent_normals /= np.linalg.norm(parent_normals, axis=1)[:, None]
    specimen_normals = parent_normals @ parent_orientation.rotation.as_matrix().T
    for variant in ks.generate_variants():
        rows = prediction.poles.values[
            np.flatnonzero(prediction.variant_indices == variant.variant_index)
        ]
        residuals = [
            ks.map_plane_to_child(
                CrystalPlane(MillerIndex(member, phase=parent_phase), phase=parent_phase),
                variant=variant,
            ).angular_residual_deg
            for member in members
        ]
        target = specimen_normals[int(np.argmin(residuals))]
        assert float(np.max(np.abs(rows @ target))) == pytest.approx(1.0, abs=1e-9)
    text = prediction.describe()
    assert "24 variant(s)" in text
    # A pole figure plots the whole symmetry orbit, so the family brackets
    # {hkl} are the correct notation for the quantity, not (hkl).
    assert "{011}" in text


def test_variant_pole_figure_validates_phases_and_plots() -> None:
    from pytex.core import CrystalPlane, MillerIndex, variant_pole_figure
    from pytex.plotting import plot_variant_pole_figure

    parent_phase, child_phase, specimen = _phases()
    ks = OrientationRelationship.from_kurdjumov_sachs_correspondence(
        parent_phase=parent_phase, child_phase=child_phase
    )
    parent_orientation = Orientation.from_euler(
        10.0, 20.0, 30.0, specimen_frame=specimen, symmetry=parent_phase.symmetry,
        phase=parent_phase,
    )
    with pytest.raises(ValueError, match="child phase"):
        variant_pole_figure(
            parent_orientation,
            ks,
            CrystalPlane(MillerIndex(np.array([0, 1, 1]), phase=parent_phase),
                         phase=parent_phase),
        )
    prediction = variant_pole_figure(
        parent_orientation,
        ks,
        CrystalPlane(MillerIndex(np.array([0, 1, 1]), phase=child_phase), phase=child_phase),
    )
    axes = plot_variant_pole_figure(prediction)
    assert axes is not None


def _many_parent_microstructure(
    *, seed: int = 187, parent_count: int = 6, per_parent: int = 5
) -> tuple[OrientationSet, np.ndarray, np.ndarray, OrientationRelationship]:
    """Randomly oriented parents, each transformed through distinct KS variants.

    Adjacency chains the children of each parent and adds one contact edge
    between consecutive parents, so the fixture contains genuine cross-parent
    boundaries of exactly the kind the edge test must reject. Seed 187 is
    pinned because its cross-parent boundaries are all far from the same-parent
    fingerprint, which the test asserts rather than assumes.
    """

    parent_phase, child_phase, specimen = _phases()
    ks = OrientationRelationship.from_kurdjumov_sachs_correspondence(
        parent_phase=parent_phase, child_phase=child_phase
    )
    variants = ks.generate_variants()
    rng = np.random.default_rng(seed)
    quaternions: list[np.ndarray] = []
    planted: list[int] = []
    for parent_index in range(parent_count):
        quaternion = rng.normal(size=4)
        quaternion /= np.linalg.norm(quaternion)
        parent_rotation = Rotation(quaternion=quaternion)
        for pick in rng.choice(len(variants), size=per_parent, replace=False):
            quaternions.append(
                parent_rotation.compose(
                    variants[int(pick)].parent_to_child_rotation.inverse()
                ).quaternion
            )
            planted.append(parent_index)
    children = OrientationSet(
        quaternions=np.stack(quaternions, axis=0),
        crystal_frame=child_phase.crystal_frame,
        specimen_frame=specimen,
        symmetry=child_phase.symmetry,
        phase=child_phase,
    )
    planted_labels = np.asarray(planted, dtype=np.int64)
    edges: list[tuple[int, int]] = []
    for parent_index in range(parent_count):
        members = np.flatnonzero(planted_labels == parent_index)
        edges.extend((int(a), int(b)) for a, b in pairwise(members))
    for parent_index in range(parent_count - 1):
        edges.append(
            (
                int(np.flatnonzero(planted_labels == parent_index)[-1]),
                int(np.flatnonzero(planted_labels == parent_index + 1)[0]),
            )
        )
    return children, np.asarray(edges, dtype=np.int64), planted_labels, ks


def test_edge_test_matches_the_full_rotation_not_only_the_angle() -> None:
    """Regression: an angle-only edge test merges unrelated parent grains.

    The same-parent fingerprint is the double coset ``G_c (R G_p R^T) G_c``. A
    test that compares only the misorientation *angle* against the intervariant
    spectrum discards the axis, and for a cubic-cubic relationship that spectrum
    is dense enough that a 3 deg window admits most unrelated boundaries.

    This fixture makes the consequence concrete. Its cross-parent boundaries are
    first asserted to be unambiguously far from the fingerprint, so the planted
    partition is the only defensible answer; the angle-only rule nonetheless
    links most of them and collapses distinct parents together, while the
    shipped full-rotation rule recovers the planted partition exactly.
    """

    from pytex.core import (
        boundary_fingerprint_distances_deg,
        intervariant_boundary_fingerprint,
        intervariant_misorientation_angles_deg,
    )
    from pytex.core._orientation_kernels import _reduced_pair_disorientation_angles

    children, adjacency, planted, ks = _many_parent_microstructure()
    matrices = children.as_matrices()
    relative = np.einsum(
        "eji,ejk->eik",
        matrices[adjacency[:, 0]],
        matrices[adjacency[:, 1]],
        optimize=True,
    )
    cross = planted[adjacency[:, 0]] != planted[adjacency[:, 1]]
    assert int(np.count_nonzero(cross)) == 5

    fingerprint = intervariant_boundary_fingerprint(ks)
    distances = boundary_fingerprint_distances_deg(relative, fingerprint)
    # Ground truth is unambiguous: same-parent edges sit on the fingerprint and
    # cross-parent edges sit far off it, well beyond any sane tolerance.
    assert float(distances[~cross].max()) < 1e-5
    assert float(distances[cross].min()) > 8.0

    # The discarded-axis rule links most cross-parent boundaries anyway.
    operators = ks.child_phase.symmetry.operators
    table = intervariant_misorientation_angles_deg(ks)
    spectrum = np.unique(
        np.round(np.concatenate([[0.0], table[np.triu_indices(table.shape[0], k=1)]]), 6)
    )
    angles = np.degrees(_reduced_pair_disorientation_angles(relative, operators, operators))
    angle_only_linked = (
        np.min(np.abs(angles[:, None] - spectrum[None, :]), axis=1) <= 3.0
    )
    assert int(np.count_nonzero(angle_only_linked & cross)) >= 3

    # The shipped rule rejects every one of them and recovers the partition.
    result = reconstruct_parent_grains(children, adjacency, ks, tolerance_deg=3.0)
    assert result.edges_linked == int(np.count_nonzero(~cross))
    assert result.parent_count == 6
    assert _partitions_equal(result.parent_labels, planted)
    assert result.max_deviation_deg == pytest.approx(0.0, abs=1e-6)


def test_reconstruction_scales_to_many_parents_without_merging_them() -> None:
    """Partition recovery must hold across independent random microstructures.

    A single pinned fixture can flatter an edge test, so this sweeps several
    seeds and requires that the reconstruction never merges two planted parents
    whose boundary is genuinely separable, and never splits a parent whose
    children are all linked.
    """

    from pytex.core import (
        boundary_fingerprint_distances_deg,
        intervariant_boundary_fingerprint,
    )

    for seed in (11, 23, 57, 91):
        children, adjacency, planted, ks = _many_parent_microstructure(seed=seed)
        matrices = children.as_matrices()
        relative = np.einsum(
            "eji,ejk->eik",
            matrices[adjacency[:, 0]],
            matrices[adjacency[:, 1]],
            optimize=True,
        )
        cross = planted[adjacency[:, 0]] != planted[adjacency[:, 1]]
        distances = boundary_fingerprint_distances_deg(
            relative, intervariant_boundary_fingerprint(ks)
        )
        # Only judge seeds whose ground truth is unambiguous at this tolerance;
        # a cross-parent boundary that genuinely lands on the fingerprint is a
        # real physical ambiguity, not an algorithmic defect.
        if float(distances[cross].min()) <= 3.0:
            continue
        result = reconstruct_parent_grains(children, adjacency, ks, tolerance_deg=3.0)
        assert _partitions_equal(result.parent_labels, planted), f"seed {seed}"
        assert result.parent_count == 6, f"seed {seed}"
        assert result.max_deviation_deg == pytest.approx(0.0, abs=1e-6), f"seed {seed}"


def test_chance_link_probability_tracks_the_tolerance_and_warns_when_unreliable() -> None:
    """The reliability diagnostic must be reported and must drive the warning.

    A dense grain graph gives many opportunities for two unrelated grains to
    land on the same-parent fingerprint by coincidence, and one such link
    merges two parents irreversibly. The result therefore reports the
    probability of that coincidence, and `describe()` warns on the *expected
    count* over the tested edges rather than on the rate alone.
    """

    children, adjacency, _, ks = _many_parent_microstructure()

    tight = reconstruct_parent_grains(children, adjacency, ks, tolerance_deg=1.0)
    loose = reconstruct_parent_grains(children, adjacency, ks, tolerance_deg=3.0)

    # Monotone in tolerance, and bracketed by the independently measured rates
    # for a cubic-cubic Kurdjumov-Sachs fingerprint.
    assert tight.chance_link_probability < loose.chance_link_probability
    assert tight.chance_link_probability < 0.01
    assert 0.03 < loose.chance_link_probability < 0.15

    # Deterministic: the estimate is a property of the relationship and the
    # tolerance, so repeating the call must reproduce it exactly.
    again = reconstruct_parent_grains(children, adjacency, ks, tolerance_deg=3.0)
    assert again.chance_link_probability == loose.chance_link_probability

    # 29 edges at ~7% is about two expected chance links, so the loose run must
    # warn; the tight run is far below one and must not.
    assert loose.chance_link_probability * loose.edges_tested >= 1.0
    assert "WARNING" in loose.describe()
    assert "unreliable" in loose.describe()
    assert tight.chance_link_probability * tight.edges_tested < 1.0
    assert "WARNING" not in tight.describe()
    assert "fewer than one" in tight.describe()


def test_chance_link_probability_survives_the_grain_graph_entry_point() -> None:
    """The map-facing wrapper must carry the diagnostic through, not drop it."""

    parent_phase, child_phase, specimen = _phases()
    ks = OrientationRelationship.from_kurdjumov_sachs_correspondence(
        parent_phase=parent_phase, child_phase=child_phase
    )
    variants = ks.generate_variants()
    parents = [
        Orientation.from_euler(
            *euler, specimen_frame=specimen, symmetry=parent_phase.symmetry,
            phase=parent_phase,
        )
        for euler in [(20.0, 30.0, 40.0), (65.0, 20.0, 50.0)]
    ]
    column_rotations = [
        parents[0].rotation.compose(variants[0].parent_to_child_rotation.inverse()),
        parents[0].rotation.compose(variants[7].parent_to_child_rotation.inverse()),
        parents[1].rotation.compose(variants[2].parent_to_child_rotation.inverse()),
        parents[1].rotation.compose(variants[11].parent_to_child_rotation.inverse()),
    ]
    pixels = [
        Orientation(
            rotation=column_rotations[x],
            crystal_frame=child_phase.crystal_frame,
            specimen_frame=specimen,
            symmetry=child_phase.symmetry,
            phase=child_phase,
        )
        for _y in range(2)
        for x in range(4)
    ]
    crystal_map = CrystalMap(
        coordinates=np.array(
            [[float(x), float(y)] for y in range(2) for x in range(4)], dtype=np.float64
        ),
        orientations=OrientationSet.from_orientations(pixels),
        map_frame=specimen,
        grid_shape=(2, 4),
        step_sizes=(1.0, 1.0),
    )
    graph = crystal_map.segment_grains(
        max_misorientation_deg=2.0, symmetry_aware=True, connectivity=4
    ).grain_graph()
    result = reconstruct_parent_grains_from_graph(graph, ks, tolerance_deg=2.0)
    assert result.chance_link_probability > 0.0
    assert result.grain_ids is not None
    assert "fingerprint" in result.describe()


def _ambiguously_joined_parents() -> tuple[
    OrientationSet, np.ndarray, np.ndarray, list[Rotation], OrientationRelationship
]:
    """Two unrelated parents joined by a boundary the edge test cannot reject.

    Seed 1244 was searched for the worst case the fingerprint admits: two
    parents 49.18 deg apart whose children (variants 12 and 14) share a
    boundary only 0.36 deg from the same-parent fingerprint. That boundary is
    indistinguishable from a genuine same-parent one by *any* edge test, so
    connectivity alone must merge the two parents. Separating them can only
    come from single-parent consistency across the whole cluster.
    """

    parent_phase, child_phase, specimen = _phases()
    ks = OrientationRelationship.from_kurdjumov_sachs_correspondence(
        parent_phase=parent_phase, child_phase=child_phase
    )
    variants = [variant.parent_to_child_rotation for variant in ks.generate_variants()]
    rng = np.random.default_rng(1244)
    parents: list[Rotation] = []
    for _ in range(2):
        quaternion = rng.normal(size=4)
        quaternion /= np.linalg.norm(quaternion)
        parents.append(Rotation(quaternion=quaternion))

    # The ambiguity is between variant 12 of parent 0 and variant 14 of parent
    # 1; each parent additionally carries three other variants.
    picks = [[12, 3, 7, 19], [14, 1, 5, 21]]
    quaternions: list[np.ndarray] = []
    planted: list[int] = []
    for parent_index, parent_rotation in enumerate(parents):
        for variant_index in picks[parent_index]:
            quaternions.append(
                parent_rotation.compose(variants[variant_index].inverse()).quaternion
            )
            planted.append(parent_index)
    children = OrientationSet(
        quaternions=np.stack(quaternions, axis=0),
        crystal_frame=child_phase.crystal_frame,
        specimen_frame=specimen,
        symmetry=child_phase.symmetry,
        phase=child_phase,
    )
    # Chain each parent's grains, then the single ambiguous contact 0-4.
    adjacency = np.asarray(
        [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7), (0, 4)], dtype=np.int64
    )
    return children, adjacency, np.asarray(planted, dtype=np.int64), parents, ks


def test_single_parent_consistency_splits_a_coincidentally_joined_cluster() -> None:
    """Connectivity proposes; single-parent consistency disposes.

    The joining boundary here is genuinely within the same-parent fingerprint,
    so the edge test cannot and must not reject it — the test asserts that
    first. Union-find therefore hands back one cluster spanning two parents.
    The reconstruction must still return two parents, because no single
    orientation explains all eight grains.
    """

    from pytex.core import (
        boundary_fingerprint_distances_deg,
        intervariant_boundary_fingerprint,
    )
    from pytex.core._or_fitting import _symmetry_reduced_angle_between_deg

    children, adjacency, planted, parents, ks = _ambiguously_joined_parents()
    matrices = children.as_matrices()

    # The joining edge really is inside the fingerprint: unrejectable.
    joining = boundary_fingerprint_distances_deg(
        (matrices[0].T @ matrices[4])[None, :, :],
        intervariant_boundary_fingerprint(ks),
    )[0]
    assert joining < 0.5, f"fixture stale: joining edge is {joining:.3f} deg from the set"
    # And the two parents really are unrelated.
    parent_operators = ks.parent_phase.symmetry.operators
    separation = _symmetry_reduced_angle_between_deg(
        parents[0].as_matrix(),
        parents[1].as_matrix(),
        child_operators=np.eye(3, dtype=np.float64)[None, :, :],
        parent_operators=parent_operators,
    )
    assert separation > 10.0

    result = reconstruct_parent_grains(children, adjacency, ks, tolerance_deg=2.0)

    # Every edge links, including the coincidental one — connectivity alone
    # gives a single cluster of all eight grains.
    assert result.edges_linked == adjacency.shape[0]
    # Consistency nonetheless recovers the two planted parents exactly.
    assert result.parent_count == 2
    assert _partitions_equal(result.parent_labels, planted)
    assert result.max_deviation_deg == pytest.approx(0.0, abs=1e-6)
    for parent_index, parent_rotation in enumerate(parents):
        cluster = int(result.parent_labels[np.flatnonzero(planted == parent_index)[0]])
        distance = _symmetry_reduced_angle_between_deg(
            result.parent_orientations.as_matrices()[cluster],
            parent_rotation.as_matrix(),
            child_operators=np.eye(3, dtype=np.float64)[None, :, :],
            parent_operators=parent_operators,
        )
        assert distance == pytest.approx(0.0, abs=1e-6)


def test_parent_vote_counts_and_removes_support_in_bounded_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pytex.experimental import parent_grain_reconstruction as reconstruction

    batches: dict[bool, list[int]] = {False: [], True: []}

    class SmallBatchNeighbours(reconstruction._CandidateNeighbours):
        def __init__(self, *args):
            super().__init__(*args, block=48)

        def unique_pairs(self, points, *, by_owner):
            # KD-tree hits may be dense. The caller must consume batches,
            # including when removing a parent's members from the vote.
            assert points.size <= self.block
            batches[by_owner].append(points.size)
            return super().unique_pairs(points, by_owner=by_owner)

    monkeypatch.setattr(reconstruction, "_CandidateNeighbours", SmallBatchNeighbours)
    children, adjacency, planted, _, ks = _ambiguously_joined_parents()
    result = reconstruct_parent_grains(children, adjacency, ks, tolerance_deg=2.0)

    assert result.edges_linked == len(adjacency)
    assert result.parent_count == 2
    assert _partitions_equal(result.parent_labels, planted)
    assert all(len(calls) >= 2 for calls in batches.values())


def test_a_one_grain_parent_is_not_swallowed_by_a_large_neighbour() -> None:
    """A majority vote must not let a big parent claim grains it cannot explain.

    The obvious worry about deciding clusters by support is that a parent
    contributing a single grain has a single vote. It does not work that way:
    vote counts only decide which proposal is considered first, while claiming
    a member is a per-grain consistency test, so a grain belonging to a
    genuinely different parent is never claimed however large the neighbour.

    Only ambiguous junctions can test this — when the joining boundary is
    outside the fingerprint the edge test separates the parents outright and
    the vote is not exercised — so the scan keeps exactly those trials and
    requires the one-grain parent to survive the large majority of them.
    """

    from pytex.core import (
        boundary_fingerprint_distances_deg,
        intervariant_boundary_fingerprint,
    )

    parent_phase, child_phase, specimen = _phases()
    ks = OrientationRelationship.from_kurdjumov_sachs_correspondence(
        parent_phase=parent_phase, child_phase=child_phase
    )
    variants = [variant.parent_to_child_rotation for variant in ks.generate_variants()]
    fingerprint = intervariant_boundary_fingerprint(ks)
    tolerance = 3.0

    ambiguous = 0
    survived = 0
    for seed in range(400):
        rng = np.random.default_rng(seed)
        quaternions: list[np.ndarray] = []
        planted: list[int] = []
        for parent_index, size in enumerate((9, 1)):
            quaternion = rng.normal(size=4)
            quaternion /= np.linalg.norm(quaternion)
            rotation = Rotation(quaternion=quaternion)
            for pick in rng.choice(len(variants), size=size, replace=False):
                quaternions.append(
                    rotation.compose(variants[int(pick)].inverse()).quaternion
                )
                planted.append(parent_index)
        children = OrientationSet(
            quaternions=np.stack(quaternions, axis=0),
            crystal_frame=child_phase.crystal_frame,
            specimen_frame=specimen,
            symmetry=child_phase.symmetry,
            phase=child_phase,
        )
        labels = np.asarray(planted, dtype=np.int64)
        matrices = children.as_matrices()
        lone = int(np.flatnonzero(labels == 1)[0])
        joining = boundary_fingerprint_distances_deg(
            (matrices[0].T @ matrices[lone])[None, :, :], fingerprint
        )[0]
        if joining > tolerance:
            continue  # separable by the edge test alone; the vote is not tested
        ambiguous += 1
        edges = [(k, k + 1) for k in range(8)]
        edges.append((0, lone))
        result = reconstruct_parent_grains(
            children, np.asarray(edges, dtype=np.int64), ks, tolerance_deg=tolerance
        )
        large = set(np.unique(result.parent_labels[np.flatnonzero(labels == 0)]))
        survived += int(int(result.parent_labels[lone]) not in large)

    assert ambiguous >= 15, f"scan produced only {ambiguous} ambiguous junctions"
    # Measured survival is ~94%; the bound is loose so the test pins the
    # qualitative property rather than a sampling artefact.
    assert survived / ambiguous > 0.80, (
        f"one-grain parent survived only {survived}/{ambiguous} ambiguous junctions"
    )


@pytest.mark.parametrize("seed", [3, 11, 29])
@pytest.mark.parametrize("noise_deg", [0.0, 0.5])
def test_reconstruction_does_not_depend_on_the_stored_child_branch(
    seed: int, noise_deg: float
) -> None:
    """A child stored as any symmetric equivalent must imply the same parent.

    EBSD maps (and grain means) store a child orientation on an arbitrary
    branch ``C S_c``. The vote proposed only ``C V_0`` and the refinement aligned
    only within ``C V_0 G_p``, which is right only for children stored as
    ``P V_k^T``: with the branches scrambled, three planted parents came back as
    a dozen or more fragments up to 48 degrees off. Every child operator is now
    proposed, so the stored branch is irrelevant.
    """

    children, adjacency, planted, parents, ks = _planted_microstructure(
        noise_deg=noise_deg, seed=seed
    )
    operators = children.symmetry.operators
    rng = np.random.default_rng(seed + 100)
    scrambled_matrices = np.einsum(
        "nij,njk->nik",
        children.as_matrices(),
        operators[rng.integers(0, len(operators), len(children))],
    )
    scrambled = OrientationSet.from_matrices(
        scrambled_matrices,
        crystal_frame=children.crystal_frame,
        specimen_frame=children.specimen_frame,
        symmetry=children.symmetry,
        phase=children.phase,
    )
    tidy = reconstruct_parent_grains(children, adjacency, ks, tolerance_deg=3.0)
    result = reconstruct_parent_grains(scrambled, adjacency, ks, tolerance_deg=3.0)
    assert result.parent_count == 3
    assert _partitions_equal(np.asarray(result.parent_labels), planted)
    assert _partitions_equal(np.asarray(result.parent_labels), np.asarray(tidy.parent_labels))
    truth = OrientationSet.from_orientations(parents)
    errors = np.degrees(result.parent_orientations.misorientation_angles_to(truth).min(axis=1))
    assert np.all(errors < (1e-6 if noise_deg == 0.0 else 1.0))


def test_shared_variant_grains_follow_their_neighbours_across_a_twin() -> None:
    """Twin-related parents share variants; the shared grains go where they sit.

    A Sigma-3 twin pair shares six Kurdjumov-Sachs variants exactly, so a child
    grain on a shared variant is explained by both parents. The vote gave all
    of them to the better-supported parent even when every neighbour of the
    grain belonged to the twin; ambiguous members now join their neighbours.
    """

    parent_phase, child_phase, specimen = _phases()
    ks = OrientationRelationship.from_kurdjumov_sachs_correspondence(
        parent_phase=parent_phase, child_phase=child_phase
    )
    variants = np.stack(
        [variant.parent_to_child_rotation.as_matrix() for variant in ks.generate_variants()]
    )
    child_operators = child_phase.symmetry.operators
    matrix_parent = Orientation.from_euler(
        20.0,
        30.0,
        40.0,
        specimen_frame=specimen,
        symmetry=parent_phase.symmetry,
        phase=parent_phase,
    ).rotation.as_matrix()
    twin = Rotation.from_axis_angle(np.ones(3) / np.sqrt(3.0), np.deg2rad(60.0)).as_matrix()
    twin_parent = matrix_parent @ twin
    matrix_children = matrix_parent @ variants.transpose(0, 2, 1)
    twin_children = twin_parent @ variants.transpose(0, 2, 1)
    # A twin variant is shared when it equals a matrix variant up to child symmetry.
    traces = np.einsum(
        "tji,mjk,skl->tmsil", twin_children, matrix_children, child_operators
    ).trace(axis1=3, axis2=4)
    shared = np.flatnonzero(np.isclose(traces.max(axis=(1, 2)), 3.0, rtol=0.0, atol=1e-9))
    unshared_twin = np.setdiff1d(np.arange(24), shared)
    shared_in_matrix = np.flatnonzero(
        np.isclose(traces.max(axis=(0, 2)), 3.0, rtol=0.0, atol=1e-9)
    )
    unshared_matrix = np.setdiff1d(np.arange(24), shared_in_matrix)
    assert shared.size == 6  # the Sigma-3 / KS fact the test rests on

    matrix_rows = matrix_children[unshared_matrix[:8]]
    # Twin chain: unshared, shared, unshared, shared, unshared, shared, unshared, unshared.
    order = [
        unshared_twin[0], shared[0], unshared_twin[1], shared[1],
        unshared_twin[2], shared[2], unshared_twin[3], unshared_twin[4],
    ]
    twin_rows = twin_children[order]
    children = OrientationSet.from_matrices(
        np.concatenate([matrix_rows, twin_rows]),
        crystal_frame=child_phase.crystal_frame,
        specimen_frame=specimen,
        symmetry=child_phase.symmetry,
        phase=child_phase,
    )
    edges = [(i, i + 1) for i in range(7)] + [(8 + i, 9 + i) for i in range(7)]
    edges.append((7, 9))  # the matrix touches the first shared grain
    truth = np.array([0] * 8 + [1] * 8)

    result = reconstruct_parent_grains(
        children, np.asarray(edges, dtype=np.int64), ks, tolerance_deg=2.0
    )
    assert result.parent_count == 2
    assert _partitions_equal(np.asarray(result.parent_labels), truth)


@pytest.mark.parametrize("builder_name", ["kurdjumov_sachs", "nishiyama_wassermann", "bain"])
def test_neighbour_search_support_matches_a_brute_force_count(builder_name: str) -> None:
    """The k-d tree vote counts exactly the supporters an all-pairs test finds.

    Support of a candidate parent ``P`` is the number of members ``j`` with
    ``C_j^T P`` within the tolerance of some ``S_c V_k``; the vote evaluates it
    by a neighbour search so a large cluster costs memory linear in its size.
    """

    from pytex.core.transformation import boundary_fingerprint_distances_deg
    from pytex.experimental.parent_grain_reconstruction import (
        _candidate_parents,
        _CandidateNeighbours,
        _parent_branch_operators,
        _variant_descriptions,
    )

    parent_phase, child_phase, _ = _phases()
    builder = getattr(OrientationRelationship, f"from_{builder_name}_correspondence")
    relationship = builder(parent_phase=parent_phase, child_phase=child_phase)
    variants = np.stack(
        [v.parent_to_child_rotation.as_matrix() for v in relationship.generate_variants()]
    )
    child_ops = child_phase.symmetry.operators
    parent_ops = parent_phase.symmetry.operators
    branches = _parent_branch_operators(variants, child_ops, parent_ops)
    assert branches.shape[0] == variants.shape[0]

    rng = np.random.default_rng(7)
    parents = np.stack(
        [Rotation.from_axis_angle(a / np.linalg.norm(a), angle).as_matrix()
         for a, angle in zip(rng.normal(size=(3, 3)), rng.uniform(0.3, 2.5, 3), strict=True)]
    )
    count = 40
    children = np.einsum(
        "nij,nkj,nkl->nil",
        parents[rng.integers(0, 3, count)],
        variants[rng.integers(0, variants.shape[0], count)],
        child_ops[rng.integers(0, child_ops.shape[0], count)],
    )
    noise = np.stack(
        [Rotation.from_axis_angle(a / np.linalg.norm(a), np.deg2rad(rng.normal(0.0, 1.5)))
         .as_matrix() for a in rng.normal(size=(count, 3))]
    )
    children = np.einsum("nij,njk->nik", noise, children)

    tolerance = 3.0
    candidates = _candidate_parents(children, branches, variants[0])
    neighbours = _CandidateNeighbours(candidates, parent_ops, tolerance)
    points, members = neighbours.unique_pairs(
        np.arange(neighbours.point_count), by_owner=False
    )
    fast = np.zeros((neighbours.point_count, count), dtype=bool)
    fast[points, members] = True

    descriptions = _variant_descriptions(variants, child_ops)
    flat = candidates.reshape(-1, 3, 3)
    relative = np.einsum("nji,pjk->pnik", children, flat)
    brute = (
        boundary_fingerprint_distances_deg(relative.reshape(-1, 3, 3), descriptions)
        .reshape(flat.shape[0], count)
        <= tolerance
    )
    # Agreement up to pairs within 1e-9 degrees of the tolerance boundary.
    distances = boundary_fingerprint_distances_deg(
        relative.reshape(-1, 3, 3), descriptions
    ).reshape(flat.shape[0], count)
    disagreements = fast != brute
    assert np.all(np.abs(distances[disagreements] - tolerance) < 1e-9)
    assert brute.sum() > count * variants.shape[0]  # the comparison is not vacuous


def test_reconstruction_needs_a_child_grain() -> None:
    children, _, _, _, ks = _planted_microstructure()
    with pytest.raises(ValueError, match="requires at least one child grain"):
        reconstruct_parent_grains(children[:0], np.zeros((0, 2), dtype=np.int64), ks)


def test_without_adjacency_every_child_is_its_own_parent_grain() -> None:
    children, _, _, _, ks = _planted_microstructure()
    result = reconstruct_parent_grains(
        children, np.zeros((0, 2), dtype=np.int64), ks, tolerance_deg=2.0
    )
    assert result.edges_tested == 0
    assert result.edges_linked == 0
    assert result.parent_labels.tolist() == list(range(len(children)))
    assert result.cluster_sizes.tolist() == [1] * len(children)
