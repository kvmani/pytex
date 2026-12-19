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
    Rotation,
    SymmetrySpec,
    from_json_contract,
    to_json_contract,
)


def _foundation() -> tuple[ReferenceFrame, ReferenceFrame]:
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


def _phase(name: str, point_group: str, a: float) -> Phase:
    crystal, _ = _foundation()
    symmetry = SymmetrySpec.from_point_group(point_group, reference_frame=crystal)
    lattice = Lattice(a, a, a, 90.0, 90.0, 90.0, crystal_frame=crystal)
    return Phase(name=name, lattice=lattice, symmetry=symmetry, crystal_frame=crystal)


def _multiphase_map() -> tuple[CrystalMap, Phase, Phase]:
    crystal, specimen = _foundation()
    fcc = _phase("fcc_demo", "m-3m", 3.5)
    bcc = _phase("bcc_demo", "m-3m", 2.9)
    orientations = OrientationSet.from_quaternions(
        np.array(
            [
                Rotation.identity().quaternion,
                Rotation.from_bunge_euler(10.0, 0.0, 0.0).quaternion,
                Rotation.identity().quaternion,
                Rotation.from_bunge_euler(5.0, 0.0, 0.0).quaternion,
            ]
        ),
        crystal_frame=crystal,
        specimen_frame=specimen,
    )
    crystal_map = CrystalMap(
        coordinates=np.array(
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            dtype=np.float64,
        ),
        orientations=orientations,
        map_frame=specimen,
        phase_entries=(
            CrystalMapPhase(phase_id=0, name=fcc.name, symmetry=fcc.symmetry, phase=fcc),
            CrystalMapPhase(phase_id=1, name=bcc.name, symmetry=bcc.symmetry, phase=bcc),
        ),
        phase_ids=np.array([0, 0, 1, 1], dtype=np.int64),
        grid_shape=(2, 2),
        step_sizes=(1.0, 1.0),
    )
    return crystal_map, fcc, bcc


def test_multiphase_crystal_map_tracks_phase_assignments_and_selection() -> None:
    crystal_map, fcc, _ = _multiphase_map()
    assert crystal_map.is_multiphase
    assert crystal_map.phase_summary() == {"fcc_demo": 2, "bcc_demo": 2}
    assert crystal_map.phase_entry_for_index(0) is not None
    assert crystal_map.phase_entry_for_index(0).name == "fcc_demo"
    selected = crystal_map.select_phase("fcc_demo")
    assert len(selected.orientations) == 2
    assert selected.orientations.phase == fcc
    assert selected.grid_shape is None
    assert any("graph mode" in note for note in selected.validate())


def test_single_explicit_phase_uses_its_nonzero_id_when_assignments_are_omitted() -> None:
    crystal, specimen = _foundation()
    phase = _phase("bcc_demo", "m-3m", 2.9)
    entry = CrystalMapPhase(phase_id=3, name=phase.name, symmetry=phase.symmetry, phase=phase)
    crystal_map = CrystalMap(
        coordinates=np.array([[0., 0.], [1., 0.]]),
        orientations=OrientationSet.from_quaternions(
            [[1., 0., 0., 0.], [1., 0., 0., 0.]], crystal_frame=crystal, specimen_frame=specimen,
        ),
        map_frame=specimen,
        phase_entries=(entry,),
    )
    np.testing.assert_array_equal(crystal_map.phase_ids, [3, 3])
    assert crystal_map.phase_entry_for_index(0) == entry
    np.testing.assert_array_equal(crystal_map.phase_mask(3), [True, True])
    assert crystal_map.select_phase(3).orientations.phase == phase
    restored = from_json_contract(to_json_contract(crystal_map))
    assert isinstance(restored, CrystalMap)
    np.testing.assert_array_equal(restored.phase_ids, [3, 3])


def test_multiphase_texture_outputs_require_phase_selector() -> None:
    crystal_map, _, _ = _multiphase_map()
    with pytest.raises(ValueError):
        crystal_map.to_odf()
    odf = crystal_map.to_odf(phase="fcc_demo")
    assert odf.orientations.phase is not None
    assert odf.orientations.phase.name == "fcc_demo"


def test_multiphase_segmentation_does_not_merge_across_phase_boundaries() -> None:
    crystal_map, _, _ = _multiphase_map()
    segmentation = crystal_map.segment_grains(
        max_misorientation_deg=15.0,
        symmetry_aware=True,
        connectivity=4,
    )
    assert len(segmentation.grains) == 2
    assert np.array_equal(segmentation.labels, np.array([0, 0, 1, 1], dtype=np.int64))


def test_boundary_network_uses_symmetry_of_each_phase() -> None:
    crystal, specimen = _foundation()
    cubic = SymmetrySpec.from_point_group("432", reference_frame=crystal)
    triclinic = SymmetrySpec.identity(reference_frame=crystal)
    # The first phase has a quarter-turn about [001]. Its 96, 105 and 90
    # degree increments reduce to 6, 15 and 0. The second phase's matching
    # 96-degree increment stays 96, and its 15-degree increment stays 15.
    angles = [0, 96, 201, 291, 96, 0, 15]
    orientations = OrientationSet.from_quaternions(
        [Rotation.from_axis_angle([0, 0, 1], np.deg2rad(angle)).quaternion for angle in angles],
        crystal_frame=crystal,
        specimen_frame=specimen,
    )
    crystal_map = CrystalMap(
        coordinates=np.column_stack((np.arange(7.0), np.zeros(7))),
        orientations=orientations,
        map_frame=specimen,
        phase_entries=(
            CrystalMapPhase(23, "triclinic", triclinic),
            CrystalMapPhase(7, "cubic", cubic),
        ),
        phase_ids=[7, 7, 7, 7, 23, 23, 23],
        grid_shape=(1, 7),
        step_sizes=(1.0, 2.0),
    )
    segmentation = crystal_map.segment_grains(max_misorientation_deg=2.0, connectivity=4)
    np.testing.assert_array_equal(segmentation.labels, [0, 1, 2, 2, 3, 4, 5])
    network = segmentation.boundary_network(high_angle_threshold_deg=15.0)
    assert [(s.left_index, s.right_index) for s in network.segments] == [
        (0, 1), (1, 2), (4, 5), (5, 6)
    ]
    assert [s.misorientation_deg for s in network.segments] == pytest.approx([6, 15, 96, 15])
    assert network.high_angle_count == 3
    assert network.total_length == pytest.approx(8.0)
    assert [edge.high_angle_fraction for edge in network.grain_graph().edges] == [0, 1, 1, 1]
    assert segmentation.boundary_network(high_angle_threshold_deg=15.000001).high_angle_count == 1
    filtered = segmentation.boundary_network(min_misorientation_deg=15.0)
    assert [(s.left_index, s.right_index) for s in filtered.segments] == [(1, 2), (4, 5), (5, 6)]

    raw = crystal_map.segment_grains(
        max_misorientation_deg=2.0, connectivity=4, symmetry_aware=False
    ).boundary_network()
    assert [(s.left_index, s.right_index) for s in raw.segments] == [
        (0, 1), (1, 2), (2, 3), (4, 5), (5, 6)
    ]
    assert [s.misorientation_deg for s in raw.segments] == pytest.approx([96, 105, 90, 96, 15])


def test_grain_reference_and_grod_use_each_phase_symmetry() -> None:
    crystal, specimen = _foundation()
    cubic = _phase("cubic", "432", 3.5)
    triclinic = SymmetrySpec.identity(reference_frame=crystal)
    # About the cubic fourfold axis the member angles 0, 90, 89, 91, 92
    # fold to 0, 0, -1, 1, 2. Their median is 0 (first member on a tie).
    # Without reduction the same angles have their unique median at 90.
    angles = [0, 90, 89, 91, 92] * 2
    orientations = OrientationSet.from_quaternions(
        [Rotation.from_axis_angle([0, 0, 1], np.deg2rad(angle)).quaternion for angle in angles],
        crystal_frame=crystal,
        specimen_frame=specimen,
    )
    crystal_map = CrystalMap(
        coordinates=np.column_stack((np.arange(10.0), np.zeros(10))),
        orientations=orientations,
        map_frame=specimen,
        phase_entries=(
            CrystalMapPhase(23, "triclinic", triclinic),
            CrystalMapPhase(7, cubic.name, cubic.symmetry, phase=cubic),
        ),
        phase_ids=[7] * 5 + [23] * 5,
        grid_shape=(1, 10),
        step_sizes=(1.0, 1.0),
    )
    # A large cutoff retains both planted grains even in raw-angle mode.
    segmentation = crystal_map.segment_grains(max_misorientation_deg=95.0, connectivity=4)
    np.testing.assert_array_equal(segmentation.labels, [0] * 5 + [1] * 5)
    assert [grain.reference_orientation_index for grain in segmentation.grains] == [0, 6]
    cubic_reference, triclinic_reference = [
        segmentation.reference_orientation(grain) for grain in segmentation.grains
    ]
    assert cubic_reference.phase is cubic and cubic_reference.symmetry is cubic.symmetry
    assert triclinic_reference.phase is None and triclinic_reference.symmetry is triclinic
    np.testing.assert_array_equal(
        cubic_reference.rotation.quaternion, orientations[0].rotation.quaternion
    )
    np.testing.assert_array_equal(
        triclinic_reference.rotation.quaternion, orientations[6].rotation.quaternion
    )
    grod = segmentation.grod_map_deg()
    np.testing.assert_allclose(grod, [[0, 0, 1, 1, 2, 90, 0, 1, 1, 2]], atol=1e-10)
    assert not grod.flags.writeable

    raw = crystal_map.segment_grains(
        max_misorientation_deg=95.0, connectivity=4, symmetry_aware=False
    )
    np.testing.assert_array_equal(raw.labels, segmentation.labels)
    assert [grain.reference_orientation_index for grain in raw.grains] == [1, 6]
    np.testing.assert_allclose(raw.grod_map_deg(), [[90, 0, 1, 1, 2] * 2], atol=1e-10)


@pytest.mark.parametrize("masked", [False, True], ids=["raster", "gap"])
def test_merge_small_grains_skips_unmergeable_grains(masked: bool) -> None:
    crystal, specimen = _foundation()
    fcc = _phase("fcc_demo", "m-3m", 3.5)
    bcc = _phase("bcc_demo", "m-3m", 2.9)
    x = np.arange(11, dtype=float)
    phase_ids = np.array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
    if masked:
        # The last point has the same phase and orientation as point 9,
        # but the missing position at x=10 disconnects them.
        x[-1] = 11.0
        phase_ids[-1] = 0
    angles = [0, 0, 0, 0, 10, 10, 10, 0, 0, 0, 0]
    crystal_map = CrystalMap(
        coordinates=np.column_stack((x, np.zeros_like(x))),
        orientations=OrientationSet.from_euler_angles(
            [[angle, 0, 0] for angle in angles], crystal_frame=crystal, specimen_frame=specimen
        ),
        map_frame=specimen,
        phase_entries=(
            CrystalMapPhase(phase_id=0, name=fcc.name, symmetry=fcc.symmetry, phase=fcc),
            CrystalMapPhase(phase_id=1, name=bcc.name, symmetry=bcc.symmetry, phase=bcc),
        ),
        phase_ids=phase_ids,
        grid_shape=None if masked else (1, len(x)),
        step_sizes=(1.0, 1.0),
    )
    expected_pairs = [[i, i + 1] for i in range(9 if masked else 10)]
    np.testing.assert_array_equal(crystal_map.neighbor_pairs(connectivity=4), expected_pairs)
    segmentation = crystal_map.segment_grains(
        max_misorientation_deg=5.0, connectivity=4, symmetry_aware=False
    )

    # Only points 4 and 6 can merge, with the three-point grains to their
    # left and right respectively. They tie in size, so point 4 goes first.
    original_labels = [0, 1, 1, 1, 2, 3, 4, 5, 5, 5, 6]
    one_merge_labels = [0, 1, 1, 1, 1, 2, 3, 4, 4, 4, 5]
    stable_labels = [0, 1, 1, 1, 1, 2, 3, 3, 3, 3, 4]
    np.testing.assert_array_equal(segmentation.labels, original_labels)
    skipped = segmentation.merge_small_grains(min_size=3, max_iterations=0)
    single = segmentation.merge_small_grains(min_size=3, until_stable=False)
    capped = segmentation.merge_small_grains(min_size=3, max_iterations=1)
    stable = segmentation.merge_small_grains(min_size=3)
    np.testing.assert_array_equal(skipped.labels, original_labels)
    np.testing.assert_array_equal(single.labels, one_merge_labels)
    np.testing.assert_array_equal(capped.labels, one_merge_labels)
    np.testing.assert_array_equal(stable.labels, stable_labels)
    assert stable.crystal_map is crystal_map
    assert [grain.size for grain in stable.grains] == [1, 4, 1, 4, 1]
    np.testing.assert_array_equal(stable.merge_small_grains(min_size=3).labels, stable_labels)
    np.testing.assert_array_equal(segmentation.merge_small_grains(min_size=3).labels, stable_labels)
    np.testing.assert_array_equal(segmentation.labels, original_labels)


@pytest.mark.parametrize(
    ("phase_id", "symmetry_aware", "angles", "boundary_angles", "extra_contact", "merged_label"),
    [
        pytest.param(7, True, (20, 95), (20, 5), False, 1, id="cubic-reduction"),
        pytest.param(23, True, (20, 95), (20, 95), False, 0, id="triclinic-control"),
        pytest.param(7, False, (20, 95), (20, 95), False, 0, id="raw-angle"),
        pytest.param(7, True, (20, 20), (20, 20), False, 0, id="exact-angle-tie"),
        pytest.param(7, True, (95, 5), (5, 5), False, 0, id="symmetry-equivalent-tie"),
        pytest.param(7, True, (20, 95), (20, 5), True, 0, id="contact-count-first"),
    ],
)
def test_merge_small_grains_ranks_same_phase_contact_targets(
    phase_id: int,
    symmetry_aware: bool,
    angles: tuple[float, float],
    boundary_angles: tuple[float, float],
    extra_contact: bool,
    merged_label: int,
) -> None:
    crystal, specimen = _foundation()
    cubic = SymmetrySpec.from_point_group("432", reference_frame=crystal)
    triclinic = SymmetrySpec.identity(reference_frame=crystal)
    foreign_phase = 23 if phase_id == 7 else 7
    left_angle, right_angle = angles
    # Pixel 2 is a singleton between two larger same-phase candidates.
    # Pixel 5 is directly adjacent and has the same orientation in a different
    # phase. Same-phase pixel 6 has the same orientation across a physical gap.
    coordinates = [(0, 1), (1, 1), (2, 1), (3, 1), (4, 1), (2, 0), (8, 1)]
    phases = [phase_id, phase_id, phase_id, phase_id, phase_id, foreign_phase, phase_id]
    point_angles = [left_angle, left_angle, 0.0, right_angle, right_angle, 0.0, 0.0]
    initial_labels = [0, 0, 1, 2, 2, 3, 4]
    expected_contacts = {(1, 2): boundary_angles[0], (2, 3): boundary_angles[1]}
    if extra_contact:
        coordinates.extend([(2, 2), (1, 2)])
        phases.extend([phase_id, phase_id])
        point_angles.extend([left_angle, left_angle])
        initial_labels.extend([0, 0])
        expected_contacts[2, 7] = boundary_angles[0]

    crystal_map = CrystalMap(
        coordinates=np.array(coordinates, dtype=float),
        orientations=OrientationSet.from_quaternions(
            [
                Rotation.from_axis_angle([0, 0, 1], np.deg2rad(angle)).quaternion
                for angle in point_angles
            ],
            crystal_frame=crystal,
            specimen_frame=specimen,
        ),
        map_frame=specimen,
        phase_entries=(
            CrystalMapPhase(7, "cubic", cubic),
            CrystalMapPhase(23, "triclinic", triclinic),
        ),
        phase_ids=phases,
        step_sizes=(1.0, 1.0),
    )
    segmentation = crystal_map.segment_grains(
        max_misorientation_deg=2.0, connectivity=4, symmetry_aware=symmetry_aware
    )
    np.testing.assert_array_equal(segmentation.labels, initial_labels)
    contacts = {
        (s.left_index, s.right_index): s.misorientation_deg
        for s in segmentation.boundary_network().segments
    }
    assert contacts == pytest.approx(expected_contacts)

    cleaned = segmentation.merge_small_grains(min_size=2)
    expected = [0, 0, merged_label, 1, 1, 2, 3]
    if extra_contact:
        expected.extend([0, 0])
    np.testing.assert_array_equal(cleaned.labels, expected)
    assert cleaned.crystal_map is crystal_map
    np.testing.assert_array_equal(segmentation.labels, initial_labels)


@pytest.mark.parametrize("variant", ["bridge", "phase-boundary", "masked"])
def test_majority_smoothing_counts_connected_components(variant: str) -> None:
    crystal, specimen = _foundation()
    fcc = _phase("fcc_demo", "m-3m", 3.5)
    bcc = _phase("bcc_demo", "m-3m", 2.9)
    point_ids = np.arange(45)
    bridge = 22
    left = [10, 11, 19, 20, 21, 28, 29]
    right = [15, 16, 23, 24, 25, 33, 34]
    foreground = sorted([*left, bridge, *right])
    background = sorted(set(point_ids) - set(foreground))
    phase_ids = np.zeros(45, dtype=np.int64)
    other_phase = 13  # One of the six background neighbours of the bridge.
    if variant == "phase-boundary":
        phase_ids[other_phase] = 1
        background.remove(other_phase)
    if variant == "masked":
        point_ids = point_ids[point_ids != bridge]
    # A 20-degree dumbbell spans the centre of a 0-degree background.
    angles = np.zeros((45, 3))
    angles[foreground, 0] = 20.0
    crystal_map = CrystalMap(
        coordinates=np.column_stack((point_ids % 9 * 2.0, point_ids // 9 * 3.0)),
        orientations=OrientationSet.from_euler_angles(
            angles[point_ids], crystal_frame=crystal, specimen_frame=specimen
        ),
        map_frame=specimen,
        phase_entries=(
            CrystalMapPhase(phase_id=0, name=fcc.name, symmetry=fcc.symmetry, phase=fcc),
            CrystalMapPhase(phase_id=1, name=bcc.name, symmetry=bcc.symmetry, phase=bcc),
        ),
        phase_ids=phase_ids[point_ids],
        grid_shape=None if variant == "masked" else (5, 9),
        step_sizes=(2.0, 3.0),
    )
    segmentation = crystal_map.segment_grains(
        max_misorientation_deg=5.0, connectivity=8, symmetry_aware=False
    )
    initial_members = [point_ids[grain.member_indices].tolist() for grain in segmentation.grains]
    if variant == "masked":
        assert initial_members == [background, left, right]
        with pytest.raises(ValueError, match="require a 2D grid_shape"):
            segmentation.majority_smoothed(min_neighbor_votes=6)
        return

    if variant == "phase-boundary":
        expected = [background, foreground, [other_phase]]
        expected_areas = {0: 174.0, 1: 90.0, 2: 6.0}
        assert initial_members == expected
    else:
        assert initial_members == [background, foreground]
        # Six background neighbours outvote the bridge's two foreground
        # neighbours. The remaining lobes have no edge or corner in common.
        expected = [sorted([*background, bridge]), left, right]
        expected_areas = {0: 186.0, 1: 42.0, 2: 42.0}
    smoothed = segmentation.majority_smoothed(min_neighbor_votes=6)
    assert smoothed.crystal_map is crystal_map
    assert [grain.member_indices.tolist() for grain in smoothed.grains] == expected
    assert smoothed.grain_areas() == expected_areas
    np.testing.assert_array_equal(
        segmentation.majority_smoothed(iterations=2, min_neighbor_votes=6).labels, smoothed.labels
    )


@pytest.mark.parametrize("step_sizes", [None, (0.8, 0.8)], ids=["inferred", "off-lattice"])
def test_neighbor_graph_supports_irregular_coordinate_mode(
    step_sizes: tuple[float, float] | None,
) -> None:
    crystal, specimen = _foundation()
    phase = _phase("single", "432", 3.0)
    orientations = OrientationSet.from_quaternions(
        np.array(
            [
                Rotation.identity().quaternion,
                Rotation.from_bunge_euler(2.0, 0.0, 0.0).quaternion,
                Rotation.from_bunge_euler(4.0, 0.0, 0.0).quaternion,
            ]
        ),
        crystal_frame=crystal,
        specimen_frame=specimen,
        phase=phase,
    )
    crystal_map = CrystalMap(
        coordinates=np.array([[0.0, 0.0], [0.8, 0.0], [0.0, 0.9]], dtype=np.float64),
        orientations=orientations,
        map_frame=specimen,
        step_sizes=step_sizes,
    )
    graph = crystal_map.neighbor_graph(connectivity=4, order=1)
    assert graph.mode == "coordinate_radius"
    np.testing.assert_array_equal(graph.pairs, [[0, 1]])
    np.testing.assert_allclose(graph.distances, [0.8])


def test_neighbor_graph_includes_diagonals_for_eight_connectivity() -> None:
    crystal, specimen = _foundation()
    phase = _phase("single", "432", 3.0)
    orientations = OrientationSet.from_quaternions(
        np.array(
            [
                Rotation.identity().quaternion,
                Rotation.identity().quaternion,
                Rotation.identity().quaternion,
                Rotation.from_bunge_euler(10.0, 0.0, 0.0).quaternion,
            ]
        ),
        crystal_frame=crystal,
        specimen_frame=specimen,
        phase=phase,
    )
    crystal_map = CrystalMap(
        coordinates=np.array(
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            dtype=np.float64,
        ),
        orientations=orientations,
        map_frame=specimen,
        grid_shape=(2, 2),
        step_sizes=(1.0, 1.0),
    )
    neighbor_pairs = crystal_map.neighbor_graph(connectivity=8, order=1).pairs
    pair_set = {tuple(pair.tolist()) for pair in neighbor_pairs}
    assert (0, 3) in pair_set
    assert (1, 2) in pair_set
    kam_4 = crystal_map.kernel_average_misorientation_deg(connectivity=4, symmetry_aware=False)
    kam_8 = crystal_map.kernel_average_misorientation_deg(connectivity=8, symmetry_aware=False)
    assert kam_4[0, 0] == pytest.approx(0.0)
    assert kam_8[0, 0] > 0.0


def _two_symmetries(angles: list[float]) -> CrystalMap:
    crystal, specimen = _foundation()
    cubic = SymmetrySpec.from_point_group("432", reference_frame=crystal)
    triclinic = SymmetrySpec.identity(reference_frame=crystal)
    orientations = OrientationSet.from_quaternions(
        [Rotation.from_axis_angle([0, 0, 1], np.deg2rad(d)).quaternion for d in angles * 2],
        crystal_frame=crystal,
        specimen_frame=specimen,
    )
    n = len(angles)
    return CrystalMap(
        coordinates=np.column_stack((np.arange(2 * n), np.zeros(2 * n))),
        orientations=orientations,
        map_frame=specimen,
        phase_entries=(CrystalMapPhase(7, "cubic", cubic), CrystalMapPhase(23, "tri", triclinic)),
        phase_ids=[7] * n + [23] * n,
        grid_shape=(1, 2 * n),
        step_sizes=(1.0, 1.0),
    )


def test_grain_statistics_match_phase_selection_and_raw_control() -> None:
    scan = _two_symmetries([0, 90])
    grains = scan.segment_grains(max_misorientation_deg=95, connectivity=4)
    assert grains.grain_orientation_spread_deg() == pytest.approx({0: 0, 1: 45}, abs=1e-9)
    np.testing.assert_allclose(grains.gos_map_deg(), [[0, 0, 45, 45]], atol=1e-9)
    for index, phase_id in enumerate((7, 23)):
        phase = scan.select_phase(phase_id)
        selected = phase.segment_grains(max_misorientation_deg=95, connectivity=4)
        mean = grains.grain_mean_orientations()[index]
        assert mean.symmetry == phase.orientations.symmetry
        assert mean.distance_to(selected.grain_mean_orientations()[0]) < 1e-7
        raw = phase.segment_grains(
            max_misorientation_deg=95, connectivity=4, symmetry_aware=False
        )
        assert raw.grain_orientation_spread_deg()[0] == pytest.approx(45)


def test_spike_replacement_uses_the_neighbors_phase_symmetry() -> None:
    scan = _two_symmetries([0, 0, 35, 90, 90])
    cleaned = scan.remove_wild_spikes(threshold_deg=20, connectivity=4)
    angles = np.degrees(cleaned.orientations.to_axes_angles()[1])
    np.testing.assert_allclose(angles[[2, 7]], [0, 45], atol=1e-7)
    np.testing.assert_array_equal(cleaned.phase_ids, scan.phase_ids)
