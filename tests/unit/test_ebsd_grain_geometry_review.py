"""Grain statistics must not depend on the order in which points are stored.

A scan lists its points in raster order, so the first member of a grain is its
top-left pixel, which sits on the grain boundary and is the pixel most likely
to be mis-indexed. Grain means, GOS and references are physical properties of
the grain and must come out the same however the points are listed.
"""

from __future__ import annotations

import numpy as np
import pytest

from pytex import CrystalMap, OrientationSet
from tests.unit.test_ebsd_performance_equivalence import noisy_grain_map


def _shuffled(crystal_map: CrystalMap, seed: int) -> tuple[CrystalMap, np.ndarray]:
    """The same points as an unstructured map, listed in a random order."""

    order = np.random.default_rng(seed).permutation(len(crystal_map.orientations))
    orientations = crystal_map.orientations
    shuffled = CrystalMap(
        coordinates=crystal_map.coordinates[order],
        orientations=OrientationSet.from_quaternions(
            orientations.quaternions[order],
            crystal_frame=orientations.crystal_frame,
            specimen_frame=orientations.specimen_frame,
            symmetry=orientations.symmetry,
        ),
        map_frame=crystal_map.map_frame,
        step_sizes=crystal_map.step_sizes,
    )
    return shuffled, order


def _angle_deg(first, second) -> float:
    pair = OrientationSet.from_quaternions(
        np.stack([first.rotation.quaternion, second.rotation.quaternion]),
        crystal_frame=first.crystal_frame,
        specimen_frame=first.specimen_frame,
        symmetry=first.symmetry,
    )
    return float(pair.spread_angles_deg(reference=second)[0])


@pytest.mark.parametrize("seed", range(3))
def test_grain_mean_and_gos_do_not_depend_on_point_order(seed: int) -> None:
    raster = noisy_grain_map(seed + 40, rows=16, cols=16, noise=0.12, two_phase=False)
    merged = raster.segment_grains(max_misorientation_deg=5.0).merge_small_grains(min_size=6)
    # Merging folds stray pixels into grains, which is where order mattered.
    shuffled_map, order = _shuffled(raster, seed)
    shuffled = shuffled_map.segment_grains(max_misorientation_deg=5.0).merge_small_grains(
        min_size=6
    )
    position = np.empty_like(order)
    position[order] = np.arange(order.size)

    raster_means = merged.grain_mean_orientations()
    shuffled_means = shuffled.grain_mean_orientations()
    raster_gos = merged.grain_orientation_spread_deg()
    shuffled_gos = shuffled.grain_orientation_spread_deg()
    compared = 0
    for grain in merged.grains:
        partner = int(shuffled.labels[position[grain.member_indices[0]]])
        partner_grain = shuffled.grains[partner]
        if not np.array_equal(np.sort(order[partner_grain.member_indices]), grain.member_indices):
            continue  # the cleanup broke a tie differently; nothing to compare
        assert order[partner_grain.reference_orientation_index] == grain.reference_orientation_index
        assert _angle_deg(shuffled_means[partner], raster_means[grain.grain_id]) < 1e-6
        assert shuffled_gos[partner] == pytest.approx(raster_gos[grain.grain_id], abs=1e-8)
        compared += 1
    assert compared >= len(merged.grains) // 2


def _two_grain_square_map(rows: int, cols: int, dx: float, dy: float) -> CrystalMap:
    from pytex import Rotation, SymmetrySpec

    reference = noisy_grain_map(0, rows=2, cols=2, two_phase=False)
    frames = reference.orientations
    yy, xx = np.mgrid[0:rows, 0:cols]
    quaternions = np.array(
        [
            Rotation.identity().quaternion
            if column < cols // 2
            else Rotation.from_bunge_euler(30.0, 20.0, 0.0).quaternion
            for column in xx.ravel()
        ]
    )
    return CrystalMap(
        coordinates=np.column_stack([xx.ravel() * dx, yy.ravel() * dy]),
        orientations=OrientationSet.from_quaternions(
            quaternions,
            crystal_frame=frames.crystal_frame,
            specimen_frame=frames.specimen_frame,
            symmetry=SymmetrySpec.from_point_group("m-3m", reference_frame=frames.crystal_frame),
        ),
        map_frame=reference.map_frame,
        grid_shape=(rows, cols),
        step_sizes=(dx, dy),
    )


@pytest.mark.parametrize("connectivity", [4, 8])
def test_boundary_length_is_face_length_whatever_the_connectivity(connectivity: int) -> None:
    """A straight boundary across ten rows of height dy is 10 dy long.

    Under 8-connectivity each boundary row also has two diagonal contacts,
    which touch at a corner and share no face; they once added their centre
    distance and made the boundary about 3.5 times too long.
    """

    crystal_map = _two_grain_square_map(10, 8, dx=0.5, dy=2.0)
    segmentation = crystal_map.segment_grains(
        max_misorientation_deg=5.0, connectivity=connectivity
    )
    network = segmentation.boundary_network()
    assert network.count == (10 if connectivity == 4 else 28)
    assert network.total_length == pytest.approx(20.0)
    edge = network.grain_graph().edges[0]
    assert edge.total_length == pytest.approx(20.0)
    # The same face model on the unstructured (coordinate-lattice) path.
    lattice_map = CrystalMap(
        coordinates=crystal_map.coordinates,
        orientations=crystal_map.orientations,
        map_frame=crystal_map.map_frame,
        step_sizes=crystal_map.step_sizes,
    )
    lattice_network = lattice_map.segment_grains(
        max_misorientation_deg=5.0, connectivity=connectivity
    ).boundary_network()
    assert lattice_network.total_length == pytest.approx(20.0)


def test_hexagonal_boundary_faces_are_hexagon_sides() -> None:
    """On a regular hexagonal grid every shared face is dx / sqrt(3) long."""

    from pathlib import Path

    from pytex.adapters import read_ang

    fixture = Path(__file__).parents[2] / "fixtures" / "ebsd" / "synthetic_hex_grid.ang"
    crystal_map = read_ang(fixture).crystal_map
    labels = np.arange(len(crystal_map.orientations))
    segmentation = crystal_map._segmentation_from_labels(
        labels, max_misorientation_deg=5.0, symmetry_aware=True, connectivity=6
    )
    network = segmentation.boundary_network()
    dx = crystal_map.step_sizes[0]
    assert network.count == len(crystal_map.neighbor_pairs())
    np.testing.assert_allclose(
        [segment.length for segment in network.segments], dx / np.sqrt(3.0), rtol=1e-9
    )


@pytest.mark.parametrize("connectivity", [4, 8])
def test_boundary_faces_lie_on_the_boundary_in_every_renderer(connectivity: int) -> None:
    """A straight boundary between columns is drawn as vertical faces on that line.

    The matplotlib overlay once drew the line joining the two cell centres,
    which crosses the boundary at right angles; corner-only contacts have no
    face and must not be drawn at all.
    """

    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    from pytex.app.services._ebsd_inputs import _boundary_lines
    from pytex.plotting import plot_ipf_map

    crystal_map = _two_grain_square_map(6, 4, dx=0.5, dy=2.0)
    network = crystal_map.segment_grains(
        max_misorientation_deg=5.0, connectivity=connectivity
    ).boundary_network()
    boundary_x = 0.5 * (1 * 0.5 + 2 * 0.5)  # between columns 1 and 2

    faces = network.face_endpoints()
    drawn = faces[[segment.length > 0.0 for segment in network.segments]]
    assert drawn.shape == (6, 2, 2)
    np.testing.assert_allclose(drawn[:, :, 0], boundary_x)
    np.testing.assert_allclose(np.abs(drawn[:, 1, 1] - drawn[:, 0, 1]), 2.0)

    figure = plot_ipf_map(crystal_map, boundary_overlay=network)
    try:
        (collection,) = [
            artist for artist in figure.axes[0].collections if isinstance(artist, LineCollection)
        ]
        plotted = np.array(collection.get_segments())
        np.testing.assert_allclose(plotted, drawn)
    finally:
        plt.close(figure)

    lines = _boundary_lines(network, crystal_map)
    assert len(lines) == 6
    np.testing.assert_allclose([line["x1"] for line in lines], boundary_x)
    np.testing.assert_allclose([line["x2"] for line in lines], boundary_x)
