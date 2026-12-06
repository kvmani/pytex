from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from pytex import CrystalMap, from_json_contract, to_json_contract
from pytex.adapters import read_ang
from pytex.plotting import plot_kam_map

_FIXTURE = Path(__file__).parents[2] / "fixtures" / "ebsd" / "synthetic_hex_grid.ang"

_FIRST_SHELL_PAIRS = np.array(
    [
        [0, 1],
        [0, 3],
        [1, 2],
        [1, 3],
        [1, 4],
        [2, 4],
        [3, 4],
        [3, 5],
        [3, 6],
        [4, 6],
        [4, 7],
        [5, 6],
        [6, 7],
    ],
    dtype=np.int64,
)


def test_hex_ang_import_preserves_ragged_topology_and_properties() -> None:
    result = read_ang(_FIXTURE)
    crystal_map = result.crystal_map

    assert crystal_map.grid_kind == "hexagonal"
    assert crystal_map.grid_shape is None
    assert crystal_map.row_lengths == (3, 2, 3)
    assert crystal_map.default_connectivity == 6
    assert_allclose(crystal_map.step_sizes, (1.0, np.sqrt(3.0) / 2.0), atol=5e-13)
    assert result.manifest.metadata["sampleid"] == "synthetic_hex_grid_not_experimental"
    image_quality = crystal_map.property_map("image_quality")
    assert image_quality.shape == (3, 3)
    assert np.isnan(image_quality[1, 2])
    assert_allclose(image_quality[~np.isnan(image_quality)], 60.0)


def test_hex_first_shell_and_kam_match_direct_analytic_count() -> None:
    crystal_map = read_ang(_FIXTURE).crystal_map
    graph = crystal_map.neighbor_graph()

    assert graph.mode == "hexagonal_grid"
    assert graph.connectivity == 6
    assert graph.order == 1
    assert_array_equal(graph.pairs, _FIRST_SHELL_PAIRS)
    assert_allclose(graph.distances, 1.0, atol=5e-10)
    second_shell = crystal_map.neighbor_graph(order=2)
    assert len(second_shell.pairs) == 26
    assert not np.any(np.all(second_shell.pairs == (0, 7), axis=1))

    # Only point 1 is rotated by 6 degrees. Its four incident edges are 6 deg;
    # every other edge is zero, so each KAM is 6 / local degree when incident.
    expected_kam = np.array([3.0, 6.0, 3.0, 1.2, 1.2, 0.0, 0.0, 0.0])
    assert_allclose(
        crystal_map.kernel_average_misorientation_deg(),
        expected_kam,
        atol=2e-7,
    )


@pytest.mark.parametrize(("scale", "offset"), [(1.0, 2e12), (1e-13, 0.0), (0.1, 1000.0)])
def test_hex_topology_is_independent_of_coordinate_origin_and_units(
    scale: float, offset: float
) -> None:
    original = read_ang(_FIXTURE).crystal_map
    transformed = replace(
        original,
        coordinates=original.coordinates * scale + [offset, 0.0],
        step_sizes=tuple(np.asarray(original.step_sizes) * scale),
    )
    graph = transformed.neighbor_graph()
    assert_array_equal(graph.pairs, _FIRST_SHELL_PAIRS)
    assert_allclose(graph.distances / scale, 1.0, atol=5e-10)
    assert transformed.segment_grains(max_misorientation_deg=5.0).grain_sizes() == {0: 7, 1: 1}


def test_hex_segmentation_and_contract_keep_six_neighbor_semantics() -> None:
    crystal_map = read_ang(_FIXTURE).crystal_map
    segmentation = crystal_map.segment_grains(max_misorientation_deg=5.0)

    assert segmentation.connectivity == 6
    assert segmentation.grain_sizes() == {0: 7, 1: 1}
    assert segmentation.label_grid.shape == (3, 3)
    assert segmentation.label_grid[1, 2] == -1
    assert segmentation.grod_map_deg().shape == (8,)
    with pytest.raises(ValueError, match="rectangular pixel faces"):
        segmentation.grain_perimeters()

    restored = from_json_contract(to_json_contract(crystal_map))
    assert isinstance(restored, CrystalMap)
    assert restored.grid_kind == "hexagonal"
    assert restored.row_lengths == (3, 2, 3)
    assert_array_equal(restored.neighbor_pairs(), _FIRST_SHELL_PAIRS)
    assert_allclose(restored.get_property("confidence_index"), 0.95)
    assert "six-neighbour first-shell topology" in restored.describe()


def test_hex_topology_invariants_and_explicit_connectivity_errors() -> None:
    crystal_map = read_ang(_FIXTURE).crystal_map

    with pytest.raises(ValueError, match="exactly one entry"):
        replace(crystal_map, row_lengths=(3, 2))
    with pytest.raises(ValueError, match="requires connectivity=6"):
        crystal_map.neighbor_graph(connectivity=4)
    aligned_coordinates = np.array(crystal_map.coordinates, copy=True)
    aligned_coordinates[3:5, 0] = (0.0, 1.0)
    with pytest.raises(ValueError, match="do not form staggered"):
        replace(crystal_map, coordinates=aligned_coordinates)
    with pytest.raises(ValueError, match="require a 2D grid_shape"):
        crystal_map._require_regular_2d_grid()


@pytest.mark.parametrize(
    ("removed", "expected_pairs", "expected_sizes"),
    [
        (
            (3,),
            [(0, 1), (1, 2), (1, 4), (2, 4), (4, 6), (4, 7), (5, 6), (6, 7)],
            [7],
        ),
        ((3, 4), [(0, 1), (1, 2), (5, 6), (6, 7)], [3, 3]),
        ((1, 3, 4), [(5, 6), (6, 7)], [1, 1, 3]),
        ((0, 1, 2), [(3, 4), (3, 5), (3, 6), (4, 6), (4, 7), (5, 6), (6, 7)], [5]),
    ],
    ids=["one-hole", "missing-row", "missing-row-and-column-contact", "odd-row-origin"],
)
@pytest.mark.parametrize("method", ["select-points", "ang-import", "single-phase-ang-import"])
def test_masked_hex_graph_retains_only_observed_contacts(
    tmp_path: Path,
    removed: tuple[int, ...],
    expected_pairs: list[tuple[int, int]],
    expected_sizes: list[int],
    method: str,
) -> None:
    full = read_ang(_FIXTURE).crystal_map
    keep = ~np.isin(np.arange(len(full.orientations)), removed)
    observed = np.flatnonzero(keep)
    if method != "select-points":
        lines = _FIXTURE.read_text(encoding="utf-8").splitlines()
        headers = [line for line in lines if line.startswith("#")]
        if method == "ang-import":
            # With multiple declared phases, 0 does not identify a phase.
            headers += ["# Phase 2", "# MaterialName: Zirconium", "# Symmetry: 62"]
        rows = []
        for cell, line in enumerate(line for line in lines if not line.startswith("#")):
            columns = line.split()
            if method == "ang-import":
                columns[7] = "1" if keep[cell] else "0"
            elif not keep[cell]:
                columns[6] = "-1.000"
            columns[5] = str(60 + cell)
            rows.append(" ".join(columns))
        path = tmp_path / "masked.ang"
        path.write_text("\n".join(headers + rows) + "\n", encoding="utf-8")
        scan = read_ang(path)
        crystal_map = scan.crystal_map
        assert scan.header_metadata["GRID"] == "HexGrid"
        assert scan.manifest.metadata["dropped_unindexed_points"] == str(len(removed))
        if method == "ang-import":
            assert_array_equal(crystal_map.phase_ids, np.ones(len(observed), dtype=int))
        assert_array_equal(crystal_map.get_property("image_quality"), 60 + observed)
    else:
        crystal_map = full.select_points(keep)
        assert_array_equal(crystal_map.get_property("image_quality"), np.full(len(observed), 60))

    restored = from_json_contract(to_json_contract(crystal_map))
    assert isinstance(restored, CrystalMap)
    assert_array_equal(restored.coordinates, full.coordinates[keep])
    assert restored.provenance is not None
    assert restored.provenance == crystal_map.provenance
    assert restored.provenance.metadata["grid"] == "HexGrid"
    assert restored.provenance.metadata["ncols_odd"] == "3"
    drops = 0 if method == "select-points" else len(removed)
    assert restored.provenance.metadata["dropped_unindexed_points"] == str(drops)
    assert restored.grid_kind == "hexagonal"
    assert restored.grid_shape is None and restored.row_lengths is None
    assert restored.step_sizes == full.step_sizes

    graph = restored.neighbor_graph()
    assert graph.mode == "hexagonal_grid" and graph.connectivity == 6
    assert_array_equal(observed[graph.pairs], expected_pairs)
    assert_allclose(graph.distances, 1.0, atol=5e-10)
    segmentation = restored.segment_grains(max_misorientation_deg=7.0)
    assert sorted(segmentation.grain_sizes().values()) == expected_sizes
    if method == "ang-import":
        # Exercise a phase subset that actually drops an additional point.
        assert restored.phase_ids is not None
        phase_ids = restored.phase_ids.copy()
        phase_ids[-1] = 2
        phase_map = replace(restored, phase_ids=phase_ids).select_phase(1)
        phase_pairs = [pair for pair in expected_pairs if pair[1] != observed[-1]]
        assert phase_map.grid_kind == "hexagonal"
        assert_array_equal(observed[:-1][phase_map.neighbor_pairs()], phase_pairs)
    if 3 in removed and 4 in removed:
        second_shell = observed[restored.neighbor_graph(order=2).pairs]
        assert all((left < 3) == (right < 3) for left, right in second_shell)
        if 1 in removed:
            assert not np.any(second_shell < 3)


def test_masked_hex_requires_established_lattice_for_default_adjacency() -> None:
    full = read_ang(_FIXTURE).crystal_map
    partial = full.select_points(np.arange(len(full.orientations)) != 3)
    aligned = partial.coordinates.copy()
    aligned[3, 0] = 1.0  # On the pitch grid, but aligned with the even row.
    off_lattice = partial.coordinates.copy()
    off_lattice[3, 0] += 0.1
    for uncertain in (
        replace(partial, step_sizes=None),
        replace(partial, coordinates=aligned),
        replace(partial, coordinates=off_lattice),
    ):
        with pytest.raises(ValueError, match="requires distinct coordinates"):
            uncertain.neighbor_graph()
        assert uncertain.neighbor_graph(max_distance=1.0).mode == "coordinate_radius"
    with pytest.raises(ValueError, match="require a 2D grid_shape"):
        partial.property_map("image_quality")


def test_hex_kam_plot_uses_measured_coordinates() -> None:
    import matplotlib.pyplot as plt

    crystal_map = read_ang(_FIXTURE).crystal_map
    figure = plot_kam_map(crystal_map)
    try:
        axes = figure.axes[0]
        assert len(axes.collections) == 1
        assert_allclose(axes.collections[0].get_offsets(), crystal_map.coordinates)
    finally:
        plt.close(figure)
