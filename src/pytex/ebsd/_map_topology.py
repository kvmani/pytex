"""Map topology: neighbour pairs on square and hexagonal grids, and map validation.

Private support for :class:`pytex.ebsd.models.CrystalMap`. The pair builders
turn a regular square raster, a staggered hexagonal raster or a lattice with
holes into the undirected point pairs the neighbour graph is built from; the
validators are the named steps of ``CrystalMap.__post_init__``, each checking
one group of construction-time invariants. Moved out of ``models.py`` by the
quality program (Q3.1, Q4.3); behaviour is unchanged.
"""

from __future__ import annotations

from itertools import pairwise
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import csr_matrix, triu
from scipy.spatial import cKDTree

from pytex.core.conventions import FrameDomain
from pytex.core.frames import ReferenceFrame

if TYPE_CHECKING:
    from pytex.core.orientation import OrientationSet
    from pytex.ebsd.models import CrystalMapPhase


def _inferred_base_spacing(tree: cKDTree) -> float:
    """Smallest separation above the historical near-coincidence cutoff."""
    # Duplicate coordinates change the number of returned edges, but never
    # the smallest positive spacing. Avoid scanning all coincident rows.
    unique = np.unique(tree.data, axis=0)
    if len(unique) != tree.n:
        tree = cKDTree(unique)
    if tree.n > 1:
        # Only the second neighbour is needed for ordinary scans. Expand one
        # row at a time for near-coincident points to keep temporary storage linear.
        nearest = tree.query(tree.data, k=2)[1][:, 1]
        distances = np.linalg.norm(tree.data - tree.data[nearest], axis=1)
        for index in np.flatnonzero(distances <= 1e-12):
            count = 2
            while count < tree.n:
                count = min(count * 2, tree.n)
                neighbors = tree.query(tree.data[index], k=count)[1]
                offsets = tree.data[neighbors] - tree.data[index]
                candidates = np.linalg.norm(offsets, axis=1)
                valid = candidates[candidates > 1e-12]
                if valid.size:
                    distances[index] = valid.min()
                    break
        positive = distances[distances > 1e-12]
        if positive.size:
            return float(positive.min())
    raise ValueError("CrystalMap requires at least two distinct coordinates for graph workflows.")


def _forward_grid_offsets(*, connectivity: int, order: int) -> list[tuple[int, int]]:
    """Row and column steps to every neighbour within ``order``, each unordered pair once.

    A 4-connected neighbourhood is a diamond (city-block distance), an 8-connected one a square
    (chessboard distance). Only the forward half is kept: later rows, or the same row to the right.
    """

    if connectivity not in {4, 8}:
        raise ValueError("connectivity must be either 4 or 8.")
    if order <= 0:
        raise ValueError("order must be strictly positive.")
    offsets: list[tuple[int, int]] = []
    for drow in range(-order, order + 1):
        for dcol in range(-order, order + 1):
            if drow == 0 and dcol == 0:
                continue
            if connectivity == 4 and abs(drow) + abs(dcol) > order:
                continue
            if connectivity == 8 and max(abs(drow), abs(dcol)) > order:
                continue
            if drow < 0 or (drow == 0 and dcol <= 0):
                continue
            offsets.append((drow, dcol))
    return offsets


def _offset_pairs(grid: np.ndarray, drow: int, dcol: int) -> tuple[np.ndarray, np.ndarray]:
    """The flat indices of every grid point and of its neighbour ``(drow, dcol)`` away."""

    rows, cols = grid.shape
    row_from = slice(0, rows - drow)
    row_to = slice(drow, rows)
    if dcol >= 0:
        col_from = slice(0, cols - dcol)
        col_to = slice(dcol, cols)
    else:
        col_from = slice(-dcol, cols)
        col_to = slice(0, cols + dcol)
    return grid[row_from, col_from].reshape(-1), grid[row_to, col_to].reshape(-1)


def _vectorized_regular_grid_pairs(
    rows: int,
    cols: int,
    *,
    connectivity: int,
    order: int,
) -> np.ndarray:
    offsets = _forward_grid_offsets(connectivity=connectivity, order=order)
    grid = np.arange(rows * cols, dtype=np.int64).reshape(rows, cols)
    pair_blocks: list[np.ndarray] = []
    for drow, dcol in offsets:
        sources, targets = _offset_pairs(grid, drow, dcol)
        if sources.size == 0:
            continue
        pair_blocks.append(np.column_stack([sources, targets]))
    if not pair_blocks:
        return np.empty((0, 2), dtype=np.int64)
    pairs = np.concatenate(pair_blocks, axis=0)
    pairs = np.ascontiguousarray(pairs, dtype=np.int64)
    pairs.setflags(write=False)
    return pairs


def _vectorized_hexagonal_grid_pairs(
    coordinates: np.ndarray,
    row_lengths: tuple[int, ...],
    *,
    order: int,
) -> np.ndarray:
    """Unique pairs within ``order`` graph steps on a staggered hexagonal grid."""

    if order <= 0:
        raise ValueError("order must be strictly positive.")
    row_starts = np.concatenate(
        [np.array([0], dtype=np.int64), np.cumsum(row_lengths, dtype=np.int64)]
    )
    pair_blocks: list[np.ndarray] = []
    for row, length in enumerate(row_lengths):
        if length > 1:
            start = int(row_starts[row])
            left = np.arange(start, start + length - 1, dtype=np.int64)
            pair_blocks.append(np.column_stack([left, left + 1]))
    # Coordinates rounded at acquisition can break an exact half-step tie
    # by up to two units in the last place when subtracting row positions.
    coordinate_atol = 2.0 * float(np.spacing(np.max(np.abs(coordinates[:, 0]))))
    for row in range(len(row_lengths) - 1):
        upper = np.arange(row_starts[row], row_starts[row + 1], dtype=np.int64)
        lower = np.arange(row_starts[row + 1], row_starts[row + 2], dtype=np.int64)
        x_delta = np.abs(coordinates[upper, 0, None] - coordinates[lower, 0][None, :])
        # Ties between staggered neighbors depend on their separation. A
        # tolerance proportional to the stage origin can include a second shell.
        nearest_from_upper = np.isclose(
            x_delta, np.min(x_delta, axis=1, keepdims=True), rtol=1e-12, atol=coordinate_atol
        )
        nearest_from_lower = np.isclose(
            x_delta, np.min(x_delta, axis=0, keepdims=True), rtol=1e-12, atol=coordinate_atol
        )
        upper_positions, lower_positions = np.nonzero(nearest_from_upper | nearest_from_lower)
        cross_row_pairs = np.column_stack([upper[upper_positions], lower[lower_positions]])
        expected_cross_pairs = (
            2 * min(upper.size, lower.size)
            if upper.size != lower.size
            else max(2 * upper.size - 1, 1)
        )
        if cross_row_pairs.shape[0] != expected_cross_pairs:
            raise ValueError(
                "CrystalMap hexagonal coordinates do not form staggered adjacent rows "
                f"{row} and {row + 1}."
            )
        pair_blocks.append(cross_row_pairs)
    if not pair_blocks:
        return np.empty((0, 2), dtype=np.int64)
    first_shell = np.unique(np.concatenate(pair_blocks, axis=0), axis=0)
    return _pairs_within_graph_order(first_shell, int(coordinates.shape[0]), order=order)


def _lattice_cell_indices(
    coordinates: np.ndarray, step_sizes: tuple[float, ...], *, hexagonal: bool
) -> dict[tuple[int, int], int] | None:
    """Each point's integer lattice cell, or ``None`` if the points are not on one lattice.

    On a hexagonal grid the column is doubled, since adjacent rows are offset by half a column.
    Two points in one cell also mean there is no lattice.
    """

    with np.errstate(over="ignore", invalid="ignore"):
        positions = (coordinates - coordinates[0]) / step_sizes
        if hexagonal:
            positions[:, 0] *= 2.0  # Adjacent rows are offset by half a column.
    if not np.all(np.isfinite(positions)):
        return None
    cells = np.rint(positions)
    # Staggered ANG coordinates can be rounded independently of the pitch.
    # Tolerances are fractions of a cell, independent of the stage origin.
    cell_atol = 1e-3 if hexagonal else 1e-6
    if not np.allclose(positions, cells, rtol=0.0, atol=cell_atol):
        return None
    cell_indices = {(int(x), int(y)): index for index, (x, y) in enumerate(cells)}
    if len(cell_indices) != len(coordinates):
        return None
    return cell_indices


def _lattice_contact_offsets(
    cell_indices: dict[tuple[int, int], int], *, connectivity: int
) -> tuple[tuple[int, int], ...] | None:
    """The forward cell steps to a first-shell contact; ``None`` for a broken hexagonal parity."""

    offsets: tuple[tuple[int, int], ...] = ((1, 0), (0, 1))
    if connectivity == 6:
        if any((x + y) % 2 for x, y in cell_indices):
            return None
        offsets = ((2, 0), (-1, 1), (1, 1))
    elif connectivity == 8:
        offsets += ((1, 1), (-1, 1))
    return offsets


def _coordinate_lattice_pairs(
    coordinates: np.ndarray,
    step_sizes: tuple[float, ...],
    *,
    connectivity: int,
) -> np.ndarray | None:
    """First-shell contacts on an axis-aligned lattice with holes."""

    hexagonal = connectivity == 6
    cell_indices = _lattice_cell_indices(coordinates, step_sizes, hexagonal=hexagonal)
    if cell_indices is None:
        return None
    offsets = _lattice_contact_offsets(cell_indices, connectivity=connectivity)
    if offsets is None:
        return None
    pairs: list[tuple[int, int]] = []
    for (x, y), left in cell_indices.items():
        for dx, dy in offsets:
            right = cell_indices.get((x + dx, y + dy))
            if right is not None:
                pairs.append((min(left, right), max(left, right)))
    return np.asarray(sorted(pairs), dtype=np.int64).reshape(-1, 2)


def _pairs_within_graph_order(
    first_shell: np.ndarray, point_count: int, *, order: int
) -> np.ndarray:
    if order == 1 or not first_shell.size:
        pairs = np.ascontiguousarray(first_shell, dtype=np.int64)
        pairs.setflags(write=False)
        return pairs

    sources = np.concatenate([first_shell[:, 0], first_shell[:, 1]])
    targets = np.concatenate([first_shell[:, 1], first_shell[:, 0]])
    adjacency = csr_matrix(
        (np.ones(sources.size, dtype=np.int8), (sources, targets)),
        shape=(point_count, point_count),
    )
    frontier = adjacency.copy()
    reachable = adjacency.copy()
    for _ in range(1, order):
        frontier = frontier @ adjacency
        frontier.data[:] = 1
        frontier.setdiag(0)
        frontier.eliminate_zeros()
        reachable = reachable.maximum(frontier)
    upper_triangle = triu(reachable, k=1, format="coo")
    pairs = np.column_stack([upper_triangle.row, upper_triangle.col])
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    pairs = np.ascontiguousarray(pairs, dtype=np.int64)
    pairs.setflags(write=False)
    return pairs


def _validated_map_coordinates(
    coordinates: ArrayLike, point_count: int, map_frame: ReferenceFrame
) -> np.ndarray:
    """``(n, 2)`` or ``(n, 3)`` float coordinates, one per orientation.

    The map frame must belong to the map or specimen domain.
    """

    array = np.asarray(coordinates, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] not in (2, 3):
        raise ValueError("CrystalMap.coordinates must have shape (n, 2) or (n, 3).")
    if array.shape[0] != point_count:
        raise ValueError("CrystalMap coordinates and orientations must have matching lengths.")
    if map_frame.domain not in {FrameDomain.MAP, FrameDomain.SPECIMEN}:
        raise ValueError("CrystalMap.map_frame must belong to the map or specimen domain.")
    return array


def _check_map_phase_entries(
    phase_entries: tuple[CrystalMapPhase, ...], orientations: OrientationSet
) -> None:
    """Unique phase IDs and names sharing one crystal frame.

    A multiphase map attaches phases through its entries only, so its
    orientations must carry no phase or symmetry of their own.
    """

    if not phase_entries:
        return
    phase_ids_seen: set[int] = set()
    phase_names_seen: set[str] = set()
    for entry in phase_entries:
        if entry.phase_id in phase_ids_seen:
            raise ValueError("CrystalMap.phase_entries phase_id values must be unique.")
        if entry.name in phase_names_seen:
            raise ValueError("CrystalMap.phase_entries names must be unique.")
        if entry.crystal_frame != orientations.crystal_frame:
            raise ValueError("CrystalMap.phase_entries must share OrientationSet.crystal_frame.")
        phase_ids_seen.add(entry.phase_id)
        phase_names_seen.add(entry.name)
    if len(phase_entries) > 1 and (
        orientations.phase is not None or orientations.symmetry is not None
    ):
        raise ValueError(
            "Multiphase CrystalMap instances require OrientationSet.phase and "
            "OrientationSet.symmetry to be None so phase semantics remain attached "
            "explicitly through CrystalMap.phase_entries."
        )


def _resolved_map_phase_ids(
    phase_ids: ArrayLike | None,
    phase_entries: tuple[CrystalMapPhase, ...],
    point_count: int,
) -> np.ndarray | None:
    """Read-only per-point phase IDs, filled in for a single declared phase.

    Explicit IDs must be one non-negative declared ID per point. With no IDs, a
    single phase entry applies to every point; several entries need explicit IDs.
    """

    if phase_ids is None:
        if not phase_entries:
            return None
        if len(phase_entries) > 1:
            raise ValueError(
                "Multiphase CrystalMap instances require CrystalMap.phase_ids to be provided."
            )
        filled = np.full(point_count, phase_entries[0].phase_id, dtype=np.int64)
        filled.setflags(write=False)
        return filled
    array = np.asarray(phase_ids, dtype=np.int64)
    if array.shape != (point_count,):
        raise ValueError("CrystalMap.phase_ids must have one entry per orientation.")
    if np.any(array < 0):
        raise ValueError("CrystalMap.phase_ids must be non-negative.")
    if not phase_entries:
        raise ValueError("CrystalMap.phase_ids requires CrystalMap.phase_entries to be provided.")
    available_ids = {entry.phase_id for entry in phase_entries}
    if any(int(value) not in available_ids for value in np.unique(array)):
        raise ValueError("CrystalMap.phase_ids must refer only to declared phase_ids.")
    array = np.ascontiguousarray(array)
    array.setflags(write=False)
    return array


def _check_single_phase_agreement(
    phase_entries: tuple[CrystalMapPhase, ...], orientations: OrientationSet
) -> None:
    """The first phase entry's phase, when attached, is the orientations' phase."""

    if (
        orientations.phase is not None
        and phase_entries
        and phase_entries[0].phase is not None
        and orientations.phase != phase_entries[0].phase
    ):
        raise ValueError(
            "Single-phase CrystalMap.phase_entries[0].phase must match OrientationSet.phase."
        )


def _validated_grid_shape(
    grid_shape: tuple[int, ...] | None, coordinate_dims: int, point_count: int
) -> tuple[int, ...] | None:
    """A rectangular grid with one positive size per coordinate axis and one cell per point."""

    if grid_shape is None:
        return None
    shape = tuple(int(size) for size in grid_shape)
    if len(shape) != coordinate_dims:
        raise ValueError("CrystalMap.grid_shape must match the coordinate dimensionality.")
    if any(size <= 0 for size in shape):
        raise ValueError("CrystalMap.grid_shape entries must be strictly positive.")
    if int(np.prod(shape)) != point_count:
        raise ValueError("CrystalMap.grid_shape must contain exactly one cell per orientation.")
    return shape


def _validated_row_lengths(
    row_lengths: tuple[int, ...] | None, point_count: int
) -> tuple[int, ...] | None:
    """Positive hexagonal row lengths covering every point, adjacent rows within one point."""

    if row_lengths is None:
        return None
    lengths = tuple(int(length) for length in row_lengths)
    if not lengths or any(length <= 0 for length in lengths):
        raise ValueError("CrystalMap.row_lengths entries must be strictly positive.")
    if sum(lengths) != point_count:
        raise ValueError("CrystalMap.row_lengths must contain exactly one entry per orientation.")
    if any(abs(left - right) > 1 for left, right in pairwise(lengths)):
        raise ValueError(
            "Adjacent CrystalMap hexagonal row lengths may differ by at most one point."
        )
    return lengths


def _require_square_topology(
    grid_shape: tuple[int, ...] | None, lengths: tuple[int, ...] | None
) -> None:
    """A square grid is described by its rectangular shape, never by row lengths."""

    if grid_shape is None:
        raise ValueError("CrystalMap square topology requires grid_shape.")
    if lengths is not None:
        raise ValueError("CrystalMap square topology does not use row_lengths.")


def _require_hexagonal_topology(
    grid_shape: tuple[int, ...] | None,
    lengths: tuple[int, ...] | None,
    coordinates: np.ndarray,
) -> None:
    """A hexagonal grid is 2-D, described by row lengths whose rows the coordinates stagger."""

    if coordinates.shape[1] != 2:
        raise ValueError("CrystalMap hexagonal topology requires 2-D coordinates.")
    if grid_shape is not None:
        raise ValueError(
            "CrystalMap hexagonal topology uses row_lengths, not rectangular grid_shape."
        )
    if lengths is not None:
        _vectorized_hexagonal_grid_pairs(coordinates, lengths, order=1)


def _validated_map_topology(
    grid_kind: str | None,
    grid_shape: tuple[int, ...] | None,
    row_lengths: tuple[int, ...] | None,
    coordinates: np.ndarray,
    point_count: int,
) -> tuple[Literal["square", "hexagonal"] | None, tuple[int, ...] | None]:
    """The grid kind (square when a rectangular grid is given) and validated row lengths.

    A square grid needs ``grid_shape`` and no row lengths; a hexagonal grid is
    2-D and described by row lengths, whose neighbour structure is checked
    against the coordinates.
    """

    kind = grid_kind
    if kind is None and grid_shape is not None:
        kind = "square"
    if kind not in {None, "square", "hexagonal"}:
        raise ValueError("CrystalMap.grid_kind must be 'square', 'hexagonal', or None.")
    lengths = _validated_row_lengths(row_lengths, point_count)
    if kind == "square":
        _require_square_topology(grid_shape, lengths)
    elif kind == "hexagonal":
        _require_hexagonal_topology(grid_shape, lengths, coordinates)
    elif lengths is not None:
        raise ValueError("CrystalMap.row_lengths requires grid_kind='hexagonal'.")
    return cast(Literal["square", "hexagonal"] | None, kind), lengths


def _validated_step_sizes(step_sizes: tuple[float, ...], coordinate_dims: int) -> tuple[float, ...]:
    """One strictly positive float step per coordinate axis."""

    if len(step_sizes) != coordinate_dims:
        raise ValueError("CrystalMap.step_sizes must match the coordinate dimensionality.")
    steps = tuple(float(step) for step in step_sizes)
    if any(step <= 0.0 for step in steps):
        raise ValueError("CrystalMap.step_sizes entries must be strictly positive.")
    return steps
