"""Grain segmentation of a crystal map, with its boundary, grain and statistics views.

Private part of :mod:`pytex.ebsd.models`; import from there.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from pytex.core._orientation_kernels import (
    _operator_quaternions,
    _reduced_pair_disorientation_angles_from_quaternions,
)
from pytex.core.lattice import Phase
from pytex.core.orientation import Orientation, Rotation
from pytex.core.provenance import ProvenanceRecord
from pytex.core.quaternions import canonical_quaternions, quaternions_multiply
from pytex.core.symmetry import SymmetrySpec

if TYPE_CHECKING:
    pass
from pytex.ebsd._map_helpers import (
    _BOUNDARY_ANGLE_ROUNDOFF_DEG,
    _batched_branch_means,
    _connected_grain_labels,
    _symmetry_operators_or_identity,
)
from pytex.ebsd._map_values import (
    FittedEllipse,
    Grain,
    GrainBoundaryNetwork,
    GrainBoundarySegment,
    GrainGraph,
)

if TYPE_CHECKING:
    from pytex.ebsd._crystal_map import CrystalMap


def _merge_limit(until_stable: bool, max_iterations: int | None) -> int | None:
    """How many merges to make at most; None for no limit. One pass is one merge."""

    merge_limit = max_iterations
    if not until_stable:
        merge_limit = 1 if merge_limit is None else min(1, merge_limit)
    return merge_limit


def _best_neighbour(neighbours: dict[int, list[float]]) -> int:
    """The neighbour a small grain joins: most shared pairs, then lowest mean misorientation.

    A remaining tie goes to the lowest grain id.
    """

    most_contacts = max(entry[0] for entry in neighbours.values())
    candidate_labels = sorted(
        label for label, entry in neighbours.items() if entry[0] == most_contacts
    )
    if len(candidate_labels) > 1:
        mean_angles = np.array(
            [neighbours[label][1] / most_contacts for label in candidate_labels]
        )
        mean_angles = np.where(np.isfinite(mean_angles), mean_angles, np.inf)
        angle_cutoff = mean_angles.min() + _BOUNDARY_ANGLE_ROUNDOFF_DEG
        candidate_labels = [
            label
            for label, mean in zip(candidate_labels, mean_angles, strict=True)
            if mean <= angle_cutoff
        ]
    return candidate_labels[0]


def _fold_contacts(contacts: list[dict[int, list[float]]], source: int, target: int) -> None:
    """Move every contact of ``source`` onto ``target``, summing where both had one."""

    neighbours = contacts[source]
    target_contacts = contacts[target]
    del target_contacts[source]
    for label, (count, total) in neighbours.items():
        if label == target:
            continue
        other = contacts[label]
        del other[source]
        merged = target_contacts.get(label)
        if merged is None:
            merged = [count, total]
            target_contacts[label] = merged
        else:
            merged[0] += count
            merged[1] += total
        other[target] = merged
    contacts[source] = {}


def _absorb_small_grains(
    contacts: list[dict[int, list[float]]],
    sizes: np.ndarray,
    *,
    min_size: int,
    merge_limit: int | None,
) -> np.ndarray:
    """Merge grains below ``min_size`` into neighbours, smallest first; each grain's parent.

    ``contacts`` and ``sizes`` are updated in place. A grain that is still too small after
    absorbing another is queued again.
    """

    label_count = sizes.size
    parent = np.arange(label_count, dtype=np.int64)
    heap = [
        (int(sizes[label]), label)
        for label in range(label_count)
        if 0 < sizes[label] < min_size and contacts[label]
    ]
    heapq.heapify(heap)
    merges = 0
    while heap and (merge_limit is None or merges < merge_limit):
        size, source = heapq.heappop(heap)
        if parent[source] != source or size != sizes[source] or not contacts[source]:
            continue  # stale entry: absorbed, grown, or no longer adjacent
        target = _best_neighbour(contacts[source])
        _fold_contacts(contacts, source, target)
        parent[source] = target
        sizes[target] += sizes[source]
        sizes[source] = 0
        if sizes[target] < min_size:
            heapq.heappush(heap, (int(sizes[target]), target))
        merges += 1
    return parent


def _surviving_labels(parent: np.ndarray) -> np.ndarray:
    """Each label's final grain, following chains of absorptions (a -> b -> c)."""

    while True:
        hop = parent[parent]
        if np.array_equal(hop, parent):
            break
        parent = hop
    return parent


@dataclass(frozen=True, slots=True)
class GrainSegmentation:
    """A crystal map partitioned into grains, with the settings that produced it.

    Purpose
    -------
    The bridge from point-wise orientations to microstructural statistics:
    grain sizes, shapes, boundaries, averages, and the local-misorientation
    family (GROD, GOS, GAM) all derive from here.

    The segmentation parameters are stored, not just applied, so every
    derived metric inherits the same conventions and the result stays
    reproducible.

    Attributes
    ----------
    crystal_map : CrystalMap
        The map segmented; derived metrics query it directly.
    labels : np.ndarray
        One grain id per measurement point.
    grains : tuple of Grain
    max_misorientation_deg : float
        The grain-boundary criterion used. It determines whether subgrains
        are resolved as separate grains, so it must be reported with any
        grain-size result.
    connectivity : int
        ``4`` or ``8`` neighbourhood.
    symmetry_aware : bool
        Whether disorientation rather than raw rotation angle was used.
    provenance : ProvenanceRecord, optional
    """

    crystal_map: CrystalMap
    labels: np.ndarray
    grains: tuple[Grain, ...]
    max_misorientation_deg: float
    connectivity: int
    symmetry_aware: bool
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        labels = np.asarray(self.labels, dtype=np.int64)
        if labels.shape != (len(self.crystal_map.orientations),):
            raise ValueError(
                "GrainSegmentation.labels must have one entry per CrystalMap orientation."
            )
        if self.max_misorientation_deg < 0.0:
            raise ValueError("GrainSegmentation.max_misorientation_deg must be non-negative.")
        if self.connectivity not in {4, 6, 8}:
            raise ValueError("GrainSegmentation.connectivity must be 4, 6, or 8.")
        labels = np.ascontiguousarray(labels)
        labels.setflags(write=False)
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "grains", tuple(self.grains))

    @property
    def label_grid(self) -> np.ndarray:
        """Per-pixel grain labels reshaped to the map grid.

        Rectangular maps return their native shape. Complete hexagonal maps return a
        padded ``(n_rows, max_row_length)`` array with ``-1`` in positions that
        are not measurement points. The non-negative values are grain ids.
        """

        if self.crystal_map.row_lengths is not None:
            labels = np.full(
                (len(self.crystal_map.row_lengths), max(self.crystal_map.row_lengths)),
                -1,
                dtype=np.int64,
            )
            offset = 0
            for row, length in enumerate(self.crystal_map.row_lengths):
                labels[row, :length] = self.labels[offset : offset + length]
                offset += length
        else:
            rows, cols = self.crystal_map._require_regular_2d_grid()
            labels = self.labels.reshape((rows, cols))
        labels = np.ascontiguousarray(labels)
        labels.setflags(write=False)
        return labels

    def reference_orientation(self, grain: Grain) -> Orientation:
        """The orientation of a grain's representative measurement point.

        This is the *measured* orientation at the point the segmentation chose
        as representative, with the point's phase symmetry and phase when
        declared. GROD is measured against this reference. For the averaged
        quantity use :meth:`grain_mean_orientation`.
        """

        index = grain.reference_orientation_index
        orientation = self.crystal_map.orientations[index]
        if self.crystal_map.phase_entries:
            entry = self.crystal_map.phase_entry_for_index(index)
            if entry is not None:
                return replace(orientation, symmetry=entry.symmetry, phase=entry.phase)
        return orientation

    def grod_map_deg(self) -> np.ndarray:
        """Grain Reference Orientation Deviation map, in degrees.

        Purpose
        -------
        Per pixel, the misorientation between that point and its own grain's
        reference orientation. GROD reveals intragranular orientation gradients
        — the signature of stored plastic strain, subgrain structure, and
        recovery — which a grain-average number hides.

        Returns
        -------
        np.ndarray
            Degrees, read-only. Rectangular maps return ``(rows, cols)``;
            hexagonal and unstructured maps return one value per point.
            Uses each grain's phase symmetry when the segmentation is
            symmetry-aware and plain rotation angles otherwise.

        See Also
        --------
        gos_map_deg : One number per grain instead of per pixel.
        kernel_average_misorientation_deg : Local (neighbour) rather than
            grain-referenced deviation.
        """

        point_count = len(self.crystal_map.orientations)
        # Per-point reference-orientation index: each point takes its grain's
        # representative orientation. Vectorised over all points at once.
        reference_index = np.empty(point_count, dtype=np.int64)
        for grain in self.grains:
            reference_index[grain.member_indices] = grain.reference_orientation_index
        reference_pairs = np.column_stack((np.arange(point_count), reference_index))
        deviations = np.rad2deg(
            self.crystal_map._pair_misorientation_rad(
                reference_pairs, symmetry_aware=self.symmetry_aware
            )
        )
        if self.crystal_map.grid_shape is not None:
            rows, cols = self.crystal_map._require_regular_2d_grid()
            deviations = deviations.reshape((rows, cols))
        deviations = np.ascontiguousarray(deviations)
        deviations.setflags(write=False)
        return deviations

    def grain_mean_orientation(self, grain: Grain) -> Orientation:
        """Mean orientation using the grain phase and segmentation symmetry setting.

        Uses quaternion eigenvector averaging with per-member symmetry-branch
        selection; see :meth:`~pytex.core.orientation.OrientationSet.mean_orientation`.
        """

        return self.crystal_map._same_phase_members(
            grain.member_indices, symmetry_aware=self.symmetry_aware
        )._mean_orientation_from(self._reference_position(grain))

    @staticmethod
    def _reference_position(grain: Grain) -> int:
        # Start the mean at the grain's medoid reference, not at its first
        # (raster-order) member: a stray boundary pixel listed first can steer
        # the branch iteration to a different fixed point, which made the mean
        # and GOS depend on scan order.
        positions = np.flatnonzero(grain.member_indices == grain.reference_orientation_index)
        return int(positions[0]) if positions.size else 0

    def grain_mean_orientations(self) -> dict[int, Orientation]:
        """Mean orientation of every grain, keyed by grain id.

        Equal to :meth:`grain_mean_orientation` for each grain, evaluated for
        all grains of a phase in one batched iteration rather than one Python
        call per grain.
        """

        means, contexts, _ = self._batched_grain_means()
        orientations = self.crystal_map.orientations
        canonical = canonical_quaternions(means)
        return {
            grain.grain_id: Orientation(
                rotation=Rotation(quaternion=canonical[grain.grain_id]),
                crystal_frame=orientations.crystal_frame,
                specimen_frame=orientations.specimen_frame,
                symmetry=contexts[grain.grain_id][0],
                phase=contexts[grain.grain_id][1],
                provenance=orientations.provenance,
            )
            for grain in self.grains
        }

    def _grain_symmetry_contexts(
        self,
    ) -> tuple[list[tuple[SymmetrySpec | None, Phase | None]], np.ndarray]:
        """Per grain, the (symmetry, phase) its statistics use, and a group key.

        Mirrors :meth:`CrystalMap._same_phase_members`: no symmetry when the
        segmentation is not symmetry-aware, else the phase entry of the grain's
        first member, else the map's own symmetry and phase.
        """

        crystal_map = self.crystal_map
        orientations = crystal_map.orientations
        first = np.array([grain.member_indices[0] for grain in self.grains], dtype=np.int64)
        keys = np.zeros(first.size, dtype=np.int64)
        if not self.symmetry_aware:
            return [(None, None)] * first.size, keys
        default = (orientations.symmetry, orientations.phase)
        phase_ids = crystal_map.phase_id_array
        if not crystal_map.phase_entries or phase_ids is None:
            return [default] * first.size, keys
        lookup = crystal_map._phase_entry_by_id()
        keys = np.asarray(phase_ids[first], dtype=np.int64)
        by_key: dict[int, tuple[SymmetrySpec | None, Phase | None]] = {}
        for key in np.unique(keys).tolist():
            entry = lookup.get(int(key))
            by_key[int(key)] = default if entry is None else (entry.symmetry, entry.phase)
        return [by_key[int(key)] for key in keys.tolist()], keys

    def _batched_grain_means(
        self,
    ) -> tuple[np.ndarray, list[tuple[SymmetrySpec | None, Phase | None]], np.ndarray]:
        """Raw mean quaternion per grain, each grain's context, and the group keys."""

        contexts, keys = self._grain_symmetry_contexts()
        quaternions = np.asarray(self.crystal_map.orientations.quaternions, dtype=np.float64)
        grain_count = len(self.grains)
        means = np.zeros((grain_count, 4), dtype=np.float64)
        if grain_count == 0:
            return means, contexts, keys
        sizes = np.array([grain.size for grain in self.grains], dtype=np.int64)
        members = np.concatenate([grain.member_indices for grain in self.grains])
        owners = np.repeat(np.arange(grain_count, dtype=np.int64), sizes)
        # Start each grain at its medoid reference, as grain_mean_orientation
        # does; a reference outside the grain falls back to its first member.
        references = np.array(
            [grain.reference_orientation_index for grain in self.grains], dtype=np.int64
        )
        inside = self.labels[references] == np.arange(grain_count)
        first = np.array([grain.member_indices[0] for grain in self.grains], dtype=np.int64)
        starts = quaternions[np.where(inside, references, first)]
        for key in np.unique(keys).tolist():
            chosen = np.flatnonzero(keys == key)
            local = np.full(grain_count, -1, dtype=np.int64)
            local[chosen] = np.arange(chosen.size)
            in_group = local[owners] >= 0
            symmetry = contexts[int(chosen[0])][0]
            means[chosen] = _batched_branch_means(
                quaternions,
                members[in_group],
                local[owners[in_group]],
                chosen.size,
                starts[chosen],
                _operator_quaternions(_symmetry_operators_or_identity(symmetry)),
            )
        return means, contexts, keys

    def grain_orientation_spread_deg(self) -> dict[int, float]:
        """Grain Orientation Spread (GOS): mean deviation of members from the grain mean.

        A member's deviation is its disorientation from the grain mean under the
        grain's phase symmetry, or the plain rotation angle when the
        segmentation is not symmetry-aware. All grains are evaluated in one
        batched pass.
        """

        if not self.grains:
            return {}
        means, contexts, keys = self._batched_grain_means()
        quaternions = np.asarray(self.crystal_map.orientations.quaternions, dtype=np.float64)
        sizes = np.array([grain.size for grain in self.grains], dtype=np.int64)
        members = np.concatenate([grain.member_indices for grain in self.grains])
        owners = np.repeat(np.arange(len(self.grains), dtype=np.int64), sizes)
        relative = quaternions_multiply(
            quaternions[members] * np.array([1.0, -1.0, -1.0, -1.0]),
            canonical_quaternions(means)[owners],
        )
        deviations = np.empty(members.size, dtype=np.float64)
        for key in np.unique(keys).tolist():
            in_group = keys[owners] == key
            symmetry = contexts[int(np.flatnonzero(keys == key)[0])][0]
            operators = _symmetry_operators_or_identity(symmetry)
            deviations[in_group] = _reduced_pair_disorientation_angles_from_quaternions(
                relative[in_group], operators, operators
            )
        totals = np.bincount(owners, weights=np.rad2deg(deviations), minlength=len(self.grains))
        return {
            grain.grain_id: float(totals[grain.grain_id] / grain.size) for grain in self.grains
        }

    def _broadcast_grain_values_to_points(self, values: dict[int, float]) -> np.ndarray:
        per_point = np.zeros(len(self.crystal_map.orientations), dtype=np.float64)
        for grain in self.grains:
            per_point[grain.member_indices] = values[grain.grain_id]
        return per_point

    def _reshape_to_grid_if_regular(self, per_point: np.ndarray) -> np.ndarray:
        if self.crystal_map.grid_shape is not None and len(self.crystal_map.grid_shape) == 2:
            rows, cols = self.crystal_map._require_regular_2d_grid()
            per_point = per_point.reshape((rows, cols))
        per_point = np.ascontiguousarray(per_point)
        per_point.setflags(write=False)
        return per_point

    def gos_map_deg(self) -> np.ndarray:
        """Grain Orientation Spread broadcast to every pixel of its grain.

        Each pixel carries its grain's GOS value, so the map shows which grains
        are deformed rather than where within a grain the deformation sits.
        Returned as a grid for a regular 2-D map and per point otherwise.
        """

        return self._reshape_to_grid_if_regular(
            self._broadcast_grain_values_to_points(self.grain_orientation_spread_deg())
        )

    def grain_average_misorientation_deg(
        self, *, undefined_as_nan: bool = True
    ) -> dict[int, float]:
        """Mean of the defined intragranular KAM values per grain, in degrees.

        Each member with an admissible neighbour in the same grain and phase
        contributes one local mean, including a defined zero. A grain with no
        defined local values returns NaN. Set ``undefined_as_nan=False`` to
        reproduce the historical mean with unsupported members counted as zero.
        """

        kam = np.asarray(
            self.crystal_map.kernel_average_misorientation_deg(
                symmetry_aware=self.symmetry_aware,
                connectivity=self.connectivity,
                segmentation=self,
                undefined_as_nan=undefined_as_nan,
            ),
            dtype=np.float64,
        ).ravel()
        gam: dict[int, float] = {}
        for grain in self.grains:
            local_values = kam[grain.member_indices]
            if undefined_as_nan:
                local_values = local_values[np.isfinite(local_values)]
            gam[grain.grain_id] = (
                float(np.mean(local_values)) if local_values.size else float("nan")
            )
        return gam

    def gam_map_deg(self, *, undefined_as_nan: bool = True) -> np.ndarray:
        """Broadcast each grain's GAM in degrees to all of its members.

        An unsupported point in a partially defined grain carries the grain's
        value. All members of an entirely unsupported grain carry NaN by
        default. Set ``undefined_as_nan=False`` for the historical zero-filled
        calculation. Returned as a grid for a regular 2-D map and per point
        otherwise.
        """

        return self._reshape_to_grid_if_regular(
            self._broadcast_grain_values_to_points(
                self.grain_average_misorientation_deg(undefined_as_nan=undefined_as_nan)
            )
        )

    def grain_equivalent_diameters(self) -> dict[int, float]:
        """Equivalent circular diameter per grain from member pixel area."""

        if self.crystal_map.step_sizes is None or len(self.crystal_map.step_sizes) != 2:
            raise ValueError(
                "grain_equivalent_diameters requires a CrystalMap with 2-D step_sizes."
            )
        dx, dy = self.crystal_map.step_sizes
        pixel_area = float(dx) * float(dy)
        return {
            grain.grain_id: float(2.0 * np.sqrt(grain.size * pixel_area / np.pi))
            for grain in self.grains
        }

    def grain_sizes(self) -> dict[int, int]:
        """Member pixel count of every grain, keyed by grain id."""

        return {grain.grain_id: grain.size for grain in self.grains}

    def _fitted_ellipse(self, grain: Grain) -> FittedEllipse:
        coordinates = self.crystal_map.coordinates[grain.member_indices, :2]
        centroid = np.mean(coordinates, axis=0)
        if grain.size < 2:
            return FittedEllipse(
                grain_id=grain.grain_id,
                centroid=centroid,
                semi_axes=(0.0, 0.0),
                angle_deg=0.0,
                aspect_ratio=1.0,
            )
        covariance = np.cov(coordinates, rowvar=False, bias=True)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        # eigh returns ascending eigenvalues; take the major axis last.
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = np.clip(eigenvalues[order], 0.0, None)
        major_vector = eigenvectors[:, order[0]]
        semi_major = float(2.0 * np.sqrt(eigenvalues[0]))
        semi_minor = float(2.0 * np.sqrt(eigenvalues[1]))
        angle = float(np.degrees(np.arctan2(major_vector[1], major_vector[0])) % 180.0)
        aspect_ratio = (
            float(np.sqrt(eigenvalues[0] / eigenvalues[1]))
            if eigenvalues[1] > 1e-12
            else float("inf")
        )
        return FittedEllipse(
            grain_id=grain.grain_id,
            centroid=centroid,
            semi_axes=(semi_major, semi_minor),
            angle_deg=angle,
            aspect_ratio=aspect_ratio,
        )

    def grain_fitted_ellipse(self, grain: Grain) -> FittedEllipse:
        """Best-fit ellipse of one grain's member-pixel cloud.

        Fitted from the eigen-decomposition of the pixel-coordinate covariance,
        with semi-axes set to twice the eigenvalue square roots. This is the
        standard second-moment shape descriptor: it captures elongation and
        alignment, and it is not a boundary fit, so a concave grain is still
        described by a convex ellipse.
        """

        return self._fitted_ellipse(grain)

    def grain_fitted_ellipses(self) -> dict[int, FittedEllipse]:
        """Best-fit ellipse of every grain, keyed by grain id."""

        return {grain.grain_id: self._fitted_ellipse(grain) for grain in self.grains}

    def grain_aspect_ratios(self) -> dict[int, float]:
        """Major-to-minor axis ratio of every grain's fitted ellipse.

        The elongation measure behind grain-morphology statistics for rolled and
        drawn material. Degenerate (single-line) grains report infinity.
        """

        return {grain.grain_id: self._fitted_ellipse(grain).aspect_ratio for grain in self.grains}

    def grain_shape_orientations_deg(self) -> dict[int, float]:
        """Angle of each grain's major axis, in degrees within ``[0, 180)``.

        Measured from the map x-axis. Together with
        :meth:`grain_aspect_ratios` this gives the morphological-texture
        counterpart of crystallographic texture.
        """

        return {grain.grain_id: self._fitted_ellipse(grain).angle_deg for grain in self.grains}

    def _grid_step_sizes(self) -> tuple[float, float]:
        if self.crystal_map.step_sizes is not None and len(self.crystal_map.step_sizes) == 2:
            return float(self.crystal_map.step_sizes[0]), float(self.crystal_map.step_sizes[1])
        coordinates = self.crystal_map.coordinates
        x_values = np.unique(coordinates[:, 0])
        y_values = np.unique(coordinates[:, 1])
        dx = float(np.min(np.diff(x_values))) if x_values.size > 1 else 1.0
        dy = float(np.min(np.diff(y_values))) if y_values.size > 1 else 1.0
        return dx, dy

    def grain_perimeters(self) -> dict[int, float]:
        """True staircase perimeter of each grain on a regular 2-D grid.

        Sums the lengths of the pixel faces on each grain's boundary, including
        faces on the map edge. Horizontal (column) neighbours share a vertical
        face of length ``dy``; vertical (row) neighbours share a face of length
        ``dx``; step sizes are honoured for rectangular grids.
        """

        if self.crystal_map.grid_kind == "hexagonal":
            raise ValueError(
                "grain_perimeters is currently defined only for rectangular pixel faces; "
                "hexagonal center sampling requires a declared cell-boundary model."
            )
        label_grid = self.label_grid
        rows, cols = label_grid.shape
        dx, dy = self._grid_step_sizes()
        # A face is a boundary when the neighbour is off-grid or a different
        # grain. Map-edge faces default to True; interior faces compare shifted
        # label slices. Column neighbours give dy faces, row neighbours dx faces.
        left_boundary = np.ones((rows, cols), dtype=bool)
        left_boundary[:, 1:] = label_grid[:, 1:] != label_grid[:, :-1]
        right_boundary = np.ones((rows, cols), dtype=bool)
        right_boundary[:, :-1] = label_grid[:, :-1] != label_grid[:, 1:]
        up_boundary = np.ones((rows, cols), dtype=bool)
        up_boundary[1:, :] = label_grid[1:, :] != label_grid[:-1, :]
        down_boundary = np.ones((rows, cols), dtype=bool)
        down_boundary[:-1, :] = label_grid[:-1, :] != label_grid[1:, :]
        per_cell = dy * (left_boundary.astype(np.float64) + right_boundary) + dx * (
            up_boundary.astype(np.float64) + down_boundary
        )
        grain_count = len(self.grains)
        totals = np.bincount(label_grid.ravel(), weights=per_cell.ravel(), minlength=grain_count)
        return {grain.grain_id: float(totals[grain.grain_id]) for grain in self.grains}

    def grain_areas(self) -> dict[int, float]:
        """Area of each grain (member pixel count times the pixel area)."""

        dx, dy = self._grid_step_sizes()
        pixel_area = dx * dy
        return {grain.grain_id: grain.size * pixel_area for grain in self.grains}

    def grain_shape_factors(self) -> dict[int, float]:
        """Shape factor ``P / (2 sqrt(pi A))`` (1 for a circle, larger otherwise)."""

        perimeters = self.grain_perimeters()
        areas = self.grain_areas()
        return {
            grain_id: float(perimeters[grain_id] / (2.0 * np.sqrt(np.pi * areas[grain_id])))
            for grain_id in perimeters
        }

    def grain_bounding_boxes(self) -> dict[int, tuple[float, float]]:
        """Axis-aligned (width, height) of each grain's member-pixel extent."""

        boxes: dict[int, tuple[float, float]] = {}
        for grain in self.grains:
            coordinates = self.crystal_map.coordinates[grain.member_indices, :2]
            extent = np.ptp(coordinates, axis=0)
            boxes[grain.grain_id] = (float(extent[0]), float(extent[1]))
        return boxes

    def boundary_network(
        self,
        *,
        min_misorientation_deg: float = 0.0,
        high_angle_threshold_deg: float = 15.0,
    ) -> GrainBoundaryNetwork:
        """Build the grain-boundary segment network of this segmentation.

        Purpose
        -------
        Extract neighbour contacts that straddle two grains, with their
        misorientations, lengths, and midpoints for boundary-character
        statistics, CSL classification, and boundary plotting. A symmetry-aware
        segmentation uses each contact's own phase symmetry. On a
        rectangular grid, shared faces are measured along the interface.
        That includes partially observed rectangular lattices. Hexagonal,
        diagonal and radius-based contacts use centre separation.

        Parameters
        ----------
        min_misorientation_deg : float
            Discard segments below this misorientation, with a 1e-10 degree
            allowance for round-off. Use it to suppress the indexing noise floor.
        high_angle_threshold_deg : float
            The threshold the resulting network uses to classify segments;
            15 degrees by convention.

        Returns
        -------
        GrainBoundaryNetwork
            Segments only between points of the same phase; interphase
            interfaces are not boundary segments in this model.
        """

        if min_misorientation_deg < 0.0:
            raise ValueError("min_misorientation_deg must be non-negative.")
        segments: list[GrainBoundarySegment] = []
        neighbor_graph = self.crystal_map.neighbor_graph(connectivity=self.connectivity)
        neighbor_pairs = neighbor_graph.pairs
        neighbor_pairs = neighbor_pairs[self.crystal_map._same_phase_pair_mask(neighbor_pairs)]
        # Keep only pairs that straddle a grain boundary, then compute their
        # misorientations and geometry vectorised in one shot.
        labels = self.labels
        boundary_mask = labels[neighbor_pairs[:, 0]] != labels[neighbor_pairs[:, 1]]
        boundary_pairs = neighbor_pairs[boundary_mask]
        if boundary_pairs.size:
            misorientation_deg = np.rad2deg(
                self.crystal_map._pair_misorientation_rad(
                    boundary_pairs, symmetry_aware=self.symmetry_aware
                )
            )
            coordinates = self.crystal_map.coordinates
            left_coordinates = coordinates[boundary_pairs[:, 0]]
            right_coordinates = coordinates[boundary_pairs[:, 1]]
            lengths = self._boundary_face_lengths(
                boundary_pairs, left_coordinates, right_coordinates, neighbor_graph.mode
            )
            midpoints = 0.5 * (left_coordinates + right_coordinates)
            keep = misorientation_deg >= min_misorientation_deg - _BOUNDARY_ANGLE_ROUNDOFF_DEG
            for position in np.flatnonzero(keep):
                left_index = int(boundary_pairs[position, 0])
                right_index = int(boundary_pairs[position, 1])
                segments.append(
                    GrainBoundarySegment(
                        left_index=left_index,
                        right_index=right_index,
                        left_grain_id=int(labels[left_index]),
                        right_grain_id=int(labels[right_index]),
                        misorientation_deg=float(misorientation_deg[position]),
                        length=float(lengths[position]),
                        midpoint=midpoints[position],
                        provenance=self.provenance,
                    )
                )
        return GrainBoundaryNetwork(
            segmentation=self,
            segments=tuple(segments),
            min_misorientation_deg=min_misorientation_deg,
            high_angle_threshold_deg=high_angle_threshold_deg,
            provenance=self.provenance,
        )

    def _boundary_face_lengths(
        self,
        pairs: np.ndarray,
        left_coordinates: np.ndarray,
        right_coordinates: np.ndarray,
        mode: str,
    ) -> np.ndarray:
        """Length of the cell face each neighbour pair shares.

        On a rectangular grid a row neighbour shares a face of length ``dy`` and
        a column neighbour one of length ``dx``. A diagonal (8-connectivity)
        neighbour touches only at a corner, so it contributes no length: it
        still records the adjacency and its misorientation, but counting the
        centre distance as a face once made a straight boundary about 3.5 times
        too long. On a staggered hexagonal grid with column step ``dx`` and row
        step ``dy`` the Voronoi cell faces are ``(dy^2 - dx^2/4) / dy`` for a
        same-row neighbour and ``(dx/2) sqrt(1 + dx^2 / (4 dy^2))`` for an
        adjacent-row one; both reduce to the hexagon side ``dx / sqrt(3)`` on a
        regular grid. Unstructured maps have no cell model, and keep the centre
        distance as a proxy.
        """

        deltas = np.abs(left_coordinates - right_coordinates)
        lengths: np.ndarray = np.asarray(
            np.linalg.norm(left_coordinates - right_coordinates, axis=1), dtype=np.float64
        )
        grid_shape = self.crystal_map.grid_shape
        rectangular = (grid_shape is not None and len(grid_shape) == 2) or (
            mode == "coordinate_lattice"
        )
        if rectangular and self.crystal_map.grid_kind != "hexagonal":
            dx, dy = self._grid_step_sizes()
            if grid_shape is not None and len(grid_shape) == 2:
                left_rows, left_cols = np.divmod(pairs[:, 0], grid_shape[1])
                right_rows, right_cols = np.divmod(pairs[:, 1], grid_shape[1])
                same_row = (left_rows == right_rows) & (np.abs(left_cols - right_cols) == 1)
                same_col = (left_cols == right_cols) & (np.abs(left_rows - right_rows) == 1)
            else:
                same_row = (deltas[:, 1] < dy / 2) & (np.abs(deltas[:, 0] - dx) < dx / 2)
                same_col = (deltas[:, 0] < dx / 2) & (np.abs(deltas[:, 1] - dy) < dy / 2)
            lengths = np.zeros(pairs.shape[0], dtype=np.float64)
            lengths[same_row] = dy
            lengths[same_col] = dx
        elif mode == "hexagonal_grid":
            dx, dy = self._grid_step_sizes()
            same_row = deltas[:, 1] < dy / 2
            adjacent_row = ~same_row & (np.abs(deltas[:, 1] - dy) < dy / 2)
            lengths = np.zeros(pairs.shape[0], dtype=np.float64)
            lengths[same_row] = max((dy * dy - dx * dx / 4.0) / dy, 0.0)
            lengths[adjacent_row] = 0.5 * dx * np.sqrt(1.0 + dx * dx / (4.0 * dy * dy))
        return lengths

    def grain_graph(
        self,
        *,
        min_misorientation_deg: float = 0.0,
        high_angle_threshold_deg: float = 15.0,
    ) -> GrainGraph:
        """The grain-adjacency graph of this segmentation.

        Convenience for ``boundary_network(...).grain_graph()``; see
        :meth:`GrainBoundaryNetwork.grain_graph`.
        """

        return self.boundary_network(
            min_misorientation_deg=min_misorientation_deg,
            high_angle_threshold_deg=high_angle_threshold_deg,
        ).grain_graph()

    def majority_smoothed(
        self,
        *,
        iterations: int = 1,
        min_neighbor_votes: int = 3,
    ) -> GrainSegmentation:
        """Reassign isolated points to the label most of their neighbours carry.

        Purpose
        -------
        Clean up salt-and-pepper labelling left by mis-indexed points. A point
        changes label when the most frequent label among its same-phase
        neighbours differs from its own and has at least ``min_neighbor_votes``
        votes. Thin features can split if their connecting pixels change label.

        Parameters
        ----------
        iterations : int
            Number of smoothing sweeps. Each sweep uses the labels from the end
            of the previous one, so the operation is deterministic.
        min_neighbor_votes : int
            Votes required to overrule a point's own label. Raising it makes the
            filter more conservative.

        Returns
        -------
        GrainSegmentation
            A new segmentation on the same map. Each connected component of
            the final same-phase labels becomes a separate grain. Requires a
            regular 2-D grid.
        """

        if iterations <= 0:
            raise ValueError("iterations must be strictly positive.")
        if min_neighbor_votes <= 0:
            raise ValueError("min_neighbor_votes must be strictly positive.")
        self.crystal_map._require_regular_2d_grid()
        labels = np.array(self.labels, copy=True)
        neighbor_pairs = self.crystal_map.neighbor_pairs(connectivity=self.connectivity)
        neighbor_pairs = neighbor_pairs[self.crystal_map._same_phase_pair_mask(neighbor_pairs)]
        # Every neighbour pair votes in both directions. The vote for point i
        # is the most frequent label among its neighbours, the lowest label
        # winning a tie; counting (point, label) keys once and sorting them by
        # (point, -count, label) evaluates that rule for the whole map at once.
        voters = np.concatenate([neighbor_pairs[:, 0], neighbor_pairs[:, 1]])
        voted = np.concatenate([neighbor_pairs[:, 1], neighbor_pairs[:, 0]])
        label_span = int(labels.max()) + 1 if labels.size else 1
        for _ in range(iterations):
            if voters.size == 0:
                break
            keys, counts = np.unique(voters * label_span + labels[voted], return_counts=True)
            points, candidates = np.divmod(keys, label_span)
            order = np.lexsort((candidates, -counts, points))
            first = order[np.r_[True, points[order][1:] != points[order][:-1]]]
            winners, best_labels, best_counts = points[first], candidates[first], counts[first]
            change = (best_counts >= min_neighbor_votes) & (best_labels != labels[winners])
            updated = labels.copy()
            updated[winners[change]] = best_labels[change]
            labels = updated
        same_label = labels[neighbor_pairs[:, 0]] == labels[neighbor_pairs[:, 1]]
        component_labels = _connected_grain_labels(
            len(labels), neighbor_pairs[same_label], source_labels=labels
        )
        return self.crystal_map._segmentation_from_labels(
            component_labels,
            max_misorientation_deg=self.max_misorientation_deg,
            symmetry_aware=self.symmetry_aware,
            connectivity=self.connectivity,
        )

    def merge_small_grains(
        self,
        *,
        min_size: int,
        until_stable: bool = True,
        max_iterations: int | None = None,
    ) -> GrainSegmentation:
        """Absorb grains below a size threshold into their best neighbour.

        Purpose
        -------
        Remove sub-resolution "grains" that are really indexing noise, so that
        grain-size statistics are not dominated by single-pixel artefacts.

        Method
        ------
        Select the smallest grain below ``min_size`` with a same-phase
        neighbour, breaking size ties by grain id. Merge it into the
        same-phase neighbour with the most shared neighbour pairs. Break
        target ties by lower mean misorientation, using the phase symmetry
        if the segmentation is symmetry-aware. For means within 1e-10 degrees
        of the minimum, use the lowest grain id. Grains without an eligible
        neighbour remain in the segmentation.

        Parameters
        ----------
        min_size : int
            Consider grains with fewer than this many member pixels.
        until_stable : bool
            Repeat until no eligible small grain remains (default). ``False``
            performs at most one merge.
        max_iterations : int, optional
            Hard cap on successful merges.

        Returns
        -------
        GrainSegmentation
            A new segmentation with the surviving grains relabelled.
        """

        if min_size <= 0:
            raise ValueError("min_size must be strictly positive.")
        if min_size <= 1:
            return self
        # The merge decisions read only grain sizes, grain contacts and pair
        # misorientations, never a grain's reference orientation, so the loop
        # runs on an incremental grain-contact table and the segmentation (with
        # its per-grain medoids) is built once at the end. Grain ids are kept as
        # the original label values throughout: relabelling is monotone, so
        # every "lowest grain id" tie-break resolves exactly as it would after
        # renumbering. Rebuilding the whole segmentation after every merge made
        # this quadratic in the number of small grains.
        labels = np.asarray(self.labels, dtype=np.int64)
        label_count = int(labels.max()) + 1 if labels.size else 0
        merge_limit = _merge_limit(until_stable, max_iterations)
        if merge_limit is not None and merge_limit <= 0:
            return self._rebuilt_from_labels(labels)
        sizes = np.bincount(labels, minlength=label_count).astype(np.int64)
        if not np.any((sizes > 0) & (sizes < min_size)):
            return self._rebuilt_from_labels(labels)

        parent = _absorb_small_grains(
            self._grain_contacts(labels, label_count),
            sizes,
            min_size=min_size,
            merge_limit=merge_limit,
        )
        return self._rebuilt_from_labels(_surviving_labels(parent)[labels])

    def _grain_contacts(
        self, labels: np.ndarray, label_count: int
    ) -> list[dict[int, list[float]]]:
        """For each grain, its neighbours: ``[shared neighbour pairs, summed misorientation]``.

        The misorientation is in degrees, over same-phase neighbour pairs. Each grain pair has
        one shared record, reachable from either side.
        """

        neighbor_pairs = self.crystal_map.neighbor_pairs(connectivity=self.connectivity)
        neighbor_pairs = neighbor_pairs[self.crystal_map._same_phase_pair_mask(neighbor_pairs)]
        pair_labels = labels[neighbor_pairs]
        crossing = pair_labels[:, 0] != pair_labels[:, 1]
        crossing_pairs = neighbor_pairs[crossing]
        crossing_labels = pair_labels[crossing]
        angles_deg = np.rad2deg(
            self.crystal_map._pair_misorientation_rad(
                crossing_pairs, symmetry_aware=self.symmetry_aware
            )
        )
        contacts: list[dict[int, list[float]]] = [{} for _ in range(label_count)]
        if not crossing_labels.size:
            return contacts
        low = crossing_labels.min(axis=1)
        high = crossing_labels.max(axis=1)
        keys = low * label_count + high
        unique_keys, inverse = np.unique(keys, return_inverse=True)
        counts = np.bincount(inverse)
        sums = np.bincount(inverse, weights=angles_deg)
        for key, count, total in zip(
            unique_keys.tolist(), counts.tolist(), sums.tolist(), strict=True
        ):
            a, b = divmod(key, label_count)
            record = [count, total]
            contacts[a][b] = record
            contacts[b][a] = record
        return contacts

    def _rebuilt_from_labels(self, labels: np.ndarray) -> GrainSegmentation:
        return self.crystal_map._segmentation_from_labels(
            labels,
            max_misorientation_deg=self.max_misorientation_deg,
            symmetry_aware=self.symmetry_aware,
            connectivity=self.connectivity,
        )
