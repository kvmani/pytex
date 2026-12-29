"""The crystal map: per-point orientations, phases and properties on a scan grid.

Private part of :mod:`pytex.ebsd.models`; import from there.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial import cKDTree

from pytex.core._angles import rotation_angle_from_quaternion_rad
from pytex.core._orientation_kernels import (
    _disorientation_medoid_index,
    _operator_quaternions,
    _reduced_pair_disorientation_angles_from_quaternions,
)
from pytex.core.acquisition import AcquisitionGeometry, CalibrationRecord, MeasurementQuality
from pytex.core.conventions import FrameDomain
from pytex.core.frames import ReferenceFrame
from pytex.core.lattice import CrystalPlane, Phase
from pytex.core.orientation import OrientationSet
from pytex.core.provenance import ProvenanceRecord
from pytex.core.quaternions import canonical_quaternions, quaternions_multiply
from pytex.core.symmetry import SymmetrySpec
from pytex.ebsd._map_topology import (
    _check_map_phase_entries,
    _check_single_phase_agreement,
    _coordinate_lattice_pairs,
    _inferred_base_spacing,
    _pairs_within_graph_order,
    _resolved_map_phase_ids,
    _validated_grid_shape,
    _validated_map_coordinates,
    _validated_map_topology,
    _validated_step_sizes,
    _vectorized_hexagonal_grid_pairs,
    _vectorized_regular_grid_pairs,
)

if TYPE_CHECKING:
    from pytex.adapters import ExperimentManifest
    from pytex.texture import ODF, InversePoleFigure, KernelSpec, PoleFigure
from pytex.ebsd._map_helpers import (
    _batched_branch_means,
    _coerce_pole,
    _coerce_pole_sequence,
    _coerce_sample_direction_sequence,
    _connected_grain_labels,
    _freeze_property_channels,
    _specimen_direction_vector,
    _symmetry_operators_or_identity,
)
from pytex.ebsd._map_segmentation import GrainSegmentation
from pytex.ebsd._map_values import CoordinateNeighborGraph, CrystalMapPhase, Grain, TextureReport


def _resolved_graph_connectivity(
    crystal_map: CrystalMap, connectivity: int | None, order: int
) -> int:
    """The connectivity to use: the one asked for, or the topology's natural one, if it fits."""

    resolved_connectivity = (
        crystal_map.default_connectivity if connectivity is None else connectivity
    )
    if resolved_connectivity not in {4, 6, 8}:
        raise ValueError("connectivity must be 4, 6, or 8.")
    if crystal_map.grid_kind == "hexagonal" and resolved_connectivity != 6:
        raise ValueError("Hexagonal CrystalMap topology requires connectivity=6.")
    if crystal_map.grid_kind == "square" and resolved_connectivity == 6:
        raise ValueError("Rectangular CrystalMap topology requires connectivity=4 or 8.")
    if order <= 0:
        raise ValueError("order must be strictly positive.")
    return resolved_connectivity


def _graph_from_pairs(
    coordinates: np.ndarray,
    pairs: np.ndarray,
    *,
    connectivity: int,
    order: int,
    mode: str,
) -> CoordinateNeighborGraph:
    """A neighbour graph from known pairs, with the distance of each."""

    distances = np.linalg.norm(coordinates[pairs[:, 0]] - coordinates[pairs[:, 1]], axis=1)
    return CoordinateNeighborGraph(
        pairs=pairs,
        distances=distances,
        connectivity=connectivity,
        order=order,
        mode=mode,
    )


def _hexagonal_pairs(crystal_map: CrystalMap, order: int) -> np.ndarray:
    """Pairs within ``order`` steps on a hexagonal scan, from its rows or its declared lattice."""

    if crystal_map.row_lengths is not None:
        return _vectorized_hexagonal_grid_pairs(
            crystal_map.coordinates,
            crystal_map.row_lengths,
            order=order,
        )
    first_shell = None
    if crystal_map.step_sizes is not None:
        first_shell = _coordinate_lattice_pairs(
            crystal_map.coordinates, crystal_map.step_sizes, connectivity=6
        )
    if first_shell is None:
        raise ValueError(
            "Partial hexagonal adjacency requires distinct coordinates on the "
            "staggered lattice defined by the declared sampling steps."
        )
    return _pairs_within_graph_order(first_shell, len(crystal_map.coordinates), order=order)


def _radius_graph(
    coordinates: np.ndarray,
    step_sizes: tuple[float, ...] | None,
    *,
    connectivity: int,
    order: int,
    max_distance: float | None,
) -> CoordinateNeighborGraph:
    """Every pair within a distance: the one given, or ``order`` base spacings (diagonal for 8)."""

    tree = cKDTree(coordinates)
    radius = max_distance
    if radius is None:
        base_spacing = (
            float(min(step_sizes)) if step_sizes is not None else _inferred_base_spacing(tree)
        )
        radius_scale = float(order) * (np.sqrt(2.0) if connectivity == 8 else 1.0)
        radius = base_spacing * radius_scale + 1e-9
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("max_distance must be positive and finite.")
    # A bounding cube includes exact-radius ties even when the tree's
    # Euclidean rounding differs from NumPy. Restore row-major edge order.
    candidates = tree.query_pairs(radius, p=np.inf, output_type="ndarray")
    distances = np.linalg.norm(
        coordinates[candidates[:, 0]] - coordinates[candidates[:, 1]], axis=1
    )
    keep = distances <= radius
    indices = candidates[keep]
    order_by_pair = np.lexsort((indices[:, 1], indices[:, 0]))
    indices = indices[order_by_pair]
    pair_distances = distances[keep][order_by_pair]
    return CoordinateNeighborGraph(
        pairs=indices,
        distances=pair_distances,
        connectivity=connectivity,
        order=order,
        mode="coordinate_radius",
        max_distance=radius,
    )


def _require_kernel_request(
    crystal_map: CrystalMap,
    threshold_deg: float | None,
    statistic: str,
    segmentation: GrainSegmentation | None,
) -> None:
    """A non-negative threshold, a known statistic, and a segmentation of this very map."""

    if threshold_deg is not None and threshold_deg < 0.0:
        raise ValueError("threshold_deg must be non-negative when provided.")
    if statistic not in {"mean", "max"}:
        raise ValueError("statistic must be either 'mean' or 'max'.")
    if segmentation is not None and segmentation.crystal_map is not crystal_map:
        raise ValueError("segmentation.crystal_map must be this CrystalMap instance.")


def _kernel_misorientations_deg(
    crystal_map: CrystalMap,
    pairs: np.ndarray,
    *,
    symmetry_aware: bool,
    threshold_deg: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """The pairs with a finite misorientation within the threshold, and those angles in degrees."""

    if not pairs.size:
        return pairs, np.empty(0, dtype=np.float64)
    angle_deg = np.rad2deg(
        crystal_map._pair_misorientation_rad(pairs, symmetry_aware=symmetry_aware)
    )
    finite_mask = np.isfinite(angle_deg)
    if threshold_deg is not None:
        finite_mask &= angle_deg <= threshold_deg
    return pairs[finite_mask], angle_deg[finite_mask]


def _kernel_sums(
    pairs: np.ndarray, angle_deg: np.ndarray, point_count: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per point: the sum of its pair angles, how many pairs it is in, and the largest angle."""

    sums = np.zeros(point_count, dtype=np.float64)
    counts = np.zeros(point_count, dtype=np.int64)
    maxima = np.zeros(point_count, dtype=np.float64)
    if not pairs.size:
        return sums, counts, maxima
    pair_indices = np.concatenate([pairs[:, 0], pairs[:, 1]])
    pair_values = np.concatenate([angle_deg, angle_deg])
    sums = np.asarray(
        np.bincount(
            pair_indices,
            weights=pair_values,
            minlength=point_count,
        ),
        dtype=np.float64,
    )
    counts = np.asarray(
        np.bincount(pair_indices, minlength=point_count),
        dtype=np.int64,
    )
    np.maximum.at(maxima, pairs[:, 0], angle_deg)
    np.maximum.at(maxima, pairs[:, 1], angle_deg)
    return sums, counts, maxima


@dataclass(frozen=True, slots=True)
class CrystalMap:
    """An EBSD orientation map: one orientation per measurement point.

    Purpose
    -------
    The central EBSD object. It holds the measured orientations together with
    their spatial coordinates, phase assignments, grid geometry, acquisition
    context, and any auxiliary quality channels — everything needed to
    interpret the orientations as a microstructure rather than as a bare
    list.

    Immutable by construction: derived maps (a phase subset, a filtered
    selection, an added property channel) are produced as new maps, so a
    downstream calculation cannot change the data another calculation is
    reading.

    Grid versus graph mode
    ----------------------
    With ``grid_shape`` set, the map is a regular rectangular raster and
    grid-shaped outputs are available. A staggered hexagonal scan instead uses
    ``grid_kind="hexagonal"`` and ``row_lengths`` when the ragged rows are
    complete. When hexagonal rows have holes, the scan keeps its grid kind
    and uses its coordinates and sampling steps to build the six-neighbour graph.
    Without either topology the map operates in coordinate-graph mode.

    Attributes
    ----------
    coordinates : np.ndarray
        ``(n, 2)`` or ``(n, 3)`` point positions in the map frame.
    orientations : OrientationSet
        One orientation per point, in matching order.
    map_frame : ReferenceFrame
        Must belong to the map or specimen domain.
    phase_entries : tuple of CrystalMapPhase
        Declared phases. A multiphase map additionally requires per-point
        ``phase_ids`` and forbids phase and symmetry on the shared
        ``OrientationSet`` — so one phase's symmetry can never be applied to
        another phase's points.
    phase_ids : np.ndarray, optional
        Per-point phase assignment.
    grid_shape : tuple of int, optional
        Rectangular raster shape.
    grid_kind : {"square", "hexagonal"}, optional
        Logical scan topology. Existing rectangular maps infer ``"square"``
        from ``grid_shape``.
    row_lengths : tuple of int, optional
        Number of points in each staggered row of a complete hexagonal scan;
        absent for partially observed rows.
    step_sizes : tuple of float, optional
        Physical step per axis; required for areas and diameters in specimen
        units and lattice-based adjacency on a partial hexagonal scan.
    acquisition_geometry, calibration_record, measurement_quality : optional
        Acquisition context, cross-checked against the orientations' frames.
    properties : Mapping[str, ArrayLike], optional
        Auxiliary per-point channels such as confidence index or image
        quality. They travel with every derived map.
    provenance : ProvenanceRecord, optional
    """

    coordinates: np.ndarray
    orientations: OrientationSet
    map_frame: ReferenceFrame
    phase_entries: tuple[CrystalMapPhase, ...] = ()
    phase_ids: np.ndarray | None = None
    grid_shape: tuple[int, ...] | None = None
    grid_kind: Literal["square", "hexagonal"] | None = None
    row_lengths: tuple[int, ...] | None = None
    step_sizes: tuple[float, ...] | None = None
    acquisition_geometry: AcquisitionGeometry | None = None
    calibration_record: CalibrationRecord | None = None
    measurement_quality: MeasurementQuality | None = None
    properties: Mapping[str, ArrayLike] | None = None
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        # The checks run in this order; tests/unit/test_ebsd_crystal_map_validation.py
        # pins each message, so an input broken in several ways reports the same
        # first problem it always did.
        point_count = len(self.orientations)
        coordinates = _validated_map_coordinates(self.coordinates, point_count, self.map_frame)
        phase_entries = tuple(self.phase_entries)
        _check_map_phase_entries(phase_entries, self.orientations)
        phase_ids = _resolved_map_phase_ids(self.phase_ids, phase_entries, point_count)
        _check_single_phase_agreement(phase_entries, self.orientations)
        self._check_acquisition_consistency()
        coordinates = np.ascontiguousarray(coordinates)
        coordinates.setflags(write=False)
        object.__setattr__(self, "coordinates", coordinates)
        object.__setattr__(self, "phase_entries", phase_entries)
        object.__setattr__(self, "phase_ids", phase_ids)
        object.__setattr__(
            self,
            "properties",
            _freeze_property_channels(self.properties, point_count=point_count),
        )
        coordinate_dims = int(coordinates.shape[1])
        grid_shape = _validated_grid_shape(self.grid_shape, coordinate_dims, point_count)
        if grid_shape is not None:
            object.__setattr__(self, "grid_shape", grid_shape)
        grid_kind, row_lengths = _validated_map_topology(
            self.grid_kind, grid_shape, self.row_lengths, coordinates, point_count
        )
        object.__setattr__(self, "grid_kind", grid_kind)
        object.__setattr__(self, "row_lengths", row_lengths)
        if self.step_sizes is not None:
            object.__setattr__(
                self, "step_sizes", _validated_step_sizes(self.step_sizes, coordinate_dims)
            )

    def _check_acquisition_consistency(self) -> None:
        """The map's frames, calibration and quality agree with its acquisition geometry."""

        geometry = self.acquisition_geometry
        if geometry is None:
            return
        if geometry.specimen_frame != self.orientations.specimen_frame:
            raise ValueError(
                "CrystalMap.acquisition_geometry.specimen_frame must match "
                "CrystalMap.orientations.specimen_frame."
            )
        if geometry.map_frame is not None:
            if self.map_frame != geometry.map_frame:
                raise ValueError(
                    "CrystalMap.map_frame must match "
                    "CrystalMap.acquisition_geometry.map_frame when provided."
                )
        elif self.map_frame != self.orientations.specimen_frame:
            raise ValueError(
                "CrystalMap.map_frame must equal the specimen frame when no acquisition "
                "map_frame is provided."
            )
        if (
            self.calibration_record is not None
            and geometry.calibration_record is not None
            and self.calibration_record != geometry.calibration_record
        ):
            raise ValueError(
                "CrystalMap.calibration_record must match the acquisition geometry "
                "calibration record when both are provided."
            )
        if (
            self.measurement_quality is not None
            and geometry.measurement_quality is not None
            and self.measurement_quality != geometry.measurement_quality
        ):
            raise ValueError(
                "CrystalMap.measurement_quality must match the acquisition geometry "
                "measurement quality when both are provided."
            )

    @property
    def is_multiphase(self) -> bool:
        """Whether the map declares more than one phase.

        Multiphase maps must carry per-point ``phase_ids`` and must leave phase
        and symmetry off the shared ``OrientationSet``, so that no calculation
        can silently apply one phase's symmetry to another's points.
        """

        return len(self.phase_entries) > 1

    @property
    def has_phase_assignments(self) -> bool:
        """Whether any phase information is attached, in either supported form.

        True when explicit ``phase_entries`` exist, or when the underlying
        ``OrientationSet`` carries a single phase.
        """

        return bool(self.phase_entries) or self.orientations.phase is not None

    @property
    def phase_id_array(self) -> np.ndarray | None:
        """Per-point phase ids, or ``None`` when the map has no phase information.

        A map with a sole declared phase uses its declared ID. A phase carried
        only by the ``OrientationSet`` uses zero.
        """

        if self.phase_ids is not None:
            return self.phase_ids
        if self.orientations.phase is None and self.orientations.symmetry is None:
            return None
        values = np.zeros(len(self.orientations), dtype=np.int64)
        values.setflags(write=False)
        return values

    @property
    def resolved_phase_entries(self) -> tuple[CrystalMapPhase, ...]:
        """The map's phase entries, synthesizing one for a single-phase map.

        A map built from an ``OrientationSet`` that carries a phase has no
        explicit entries; this presents that case in the same form as an
        explicitly multiphase map. Returns an empty tuple when no phase
        information exists at all.
        """

        if self.phase_entries:
            return self.phase_entries
        if self.orientations.phase is None and self.orientations.symmetry is None:
            return ()
        resolved_symmetry = (
            self.orientations.phase.symmetry
            if self.orientations.phase is not None
            else self.orientations.symmetry
        )
        if resolved_symmetry is None:
            raise ValueError(
                "CrystalMap requires phase-resolved symmetry when phase entries are synthesized."
            )
        return (
            CrystalMapPhase(
                phase_id=0,
                name=(
                    self.orientations.phase.name
                    if self.orientations.phase is not None
                    else "unresolved_phase"
                ),
                symmetry=resolved_symmetry,
                phase=self.orientations.phase,
                provenance=self.provenance,
            ),
        )

    @property
    def primary_phase(self) -> Phase | None:
        """The single :class:`~pytex.core.lattice.Phase` of the map, when unambiguous.

        Returns ``None`` for a genuinely multiphase map, and also when the one
        phase present is known only by symmetry and has no full ``Phase``
        attached — a common state for vendor imports.
        """

        if self.orientations.phase is not None and not self.phase_entries:
            return self.orientations.phase
        if len(self.resolved_phase_entries) == 1:
            return self.resolved_phase_entries[0].phase
        return None

    @property
    def property_names(self) -> tuple[str, ...]:
        """Names of the auxiliary per-point channels carried with the map.

        Typical channels are the vendor's confidence index, image quality, band
        contrast, or fit. They travel with every derived map, so a
        quality-filtered sub-map keeps its quality channel.
        """

        properties = cast("Mapping[str, np.ndarray]", self.properties)
        return tuple(properties.keys())

    def get_property(self, name: str) -> np.ndarray:
        """The raw per-point values of one auxiliary channel.

        Raises ``KeyError`` naming the available channels when the requested one
        does not exist. Returns the flat per-point array; use
        :meth:`property_map` for the grid-shaped view.
        """

        properties = cast("Mapping[str, np.ndarray]", self.properties)
        if name not in properties:
            available = ", ".join(sorted(properties)) or "<none>"
            raise KeyError(
                f"CrystalMap has no property channel '{name}'. Available channels: {available}."
            )
        return properties[name]

    def property_map(self, name: str) -> np.ndarray:
        """One auxiliary channel reshaped to the map grid.

        Rectangular maps return their native shape. Complete hexagonal maps use a
        padded array with ``NaN`` where the shorter rows have no measurement.
        Use the flat :meth:`get_property` values for numerical reductions.
        """

        raw = self.get_property(name)
        if self.row_lengths is not None:
            values = np.full(
                (len(self.row_lengths), max(self.row_lengths)),
                np.nan,
                dtype=np.float64,
            )
            offset = 0
            for row, length in enumerate(self.row_lengths):
                values[row, :length] = raw[offset : offset + length]
                offset += length
        else:
            rows, cols = self._require_regular_2d_grid()
            values = raw.reshape((rows, cols))
        values = np.ascontiguousarray(values)
        values.setflags(write=False)
        return values

    def with_properties(
        self,
        properties: Mapping[str, ArrayLike],
        *,
        replace: bool = False,
    ) -> CrystalMap:
        """A copy of the map with additional or replaced auxiliary channels.

        Purpose
        -------
        ``CrystalMap`` is immutable, so derived per-point quantities — a KAM
        map, a Schmid-factor map, a computed mask — are attached by producing a
        new map rather than mutating this one.

        Parameters
        ----------
        properties : Mapping[str, ArrayLike]
            Channels to attach; each must have one value per point.
        replace : bool
            When ``False`` (default) the new channels are merged over the
            existing ones. When ``True`` the existing channels are discarded.

        Returns
        -------
        CrystalMap
            A new map sharing coordinates, orientations, grid, and provenance.
        """

        existing = dict(cast("Mapping[str, np.ndarray]", self.properties))
        merged: dict[str, ArrayLike] = {} if replace else dict(existing)
        merged.update(dict(properties))
        return CrystalMap(
            coordinates=self.coordinates,
            orientations=self.orientations,
            map_frame=self.map_frame,
            phase_entries=self.phase_entries,
            phase_ids=self.phase_ids,
            grid_shape=self.grid_shape,
            grid_kind=self.grid_kind,
            row_lengths=self.row_lengths,
            step_sizes=self.step_sizes,
            acquisition_geometry=self.acquisition_geometry,
            calibration_record=self.calibration_record,
            measurement_quality=self.measurement_quality,
            properties=merged,
            provenance=self.provenance,
        )

    def phase_summary(self) -> dict[str, int]:
        """Point count per phase name.

        Returns an empty dict when the map carries no phase assignments. This
        is the phase-fraction count by *points*, which equals the area fraction
        only on a regular grid with uniform step size.
        """

        phase_entries = self.resolved_phase_entries
        phase_ids = self.phase_id_array
        if not phase_entries or phase_ids is None:
            return {}
        return {
            entry.name: int(np.count_nonzero(phase_ids == entry.phase_id))
            for entry in phase_entries
        }

    def summary(self) -> dict[str, Any]:
        """A compact machine-readable description of the map.

        Reports point count, coordinate dimensionality, grid shape and step
        sizes (``None`` in graph mode), multiphase flag, per-phase point counts,
        and the map and specimen frame names. Intended for logging, manifests,
        and quick inspection rather than for numerical work.
        """

        return {
            "point_count": len(self.orientations),
            "coordinate_dimensions": int(self.coordinates.shape[1]),
            "grid_kind": self.grid_kind,
            "grid_shape": (
                None if self.grid_shape is None else tuple(int(value) for value in self.grid_shape)
            ),
            "row_lengths": self.row_lengths,
            "step_sizes": (
                None
                if self.step_sizes is None
                else tuple(float(value) for value in self.step_sizes)
            ),
            "is_multiphase": self.is_multiphase,
            "phases": self.phase_summary(),
            "map_frame": self.map_frame.name,
            "specimen_frame": self.orientations.specimen_frame.name,
        }

    @property
    def default_connectivity(self) -> int:
        """Natural first-shell connectivity of the declared topology.

        Hexagonal scans use six neighbours. Rectangular and unstructured maps
        retain the historical four-neighbour default.
        """

        return 6 if self.grid_kind == "hexagonal" else 4

    def describe(self) -> str:
        """Convention-explicit scientific prose describing this EBSD map.

        The description names the scan topology, neighbourhood convention,
        phase state, output-shape behavior, and the rectangular-only limit on
        curvature and pixel-face perimeter calculations.
        """

        if self.row_lengths is not None:
            topology = (
                f"a staggered hexagonal scan with {len(self.row_lengths)} rows "
                f"({', '.join(str(value) for value in self.row_lengths)} points) and "
                "six-neighbour first-shell topology"
            )
            limits = (
                "Local metrics return one value per measured point; padded display arrays mark "
                "missing row positions. Curvature/GND and pixel-face perimeter calculations "
                "remain rectangular-grid-only."
            )
        elif self.grid_kind == "hexagonal":
            topology = "a partially observed staggered hexagonal scan"
            limits = (
                "Six-neighbour adjacency requires coordinates on the declared sampling lattice. "
                "Local metrics return one value per measured point."
            )
        elif self.grid_shape is not None:
            topology = (
                "a rectangular " + " x ".join(str(value) for value in self.grid_shape) + " grid"
            )
            limits = "Grid-shaped local metrics use the declared row-major raster."
        else:
            topology = "an unstructured coordinate graph"
            limits = "Local metrics return one value per point and require coordinate neighbours."
        phases = self.phase_summary()
        phase_text = (
            ", ".join(f"{name}: {count}" for name, count in phases.items())
            if phases
            else "no explicit phase counts"
        )
        return (
            f"CrystalMap contains {len(self.orientations)} orientations in the "
            f"{self.map_frame.name} frame on {topology}. Phase assignments: {phase_text}. "
            f"{limits}"
        )

    def validate(self) -> tuple[str, ...]:
        """Advisory notes about limitations of this map, as human-readable strings.

        Purpose
        -------
        Report conditions that are legal but will restrict what can be computed
        — phases known only by symmetry with no full ``Phase`` attached, or a
        map in graph mode where grid-shaped outputs are unavailable. An empty
        tuple means no such limitation was found.

        This is an advisory surface, not a validator: structural invariants are
        enforced at construction time and raise there.
        """

        notes: list[str] = []
        if self.is_multiphase:
            unresolved = [
                entry.name for entry in self.resolved_phase_entries if entry.phase is None
            ]
            if unresolved:
                notes.append(
                    "Full Phase objects are not attached for phases: " + ", ".join(unresolved)
                )
        if self.grid_shape is None and self.grid_kind is None:
            notes.append("Map is operating in graph mode rather than regular-grid mode.")
        if self.grid_kind == "hexagonal":
            if self.row_lengths is None:
                notes.append(
                    "Partial hexagonal topology requires a fit to the declared sampling steps "
                    "for six-neighbour adjacency. Grid-shaped outputs are unavailable."
                )
            else:
                notes.append(
                    "Hexagonal topology supports neighbourhood metrics, KAM, and segmentation; "
                    "curvature/GND and pixel-face perimeters require a rectangular grid."
                )
        return tuple(notes)

    def _phase_entry_by_id(self) -> dict[int, CrystalMapPhase]:
        return {entry.phase_id: entry for entry in self.resolved_phase_entries}

    def _resolve_phase_entry(
        self, selector: int | str | Phase | CrystalMapPhase
    ) -> CrystalMapPhase:
        for entry in self.resolved_phase_entries:
            if entry.matches(selector):
                return entry
        raise ValueError(f"Unknown phase selector: {selector!r}.")

    def phase_mask(self, selector: int | str | Phase | CrystalMapPhase) -> np.ndarray:
        """Boolean per-point mask selecting one phase.

        Accepts a phase id, name, ``Phase``, or ``CrystalMapPhase``. Raises when
        the map carries no phase assignments, rather than returning an
        all-true mask that would quietly conflate phases.
        """

        phase_ids = self.phase_id_array
        if phase_ids is None:
            raise ValueError("CrystalMap does not carry explicit phase assignments.")
        entry = self._resolve_phase_entry(selector)
        mask = np.ascontiguousarray(phase_ids == entry.phase_id)
        mask.setflags(write=False)
        return mask

    def phase_entry_for_index(self, index: int) -> CrystalMapPhase | None:
        """The phase entry of a single measurement point, or ``None``.

        ``None`` means the map carries no phase assignments at all.
        """

        phase_ids = self.phase_id_array
        if phase_ids is None:
            return None
        return self._phase_entry_by_id()[int(phase_ids[int(index)])]

    def select_phase(self, selector: int | str | Phase | CrystalMapPhase) -> CrystalMap:
        """The sub-map containing only the points of one phase.

        Purpose
        -------
        Most texture and grain calculations are single-phase by nature. This
        extracts one phase's points and rebuilds their ``OrientationSet`` with
        that phase's symmetry attached, so the sub-map is fully self-describing.

        Parameters
        ----------
        selector : int, str, Phase, or CrystalMapPhase
            Which phase to keep; see :meth:`CrystalMapPhase.matches`.

        Returns
        -------
        CrystalMap
            The sub-map, carrying masked property channels. Its ``grid_shape``
            is dropped to ``None`` — graph mode — unless every point was
            selected. A hexagonal phase subset keeps its grid kind and drops
            its complete row lengths.

        Raises
        ------
        ValueError
            When the phase has no points in this map.
        """

        mask = np.asarray(self.phase_mask(selector), dtype=bool)
        if not np.any(mask):
            raise ValueError("Selected phase has no points in this CrystalMap.")
        entry = self._resolve_phase_entry(selector)
        provenance = self.provenance
        phase = entry.phase
        if phase is not None:
            orientations = OrientationSet.from_quaternions(
                self.orientations.quaternions[mask],
                crystal_frame=self.orientations.crystal_frame,
                specimen_frame=self.orientations.specimen_frame,
                phase=phase,
                provenance=provenance,
            )
        else:
            orientations = OrientationSet.from_quaternions(
                self.orientations.quaternions[mask],
                crystal_frame=self.orientations.crystal_frame,
                specimen_frame=self.orientations.specimen_frame,
                symmetry=entry.symmetry,
                provenance=provenance,
            )
        full_selection = bool(np.all(mask))
        properties = {
            name: values[mask]
            for name, values in cast("Mapping[str, np.ndarray]", self.properties).items()
        }
        return CrystalMap(
            coordinates=self.coordinates[mask],
            orientations=orientations,
            map_frame=self.map_frame,
            grid_shape=self.grid_shape if full_selection else None,
            grid_kind=self.grid_kind if full_selection or self.grid_kind == "hexagonal" else None,
            row_lengths=self.row_lengths if full_selection else None,
            step_sizes=self.step_sizes,
            acquisition_geometry=self.acquisition_geometry,
            calibration_record=self.calibration_record,
            measurement_quality=self.measurement_quality,
            properties=properties or None,
            provenance=provenance,
        )

    def select_points(self, mask: ArrayLike) -> CrystalMap:
        """Return the sub-map of points where ``mask`` is True (graph mode).

        Phase assignments and property channels are carried forward, masked to
        the retained points. The result drops ``grid_shape`` unless every point
        is selected. Partial hexagonal maps retain their grid kind and
        sample only the observed cells.
        """

        mask_array = np.asarray(mask, dtype=bool)
        if mask_array.shape != (len(self.orientations),):
            raise ValueError("select_points mask must have one entry per orientation.")
        if not np.any(mask_array):
            raise ValueError("select_points mask must retain at least one point.")
        full_selection = bool(np.all(mask_array))
        indices = np.flatnonzero(mask_array)
        orientations = self.orientations.subset(indices)
        phase_ids = None if self.phase_ids is None else self.phase_ids[mask_array]
        properties = {
            name: values[mask_array]
            for name, values in cast("Mapping[str, np.ndarray]", self.properties).items()
        }
        return CrystalMap(
            coordinates=self.coordinates[mask_array],
            orientations=orientations,
            map_frame=self.map_frame,
            phase_entries=self.phase_entries,
            phase_ids=phase_ids,
            grid_shape=self.grid_shape if full_selection else None,
            grid_kind=self.grid_kind if full_selection or self.grid_kind == "hexagonal" else None,
            row_lengths=self.row_lengths if full_selection else None,
            step_sizes=self.step_sizes,
            acquisition_geometry=self.acquisition_geometry,
            calibration_record=self.calibration_record,
            measurement_quality=self.measurement_quality,
            properties=properties or None,
            provenance=self.provenance,
        )

    def property_threshold_mask(
        self,
        name: str,
        *,
        minimum: float | None = None,
        maximum: float | None = None,
    ) -> np.ndarray:
        """Boolean keep-mask for a property channel within ``[minimum, maximum]``."""

        if minimum is None and maximum is None:
            raise ValueError("property_threshold_mask requires at least one of minimum/maximum.")
        values = self.get_property(name)
        keep = np.ones(values.shape, dtype=bool)
        if minimum is not None:
            keep &= values >= minimum
        if maximum is not None:
            keep &= values <= maximum
        keep = np.ascontiguousarray(keep)
        keep.setflags(write=False)
        return keep

    def filter_by_property(
        self,
        name: str,
        *,
        minimum: float | None = None,
        maximum: float | None = None,
    ) -> CrystalMap:
        """Drop points whose ``name`` channel falls outside ``[minimum, maximum]``."""

        return self.select_points(
            self.property_threshold_mask(name, minimum=minimum, maximum=maximum)
        )

    def remove_wild_spikes(
        self,
        *,
        threshold_deg: float,
        symmetry_aware: bool = True,
        connectivity: int | None = None,
    ) -> CrystalMap:
        """Replace isolated wild-spike points with their neighborhood mean orientation.

        A point is a wild spike when its minimum disorientation to every one of
        its same-phase neighbors exceeds ``threshold_deg``; such points are
        overwritten with the mean orientation of those neighbors. The mean uses
        the phase symmetry unless raw comparisons were requested.
        The map geometry, phase assignments, and property channels are preserved.
        """

        if threshold_deg <= 0.0:
            raise ValueError("threshold_deg must be strictly positive.")
        resolved_connectivity = (
            (6 if self.grid_kind == "hexagonal" else 8) if connectivity is None else connectivity
        )
        neighbor_pairs = self.neighbor_graph(connectivity=resolved_connectivity, order=1).pairs
        neighbor_pairs = neighbor_pairs[self._same_phase_pair_mask(neighbor_pairs)]
        point_count = len(self.orientations)
        # Detect spikes in one batched reduction over all boundary edges rather
        # than a separate misorientation call per point. The misorientation
        # angle is symmetric in the pair, so each undirected edge contributes to
        # the incident minimum of both endpoints.
        quaternions = np.array(self.orientations.quaternions, copy=True)
        min_incident = np.full(point_count, np.inf, dtype=np.float64)
        has_neighbor = np.zeros(point_count, dtype=bool)
        if neighbor_pairs.size:
            edge_angles_deg = np.rad2deg(
                self._pair_misorientation_rad(neighbor_pairs, symmetry_aware=symmetry_aware)
            )
            finite = np.isfinite(edge_angles_deg)
            finite_pairs = neighbor_pairs[finite]
            finite_angles = edge_angles_deg[finite]
            np.minimum.at(min_incident, finite_pairs[:, 0], finite_angles)
            np.minimum.at(min_incident, finite_pairs[:, 1], finite_angles)
            has_neighbor[finite_pairs[:, 0]] = True
            has_neighbor[finite_pairs[:, 1]] = True
        spike_mask = has_neighbor & (min_incident > threshold_deg)
        if not np.any(spike_mask):
            return self
        quaternions[spike_mask] = self._spike_replacements(
            neighbor_pairs, spike_mask, symmetry_aware=symmetry_aware
        )
        orientations = OrientationSet.from_quaternions(
            quaternions,
            crystal_frame=self.orientations.crystal_frame,
            specimen_frame=self.orientations.specimen_frame,
            symmetry=self.orientations.symmetry,
            phase=self.orientations.phase,
            provenance=self.provenance,
        )
        return CrystalMap(
            coordinates=self.coordinates,
            orientations=orientations,
            map_frame=self.map_frame,
            phase_entries=self.phase_entries,
            phase_ids=self.phase_ids,
            grid_shape=self.grid_shape,
            grid_kind=self.grid_kind,
            row_lengths=self.row_lengths,
            step_sizes=self.step_sizes,
            acquisition_geometry=self.acquisition_geometry,
            calibration_record=self.calibration_record,
            measurement_quality=self.measurement_quality,
            properties=cast("Mapping[str, np.ndarray]", self.properties) or None,
            provenance=self.provenance,
        )

    def _spike_replacements(
        self, neighbor_pairs: np.ndarray, spike_mask: np.ndarray, *, symmetry_aware: bool
    ) -> np.ndarray:
        """Mean of each spike's neighbours, all spikes in one batched iteration.

        Each spike's neighbour list is in neighbour-pair order, as a per-point
        adjacency list built from ``neighbor_pairs`` would hold it, so the mean
        starts at the same first neighbour and uses that neighbour's phase, as
        ``_same_phase_members(neighbours)._mean_orientation_from(0)`` does. Means are
        taken over the original orientations, never over replaced spikes.
        """

        pair_order = np.arange(neighbor_pairs.shape[0], dtype=np.int64)
        sources = np.concatenate([neighbor_pairs[:, 0], neighbor_pairs[:, 1]])
        targets = np.concatenate([neighbor_pairs[:, 1], neighbor_pairs[:, 0]])
        ranks = np.concatenate([pair_order, pair_order])
        keep = spike_mask[sources]
        sources, targets, ranks = sources[keep], targets[keep], ranks[keep]
        order = np.lexsort((ranks, sources))
        sources, targets = sources[order], targets[order]
        spikes = np.flatnonzero(spike_mask)
        local = np.full(spike_mask.size, -1, dtype=np.int64)
        local[spikes] = np.arange(spikes.size)
        groups = local[sources]
        first_rows = np.flatnonzero(np.r_[True, groups[1:] != groups[:-1]])
        first_neighbours = targets[first_rows]
        quaternions = np.asarray(self.orientations.quaternions, dtype=np.float64)

        keys = np.zeros(spikes.size, dtype=np.int64)
        symmetries: dict[int, SymmetrySpec | None] = {0: None}
        phase_ids = self.phase_id_array
        if symmetry_aware:
            symmetries[0] = self.orientations.symmetry
            if self.phase_entries and phase_ids is not None:
                keys = np.asarray(phase_ids[first_neighbours], dtype=np.int64)
                lookup = self._phase_entry_by_id()
                for key in np.unique(keys).tolist():
                    entry = lookup.get(int(key))
                    symmetries[int(key)] = (
                        self.orientations.symmetry if entry is None else entry.symmetry
                    )
        means = np.zeros((spikes.size, 4), dtype=np.float64)
        for key in np.unique(keys).tolist():
            chosen = np.flatnonzero(keys == key)
            remap = np.full(spikes.size, -1, dtype=np.int64)
            remap[chosen] = np.arange(chosen.size)
            in_group = remap[groups] >= 0
            means[chosen] = _batched_branch_means(
                quaternions,
                targets[in_group],
                remap[groups[in_group]],
                chosen.size,
                quaternions[first_neighbours[chosen]],
                _operator_quaternions(_symmetry_operators_or_identity(symmetries[int(key)])),
            )
        return canonical_quaternions(means)

    def _same_phase_members(
        self, indices: np.ndarray, *, symmetry_aware: bool
    ) -> OrientationSet:
        """Resolve a nonempty single-phase grain or neighborhood before averaging."""
        members = self.orientations.subset(indices)
        if not symmetry_aware:
            return replace(members, symmetry=None, phase=None)
        if self.phase_entries:
            entry = self.phase_entry_for_index(int(indices[0]))
            if entry is not None:
                return replace(members, symmetry=entry.symmetry, phase=entry.phase)
        return members

    def _same_phase_pair_mask(self, pairs: np.ndarray) -> np.ndarray:
        phase_ids = self.phase_id_array
        if phase_ids is None:
            return np.ones(pairs.shape[0], dtype=bool)
        return np.asarray(phase_ids[pairs[:, 0]] == phase_ids[pairs[:, 1]], dtype=bool)

    def _pair_misorientation_rad(
        self,
        pairs: np.ndarray,
        *,
        symmetry_aware: bool,
    ) -> np.ndarray:
        if pairs.size == 0:
            return np.empty(0, dtype=np.float64)
        # The crystal-frame relative rotation g_i^T g_j is the quaternion
        # conj(q_i) * q_j. Working in quaternions skips building, multiplying
        # and re-validating 3x3 matrices for every pair, and the angle comes
        # from 2 atan2(|v|, |w|), which keeps full precision near zero where
        # the trace formula floors out at about 3e-8 rad.
        quaternions = self.orientations.quaternions
        relative = quaternions_multiply(
            quaternions[pairs[:, 0]] * np.array([1.0, -1.0, -1.0, -1.0]),
            quaternions[pairs[:, 1]],
        )
        if not symmetry_aware:
            return rotation_angle_from_quaternion_rad(relative)
        phase_ids = self.phase_id_array
        if phase_ids is None:
            operators = _symmetry_operators_or_identity(self.orientations.symmetry)
            return _reduced_pair_disorientation_angles_from_quaternions(
                relative, operators, operators
            )
        angles = np.full(pairs.shape[0], np.nan, dtype=np.float64)
        phase_lookup = self._phase_entry_by_id()
        left_ids = phase_ids[pairs[:, 0]]
        right_ids = phase_ids[pairs[:, 1]]
        same_phase = left_ids == right_ids
        if not np.any(same_phase):
            return angles
        for phase_id in np.unique(left_ids[same_phase]):
            mask = same_phase & (left_ids == phase_id)
            operators = _symmetry_operators_or_identity(phase_lookup[int(phase_id)].symmetry)
            angles[mask] = _reduced_pair_disorientation_angles_from_quaternions(
                relative[mask], operators, operators
            )
        return angles

    def _require_regular_2d_grid(self) -> tuple[int, int]:
        if self.grid_shape is None or len(self.grid_shape) != 2:
            raise ValueError("CrystalMap regular-grid workflows require a 2D grid_shape.")
        rows, cols = self.grid_shape
        if rows * cols != len(self.orientations):
            raise ValueError(
                "CrystalMap.grid_shape must match the number of orientations for regular-grid "
                "workflows."
            )
        return int(rows), int(cols)

    def to_experiment_manifest(
        self,
        *,
        source_system: str = "pytex",
        referenced_files: tuple[str, ...] = (),
        metadata: dict[str, str] | None = None,
    ) -> ExperimentManifest:
        """Export the map's acquisition context as a machine-readable manifest.

        Purpose
        -------
        Cross-tool workflows must carry frames, calibration, and measurement
        quality with the data. This produces the schema-validated
        :class:`~pytex.adapters.ExperimentManifest`, synthesizing a minimal EBSD
        acquisition geometry when the map does not already carry one, and adding
        grid shape, step sizes, and phase names as metadata.

        Parameters
        ----------
        source_system : str
            Name recorded as the producing system.
        referenced_files : tuple of str
            Paths recorded alongside the manifest.
        metadata : dict, optional
            Extra key/value pairs, merged over the derived ones.
        """

        from pytex.adapters import ExperimentManifest

        acquisition_geometry = self.acquisition_geometry
        if acquisition_geometry is None:
            acquisition_geometry = AcquisitionGeometry(
                specimen_frame=self.orientations.specimen_frame,
                modality="ebsd",
                map_frame=self.map_frame if self.map_frame.domain is FrameDomain.MAP else None,
                calibration_record=self.calibration_record,
                measurement_quality=self.measurement_quality,
                provenance=self.provenance,
            )
        merged_metadata: dict[str, str] = {}
        if self.grid_shape is not None:
            merged_metadata["grid_shape"] = "x".join(str(value) for value in self.grid_shape)
        if self.step_sizes is not None:
            merged_metadata["step_sizes"] = ",".join(f"{value:g}" for value in self.step_sizes)
        if self.is_multiphase:
            merged_metadata["phase_names"] = ",".join(
                entry.name for entry in self.resolved_phase_entries
            )
        if metadata is not None:
            merged_metadata.update(metadata)
        return ExperimentManifest.from_acquisition_geometry(
            acquisition_geometry,
            source_system=source_system,
            phase=self.primary_phase,
            phases=tuple(
                entry.phase for entry in self.resolved_phase_entries if entry.phase is not None
            ),
            referenced_files=referenced_files,
            metadata=merged_metadata,
        )

    def _phase_resolved_view(
        self,
        *,
        phase: int | str | Phase | CrystalMapPhase | None,
        operation: str,
    ) -> CrystalMap:
        if phase is None:
            if self.is_multiphase:
                raise ValueError(
                    f"CrystalMap.{operation}() requires a phase selector for multiphase maps."
                )
            return self
        return self.select_phase(phase)

    def to_odf(
        self,
        *,
        phase: int | str | Phase | CrystalMapPhase | None = None,
        weights: ArrayLike | None = None,
        kernel: KernelSpec | None = None,
        specimen_symmetry: SymmetrySpec | None = None,
        provenance: ProvenanceRecord | None = None,
    ) -> ODF:
        """Estimate the orientation distribution function from the map.

        Purpose
        -------
        The bridge from a measured EBSD map to quantitative texture: every
        indexed point contributes one orientation, kernel-smoothed into a
        continuous ODF from which volume fractions and texture strength follow.

        Parameters
        ----------
        phase : int, str, Phase, or CrystalMapPhase, optional
            Required for a multiphase map; an ODF mixes phases meaninglessly.
        weights : ArrayLike, optional
            One weight per point — use a confidence-index or image-quality
            channel to down-weight poorly indexed points. Uniform when omitted.
        kernel : KernelSpec, optional
            Smoothing kernel and half-width. The half-width controls the
            bias-variance trade-off and should reflect the measurement's angular
            resolution, not be chosen for appearance.
        specimen_symmetry : SymmetrySpec, optional
            Statistical sample symmetry to impose (orthorhombic for rolled
            sheet, for example). Imposing it is an assumption about the process,
            so it is off by default.
        provenance : ProvenanceRecord, optional

        Returns
        -------
        ODF
        """

        from pytex.texture import ODF

        phase_view = self._phase_resolved_view(phase=phase, operation="to_odf")
        return ODF.from_orientations(
            phase_view.orientations,
            weights=weights,
            kernel=kernel,
            specimen_symmetry=specimen_symmetry,
            provenance=phase_view.provenance if provenance is None else provenance,
        )

    def pole_figure(
        self,
        pole: CrystalPlane | ArrayLike,
        *,
        phase: int | str | Phase | CrystalMapPhase | None = None,
        weights: ArrayLike | None = None,
        include_symmetry_family: bool = True,
        antipodal: bool = True,
        sample_symmetry: SymmetrySpec | None = None,
        provenance: ProvenanceRecord | None = None,
    ) -> PoleFigure:
        """Pole figure of one crystal plane, computed from the map.

        Purpose
        -------
        Where a given crystal plane normal points in the specimen frame across
        all measured points — the standard texture representation, here computed
        directly from EBSD orientations rather than measured by diffraction.

        Parameters
        ----------
        pole : CrystalPlane or ArrayLike
            The plane whose normal is plotted, as a typed plane or ``(hkl)``.
        phase : optional
            Required for a multiphase map.
        weights : ArrayLike, optional
            One weight per point.
        include_symmetry_family : bool
            Plot the whole ``{hkl}`` family (default), as measured pole figures
            inevitably do, rather than the single variant.
        antipodal : bool
            Fold each pole onto one hemisphere (default), the usual convention.
        sample_symmetry : SymmetrySpec, optional
            Statistical specimen symmetry to impose.
        provenance : ProvenanceRecord, optional

        Returns
        -------
        PoleFigure
        """

        from pytex.texture import PoleFigure

        phase_view = self._phase_resolved_view(phase=phase, operation="pole_figure")
        return PoleFigure.from_orientations(
            phase_view.orientations,
            _coerce_pole(pole, phase=phase_view.orientations.phase),
            weights=weights,
            include_symmetry_family=include_symmetry_family,
            antipodal=antipodal,
            sample_symmetry=sample_symmetry,
            provenance=phase_view.provenance if provenance is None else provenance,
        )

    def inverse_pole_figure(
        self,
        sample_direction: str | ArrayLike = "z",
        *,
        phase: int | str | Phase | CrystalMapPhase | None = None,
        weights: ArrayLike | None = None,
        reduce_by_symmetry: bool = True,
        antipodal: bool = True,
        provenance: ProvenanceRecord | None = None,
    ) -> InversePoleFigure:
        """Inverse pole figure of a specimen direction, computed from the map.

        Purpose
        -------
        Which crystal directions align with a chosen specimen axis — the
        representation behind IPF colouring and behind fibre-texture statements
        such as "a strong <111> fibre along ND".

        Parameters
        ----------
        sample_direction : str or ArrayLike
            Specimen axis, by name (``"x"``, ``"y"``, ``"z"``, ``"RD"``,
            ``"TD"``, ``"ND"``) or as a vector. Defaults to ``"z"``.
        phase : optional
            Required for a multiphase map.
        weights : ArrayLike, optional
            One weight per point.
        reduce_by_symmetry : bool
            Fold directions into the crystal-symmetry fundamental sector
            (default), which is what makes the standard triangle standard.
        antipodal : bool
            Treat a direction and its reverse as equivalent (default).
        provenance : ProvenanceRecord, optional

        Returns
        -------
        InversePoleFigure
        """

        from pytex.texture import InversePoleFigure

        phase_view = self._phase_resolved_view(phase=phase, operation="inverse_pole_figure")
        return InversePoleFigure.from_orientations(
            phase_view.orientations,
            _specimen_direction_vector(sample_direction, phase_view.orientations.specimen_frame),
            weights=weights,
            reduce_by_symmetry=reduce_by_symmetry,
            antipodal=antipodal,
            provenance=phase_view.provenance if provenance is None else provenance,
        )

    def texture_report(
        self,
        *,
        poles: CrystalPlane
        | ArrayLike
        | tuple[CrystalPlane | ArrayLike, ...]
        | list[CrystalPlane | ArrayLike] = (),
        sample_directions: str | ArrayLike | tuple[str | ArrayLike, ...] | list[str | ArrayLike] = (
            "x",
            "y",
            "z",
        ),
        phase: int | str | Phase | CrystalMapPhase | None = None,
        weights: ArrayLike | None = None,
        kernel: KernelSpec | None = None,
        specimen_symmetry: SymmetrySpec | None = None,
        include_symmetry_family: bool = True,
        reduce_by_symmetry: bool = True,
        antipodal: bool = True,
        plot: bool = False,
        provenance: ProvenanceRecord | None = None,
        pole_figure_plot_kwargs: dict[str, Any] | None = None,
        inverse_pole_figure_plot_kwargs: dict[str, Any] | None = None,
        odf_plot_kwargs: dict[str, Any] | None = None,
    ) -> TextureReport:
        """Compute a complete texture characterization of the map in one call.

        Purpose
        -------
        The teaching- and reporting-oriented entry point: it builds the ODF, the
        requested pole figures, and the inverse pole figures from one consistent
        set of choices, so that the pieces of a texture description cannot drift
        apart in conventions, weighting, or symmetry assumptions.

        Parameters
        ----------
        poles : CrystalPlane, ArrayLike, or sequence thereof
            Planes to produce pole figures for. Empty by default.
        sample_directions : str, ArrayLike, or sequence thereof
            Specimen axes to produce inverse pole figures for; ``("x", "y", "z")``
            by default.
        phase : optional
            Required for a multiphase map.
        weights : ArrayLike, optional
            One weight per point, applied consistently to every product.
        kernel : KernelSpec, optional
            ODF smoothing kernel.
        specimen_symmetry : SymmetrySpec, optional
            Statistical specimen symmetry, applied to both ODF and pole figures.
        include_symmetry_family, reduce_by_symmetry, antipodal : bool
            Conventions passed through to the pole and inverse pole figures.
        plot : bool
            Also render Matplotlib figures for each product and attach them to
            the report. Off by default so the computation has no plotting
            dependency.
        provenance : ProvenanceRecord, optional
        pole_figure_plot_kwargs, inverse_pole_figure_plot_kwargs, odf_plot_kwargs : dict, optional
            Forwarded to the corresponding plotting functions when ``plot`` is
            set.

        Returns
        -------
        TextureReport
            Carrying the ODF, the figures, and (when requested) the rendered
            Matplotlib figures.
        """

        phase_view = self._phase_resolved_view(phase=phase, operation="texture_report")
        report_provenance = phase_view.provenance if provenance is None else provenance
        odf = phase_view.to_odf(
            weights=weights,
            kernel=kernel,
            specimen_symmetry=specimen_symmetry,
            provenance=report_provenance,
        )
        if isinstance(poles, list | tuple) and len(poles) == 0:
            pole_sequence: tuple[CrystalPlane, ...] = ()
        else:
            pole_sequence = _coerce_pole_sequence(poles, phase=phase_view.orientations.phase)
        direction_sequence = _coerce_sample_direction_sequence(
            sample_directions,
            phase_view.orientations.specimen_frame,
        )
        pole_figures = tuple(
            phase_view.pole_figure(
                pole,
                weights=weights,
                include_symmetry_family=include_symmetry_family,
                antipodal=antipodal,
                sample_symmetry=specimen_symmetry,
                provenance=report_provenance,
            )
            for pole in pole_sequence
        )
        inverse_pole_figures = tuple(
            phase_view.inverse_pole_figure(
                sample_direction=direction,
                weights=weights,
                reduce_by_symmetry=reduce_by_symmetry,
                antipodal=antipodal,
                provenance=report_provenance,
            )
            for direction in direction_sequence
        )
        odf_figure: Any | None = None
        pole_figure_figures: tuple[Any, ...] = ()
        inverse_pole_figure_figures: tuple[Any, ...] = ()
        if plot:
            from pytex.plotting import plot_inverse_pole_figure, plot_odf, plot_pole_figure

            odf_figure = plot_odf(odf, **(odf_plot_kwargs or {}))
            pole_figure_figures = tuple(
                plot_pole_figure(pole_figure, **(pole_figure_plot_kwargs or {}))
                for pole_figure in pole_figures
            )
            inverse_pole_figure_figures = tuple(
                plot_inverse_pole_figure(
                    inverse_pole_figure,
                    **(inverse_pole_figure_plot_kwargs or {}),
                )
                for inverse_pole_figure in inverse_pole_figures
            )
        return TextureReport(
            odf=odf,
            pole_figures=pole_figures,
            inverse_pole_figures=inverse_pole_figures,
            odf_figure=odf_figure,
            pole_figure_figures=pole_figure_figures,
            inverse_pole_figure_figures=inverse_pole_figure_figures,
            provenance=report_provenance,
        )

    def neighbor_graph(
        self,
        *,
        connectivity: int | None = None,
        order: int = 1,
        max_distance: float | None = None,
    ) -> CoordinateNeighborGraph:
        """The point-adjacency graph underlying every local-misorientation metric.

        Purpose
        -------
        Decide, once and explicitly, which measurement points count as
        neighbours. KAM, grain segmentation, boundary extraction, and smoothing
        all consume this graph, so the neighbourhood definition lives in one
        place rather than being re-derived per metric.

        Parameters
        ----------
        connectivity : int
            ``4`` (edges) or ``8`` (edges and corners) on a rectangular grid;
            ``6`` on a hexagonal grid. The default follows the declared
            topology.
        order : int
            Neighbour shell. ``1`` is nearest neighbours; higher orders reach
            further and are what "KAM of order n" means.
        max_distance : float, optional
            Radius cut-off. Forces the coordinate-radius path even on a regular
            grid. Without a cut-off or a grid the default is inferred
            from the sampling steps or the smallest observed spacing.

        Returns
        -------
        CoordinateNeighborGraph
            Unique unordered pairs and their distances. ``mode`` records which
            path produced them: ``"regular_grid"`` for the fast vectorized grid
            construction, ``"hexagonal_grid"`` for staggered hexagonal cells,
            ``"coordinate_lattice"`` when grid shape is absent but unique 2-D
            coordinates fit the declared rectangular sampling steps, or
            ``"coordinate_radius"`` for the distance-based fallback. On a
            partial lattice higher shells follow paths of observed contacts.
            A partial hexagonal scan requires the observed coordinates to
            fit its declared sampling steps to establish six-neighbour contacts.
        """

        resolved_connectivity = _resolved_graph_connectivity(self, connectivity, order)
        if self.grid_kind == "hexagonal" and max_distance is None:
            return _graph_from_pairs(
                self.coordinates,
                _hexagonal_pairs(self, order),
                connectivity=6,
                order=order,
                mode="hexagonal_grid",
            )
        if self.grid_shape is not None and len(self.grid_shape) == 2:
            rows, cols = self._require_regular_2d_grid()
            if max_distance is None:
                pairs = _vectorized_regular_grid_pairs(
                    rows,
                    cols,
                    connectivity=resolved_connectivity,
                    order=order,
                )
                return _graph_from_pairs(
                    self.coordinates,
                    pairs,
                    connectivity=resolved_connectivity,
                    order=order,
                    mode="regular_grid",
                )
        if (
            max_distance is None
            and self.coordinates.shape[1] == 2
            and self.step_sizes is not None
            and resolved_connectivity in {4, 8}
        ):
            first_shell = _coordinate_lattice_pairs(
                self.coordinates, self.step_sizes, connectivity=resolved_connectivity
            )
            if first_shell is not None:
                pairs = _pairs_within_graph_order(
                    first_shell, len(self.coordinates), order=order
                )
                return _graph_from_pairs(
                    self.coordinates,
                    pairs,
                    connectivity=resolved_connectivity,
                    order=order,
                    mode="coordinate_lattice",
                )
        return _radius_graph(
            self.coordinates,
            self.step_sizes,
            connectivity=resolved_connectivity,
            order=order,
            max_distance=max_distance,
        )

    def neighbor_pairs(self, *, connectivity: int | None = None) -> np.ndarray:
        """First-shell neighbour index pairs, as an ``(m, 2)`` array.

        Shorthand for ``neighbor_graph(connectivity=..., order=1).pairs``.
        """

        return self.neighbor_graph(connectivity=connectivity, order=1).pairs

    def kam_neighbor_pairs(self, *, order: int = 1) -> np.ndarray:
        """Neighbour pairs for a KAM calculation at the given shell order.

        Uses four-connectivity on a square grid and six-connectivity on a
        hexagonal grid.
        """

        return self.neighbor_graph(order=order).pairs

    def kernel_average_misorientation_deg(
        self,
        *,
        symmetry_aware: bool = True,
        connectivity: int | None = None,
        order: int = 1,
        threshold_deg: float | None = None,
        statistic: str = "mean",
        segmentation: GrainSegmentation | None = None,
        undefined_as_nan: bool = False,
    ) -> np.ndarray:
        """Kernel Average Misorientation, in degrees.

        Purpose
        -------
        Per point, the average misorientation to its neighbours — the standard
        local-deformation measure. KAM responds to the geometrically necessary
        dislocation content stored in short-wavelength orientation gradients,
        which is why it maps deformation structure where a grain-average number
        cannot.

        Parameters
        ----------
        symmetry_aware : bool
            Reduce each pair misorientation by crystal symmetry (default).
        connectivity : int
            ``4`` or ``8`` on a rectangular grid, ``6`` on a hexagonal grid;
            omitted to use the natural topology.
        order : int
            Neighbour shell; higher orders average over a wider kernel.
        threshold_deg : float, optional
            Exclude neighbour pairs above this misorientation. This is the
            standard way to keep grain boundaries out of an intragranular KAM:
            without it, boundary pixels report the boundary misorientation
            rather than the local gradient.
        statistic : str
            ``"mean"`` (default) or ``"max"`` over the neighbourhood.
        segmentation : GrainSegmentation, optional
            Restrict averaging to same-grain pairs. Stricter and more physical
            than a threshold, and required for the GAM definition. Must be a
            segmentation of this same map instance.
        undefined_as_nan : bool
            Mark points with no admissible neighbour as NaN. The default
            preserves the historical zero fill.

        Returns
        -------
        np.ndarray
            Degrees, shaped to the grid for a regular 2-D map and per point
            otherwise; read-only. An admissible zero-angle pair contributes a
            defined value of zero. Pairs that cross a phase boundary are never
            included, since a misorientation between different phases is not
            defined here.
        """

        _require_kernel_request(self, threshold_deg, statistic, segmentation)
        graph = self.neighbor_graph(connectivity=connectivity, order=order)
        neighbor_pairs = graph.pairs
        valid_mask = self._same_phase_pair_mask(neighbor_pairs)
        if segmentation is not None:
            valid_mask &= (
                segmentation.labels[neighbor_pairs[:, 0]]
                == segmentation.labels[neighbor_pairs[:, 1]]
            )
        filtered_pairs, angle_deg = _kernel_misorientations_deg(
            self,
            neighbor_pairs[valid_mask],
            symmetry_aware=symmetry_aware,
            threshold_deg=threshold_deg,
        )
        sums, counts, maxima = _kernel_sums(filtered_pairs, angle_deg, len(self.orientations))
        if statistic == "mean":
            with np.errstate(divide="ignore", invalid="ignore"):
                values = np.divide(
                    sums,
                    counts,
                    out=np.zeros_like(sums),
                    where=counts > 0,
                )
        else:
            values = maxima
        if undefined_as_nan:
            values[counts == 0] = np.nan
        if self.grid_shape is not None and len(self.grid_shape) == 2:
            rows, cols = self._require_regular_2d_grid()
            values = values.reshape((rows, cols))
        values = np.ascontiguousarray(values)
        values.setflags(write=False)
        return values

    def schmid_factor_map(
        self,
        family: Any,
        stress_direction: str | ArrayLike,
    ) -> np.ndarray:
        """Per-point maximum Schmid factor for a slip-system family.

        ``family`` is a `pytex.properties.SlipSystemFamily`; ``stress_direction``
        is a specimen-frame axis (label such as ``"x"`` or an explicit vector).
        The result is reshaped to the map grid when a regular 2-D grid exists.
        """

        stress = _specimen_direction_vector(stress_direction, self.orientations.specimen_frame)
        values = np.asarray(
            family.max_schmid_factor(self.orientations, stress),
            dtype=np.float64,
        )
        if self.grid_shape is not None and len(self.grid_shape) == 2:
            rows, cols = self._require_regular_2d_grid()
            values = values.reshape((rows, cols))
        values = np.ascontiguousarray(values)
        values.setflags(write=False)
        return values

    def taylor_factor_map(
        self,
        family: Any,
        *,
        tension_axis: str | ArrayLike = "z",
        strain_tensor: ArrayLike | None = None,
    ) -> np.ndarray:
        """Per-point full-constraint Taylor factor for a slip-system family.

        ``family`` is a `pytex.properties.SlipSystemFamily`. Provide either a
        ``tension_axis`` (specimen-frame label or vector, default ``"z"``) for
        uniaxial tension or an explicit deviatoric ``strain_tensor``. The result
        is reshaped to the map grid when a regular 2-D grid exists.
        """

        from pytex.properties.taylor import taylor_factors

        if strain_tensor is not None:
            values = np.asarray(
                taylor_factors(family, self.orientations, strain_tensor=strain_tensor),
                dtype=np.float64,
            )
        else:
            axis = _specimen_direction_vector(tension_axis, self.orientations.specimen_frame)
            values = np.asarray(
                taylor_factors(family, self.orientations, tension_axis=axis),
                dtype=np.float64,
            )
        if self.grid_shape is not None and len(self.grid_shape) == 2:
            rows, cols = self._require_regular_2d_grid()
            values = values.reshape((rows, cols))
        values = np.ascontiguousarray(values)
        values.setflags(write=False)
        return values

    def _representative_orientation_index(
        self,
        member_indices: np.ndarray,
        *,
        symmetry_aware: bool,
    ) -> int:
        if member_indices.size == 1:
            return int(member_indices[0])
        # Representative = member with the least total disorientation to the
        # others. The row sums are accumulated in blocks, so a large grain never
        # allocates an (n, n) matrix, and members tied to within floating-point
        # noise resolve to the lowest index rather than to whatever the
        # summation order happened to produce.
        members = self._same_phase_members(member_indices, symmetry_aware=symmetry_aware)
        best = _disorientation_medoid_index(members, symmetry_aware=symmetry_aware)
        return int(member_indices[best])

    def _segmentation_from_labels(
        self,
        labels: np.ndarray,
        *,
        max_misorientation_deg: float,
        symmetry_aware: bool,
        connectivity: int,
    ) -> GrainSegmentation:
        labels_array = np.asarray(labels, dtype=np.int64)
        if labels_array.shape != (len(self.orientations),):
            raise ValueError("labels must contain one entry per orientation.")
        unique_labels, inverse = np.unique(labels_array, return_inverse=True)
        # One sort splits the map into per-grain member lists. Scanning the
        # whole label array once per grain instead would cost points x grains,
        # which on a real scan of thousands of grains is the whole map many
        # times over.
        order = np.argsort(inverse, kind="stable")
        boundaries = np.cumsum(np.bincount(inverse, minlength=unique_labels.size))
        starts = np.concatenate(([0], boundaries[:-1]))
        relabeled = np.empty_like(labels_array)
        grains: list[Grain] = []
        for grain_id in range(unique_labels.size):
            member_indices = np.ascontiguousarray(
                order[starts[grain_id] : boundaries[grain_id]], dtype=np.int64
            )
            relabeled[member_indices] = grain_id
            reference_index = self._representative_orientation_index(
                member_indices,
                symmetry_aware=symmetry_aware,
            )
            grains.append(
                Grain(
                    grain_id=grain_id,
                    member_indices=member_indices,
                    mean_coordinate=np.mean(self.coordinates[member_indices], axis=0),
                    reference_orientation_index=reference_index,
                    provenance=self.provenance,
                )
            )
        return GrainSegmentation(
            crystal_map=self,
            labels=relabeled,
            grains=tuple(grains),
            max_misorientation_deg=max_misorientation_deg,
            connectivity=connectivity,
            symmetry_aware=symmetry_aware,
            provenance=self.provenance,
        )

    def segment_grains(
        self,
        *,
        max_misorientation_deg: float,
        symmetry_aware: bool = True,
        connectivity: int | None = None,
    ) -> GrainSegmentation:
        """Group measurement points into grains by neighbour misorientation.

        Purpose
        -------
        Turn a point-wise orientation map into the grain objects that
        microstructural statistics need — sizes, shapes, boundaries, and grain
        averages all follow from this segmentation.

        Method
        ------
        Union-find over the first-shell neighbour graph: two neighbouring points
        join the same grain when their misorientation is at or below
        ``max_misorientation_deg``. This is the standard flood-fill
        segmentation; it merges points connected by a chain of small steps, so a
        grain with a continuous gradient can exceed the threshold end to end.
        Pairs across a phase boundary are never joined.

        Parameters
        ----------
        max_misorientation_deg : float
            The grain-boundary criterion. Conventionally 5-15 degrees; the value
            determines whether subgrains are resolved as separate grains.
        symmetry_aware : bool
            Use disorientation rather than raw rotation angle (default).
        connectivity : int
            ``4`` or ``8`` on a rectangular grid, ``6`` on a hexagonal grid;
            omitted to use the natural topology.

        Returns
        -------
        GrainSegmentation
            Grain labels, grain objects, and the settings used, so downstream
            metrics inherit the same conventions.
        """

        if max_misorientation_deg < 0.0:
            raise ValueError("max_misorientation_deg must be non-negative.")
        count = len(self.orientations)
        graph = self.neighbor_graph(connectivity=connectivity, order=1)
        neighbor_pairs = graph.pairs
        same_phase = self._same_phase_pair_mask(neighbor_pairs)
        neighbor_pairs = neighbor_pairs[same_phase]

        joined = np.empty((0, 2), dtype=np.int64)
        if neighbor_pairs.size:
            angles_deg = np.rad2deg(
                self._pair_misorientation_rad(neighbor_pairs, symmetry_aware=symmetry_aware)
            )
            joined = neighbor_pairs[
                np.isfinite(angles_deg) & (angles_deg <= max_misorientation_deg)
            ]

        return self._segmentation_from_labels(
            _connected_grain_labels(count, joined),
            max_misorientation_deg=max_misorientation_deg,
            symmetry_aware=symmetry_aware,
            connectivity=graph.connectivity,
        )
