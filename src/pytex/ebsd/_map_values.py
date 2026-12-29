"""Map phases, neighbour graphs, grains, boundaries and grain graphs.

The value types a segmentation produces. Private part of
:mod:`pytex.ebsd.models`; import from there.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from pytex.core.frames import ReferenceFrame
from pytex.core.lattice import Phase
from pytex.core.provenance import ProvenanceRecord
from pytex.core.symmetry import SymmetrySpec

if TYPE_CHECKING:
    from pytex.texture import ODF, InversePoleFigure, PoleFigure
from pytex.ebsd._map_helpers import (
    _BOUNDARY_ANGLE_ROUNDOFF_DEG,
    _canonical_phase_name,
    _readonly_float_array,
    _readonly_int_array,
    _relative_rotation_matrices,
)

if TYPE_CHECKING:
    from pytex.ebsd._map_segmentation import GrainSegmentation


@dataclass(frozen=True, slots=True)
class CrystalMapPhase:
    """One phase declared in a crystal map.

    Purpose
    -------
    Vendor files routinely name a phase and give its point group without a
    full crystal structure. This type accommodates that: symmetry is
    required, a full :class:`~pytex.core.lattice.Phase` is optional, and
    either is enough to resolve the crystal frame.

    Attributes
    ----------
    phase_id : int
        Non-negative identifier, as used in the file.
    name : str
        Canonical phase name.
    symmetry : SymmetrySpec
        Required, and its reference frame must be set — phase-resolved maps
        cannot reduce orientations without it.
    phase : Phase, optional
        The full structure, when available. Its name and symmetry are checked
        against this entry rather than assumed to agree.
    aliases : tuple of str
        Alternative names, for matching against other systems' naming.
    provenance : ProvenanceRecord, optional
    """

    phase_id: int
    name: str
    symmetry: SymmetrySpec
    phase: Phase | None = None
    aliases: tuple[str, ...] = ()
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        normalized_name = _canonical_phase_name(self.name)
        if self.phase_id < 0:
            raise ValueError("CrystalMapPhase.phase_id must be non-negative.")
        if self.symmetry.reference_frame is None:
            raise ValueError(
                "CrystalMapPhase.symmetry.reference_frame must be set for phase-resolved maps."
            )
        if self.phase is not None:
            if self.phase.name != normalized_name and normalized_name not in self.phase.aliases:
                raise ValueError(
                    "CrystalMapPhase.name must match phase.name or one of phase.aliases."
                )
            if self.phase.symmetry != self.symmetry:
                raise ValueError(
                    "CrystalMapPhase.phase.symmetry must match CrystalMapPhase.symmetry."
                )
            if self.phase.crystal_frame != self.symmetry.reference_frame:
                raise ValueError(
                    "CrystalMapPhase.phase.crystal_frame must match symmetry.reference_frame."
                )
        object.__setattr__(self, "name", normalized_name)
        object.__setattr__(
            self,
            "aliases",
            tuple(_canonical_phase_name(alias) for alias in self.aliases),
        )

    @property
    def crystal_frame(self) -> ReferenceFrame:
        """The crystal-domain reference frame of this map phase.

        Taken from the full :class:`~pytex.core.lattice.Phase` when one is
        attached, otherwise from the symmetry specification. A map phase can
        exist without a full phase — vendor files often name a phase and give
        its point group but no lattice — so this property is the single place
        that resolves which frame applies.
        """

        if self.phase is not None:
            return self.phase.crystal_frame
        return cast(ReferenceFrame, self.symmetry.reference_frame)

    @property
    def point_group(self) -> str:
        """The Hermann-Mauguin point-group symbol of this map phase."""

        return self.symmetry.point_group

    def matches(self, selector: int | str | Phase | CrystalMapPhase) -> bool:
        """Whether this map phase is the one a selector refers to.

        Purpose
        -------
        EBSD workflows identify a phase in whichever way is convenient at the
        call site — by the integer phase id in the file, by name, by a
        :class:`~pytex.core.lattice.Phase`, or by another
        :class:`CrystalMapPhase`. This resolves all four to one boolean so
        callers need not branch on the selector type.

        Parameters
        ----------
        selector : int, str, Phase, or CrystalMapPhase
            An integer matches ``phase_id``; a string matches the canonical
            name or any registered alias; a ``Phase`` matches the attached phase
            when there is one, and otherwise falls back to name/alias matching;
            a ``CrystalMapPhase`` matches on ``phase_id``.
        """

        if isinstance(selector, CrystalMapPhase):
            return selector.phase_id == self.phase_id
        if isinstance(selector, Phase):
            if self.phase is not None:
                return self.phase == selector
            return selector.name == self.name or selector.name in self.aliases
        if isinstance(selector, int):
            return self.phase_id == selector
        normalized = selector.strip()
        return normalized == self.name or normalized in self.aliases


@dataclass(frozen=True, slots=True)
class CoordinateNeighborGraph:
    """Which measurement points count as neighbours, and how far apart they are.

    Purpose
    -------
    The neighbourhood definition that KAM, grain segmentation, boundary
    extraction, and smoothing all share, so the definition lives in one place
    rather than being re-derived per metric.

    Attributes
    ----------
    pairs : np.ndarray
        ``(m, 2)`` unique unordered index pairs.
    distances : np.ndarray
        ``(m,)`` distances between the paired points.
    connectivity : int
        ``4`` (square edges), ``6`` (hexagonal first shell), or ``8``
        (square edges and corners).
    order : int
        Neighbour shell; ``1`` is nearest neighbours.
    mode : str
        How the pairs were built: ``"regular_grid"`` for the vectorized grid
        construction, ``"hexagonal_grid"`` for staggered logical rows,
        ``"coordinate_lattice"`` for rectangular contacts between observed
        cells, or ``"coordinate_radius"`` for the distance-based fallback.
    max_distance : float, optional
        Radius cut-off, when the coordinate-radius path was used.
    """

    pairs: np.ndarray
    distances: np.ndarray
    connectivity: int
    order: int
    mode: str
    max_distance: float | None = None

    def __post_init__(self) -> None:
        pairs = _readonly_int_array(
            self.pairs,
            shape=(None, 2),
            name="CoordinateNeighborGraph.pairs",
        )
        distances = _readonly_float_array(
            self.distances,
            shape=(pairs.shape[0],),
            name="CoordinateNeighborGraph.distances",
        )
        if self.connectivity not in {4, 6, 8}:
            raise ValueError("CoordinateNeighborGraph.connectivity must be 4, 6, or 8.")
        if self.order <= 0:
            raise ValueError("CoordinateNeighborGraph.order must be strictly positive.")
        if self.max_distance is not None and self.max_distance <= 0.0:
            raise ValueError("CoordinateNeighborGraph.max_distance must be positive when provided.")
        if self.mode not in {
            "regular_grid", "hexagonal_grid", "coordinate_lattice", "coordinate_radius"
        }:
            raise ValueError(
                "CoordinateNeighborGraph.mode must be 'regular_grid', 'hexagonal_grid', "
                "'coordinate_lattice', or 'coordinate_radius'."
            )
        object.__setattr__(self, "pairs", pairs)
        object.__setattr__(self, "distances", distances)


@dataclass(frozen=True, slots=True)
class TextureReport:
    """A complete texture characterization computed under one set of choices.

    Purpose
    -------
    Bundles the ODF with its pole figures and inverse pole figures, all
    produced from the same weighting, kernel, and symmetry assumptions — so
    the parts of a texture description cannot drift apart in conventions.

    Attributes
    ----------
    odf : ODF
    pole_figures : tuple of PoleFigure
    inverse_pole_figures : tuple of InversePoleFigure
    odf_figure, pole_figure_figures, inverse_pole_figure_figures : optional
        Rendered Matplotlib figures, present only when plotting was
        requested; the numerical products never depend on them.
    provenance : ProvenanceRecord, optional
    """

    odf: ODF
    pole_figures: tuple[PoleFigure, ...] = ()
    inverse_pole_figures: tuple[InversePoleFigure, ...] = ()
    odf_figure: Any | None = None
    pole_figure_figures: tuple[Any, ...] = ()
    inverse_pole_figure_figures: tuple[Any, ...] = ()
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "pole_figures", tuple(self.pole_figures))
        object.__setattr__(self, "inverse_pole_figures", tuple(self.inverse_pole_figures))
        object.__setattr__(self, "pole_figure_figures", tuple(self.pole_figure_figures))
        object.__setattr__(
            self,
            "inverse_pole_figure_figures",
            tuple(self.inverse_pole_figure_figures),
        )


@dataclass(frozen=True, slots=True)
class FittedEllipse:
    """Second-moment equivalent ellipse of a grain's member pixel positions.

    ``semi_axes`` are ordered major-first (``a >= b``), computed from the
    covariance eigenvalues as ``2 * sqrt(lambda)`` so a uniformly filled
    ellipse recovers its own semi-axes. ``angle_deg`` is the major-axis
    orientation measured counter-clockwise from the map x-axis in [0, 180).
    """

    grain_id: int
    centroid: np.ndarray
    semi_axes: tuple[float, float]
    angle_deg: float
    aspect_ratio: float

    def __post_init__(self) -> None:
        centroid = np.ascontiguousarray(np.asarray(self.centroid, dtype=np.float64))
        centroid.setflags(write=False)
        object.__setattr__(self, "centroid", centroid)
        if self.semi_axes[0] < self.semi_axes[1]:
            raise ValueError("FittedEllipse.semi_axes must be ordered major-axis first.")


@dataclass(frozen=True, slots=True)
class Grain:
    """One segmented grain: its member points and its representative orientation.

    Attributes
    ----------
    grain_id : int
    member_indices : np.ndarray
        Indices of the measurement points in this grain; non-empty.
    mean_coordinate : np.ndarray
        Centroid of the member points.
    reference_orientation_index : int
        The member point chosen as representative. Must belong to
        ``member_indices``; this is the reference GROD is measured against,
        and it is a measured orientation rather than an average.
    provenance : ProvenanceRecord, optional
    """

    grain_id: int
    member_indices: np.ndarray
    mean_coordinate: np.ndarray
    reference_orientation_index: int
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        member_indices = np.asarray(self.member_indices, dtype=np.int64)
        if member_indices.ndim != 1 or member_indices.size == 0:
            raise ValueError("Grain.member_indices must be a non-empty 1D array.")
        if self.reference_orientation_index not in set(int(value) for value in member_indices):
            raise ValueError("Grain.reference_orientation_index must belong to member_indices.")
        mean_coordinate = np.asarray(self.mean_coordinate, dtype=np.float64)
        if mean_coordinate.ndim != 1:
            raise ValueError("Grain.mean_coordinate must be a 1D array.")
        member_indices = np.ascontiguousarray(member_indices)
        member_indices.setflags(write=False)
        mean_coordinate = np.ascontiguousarray(mean_coordinate)
        mean_coordinate.setflags(write=False)
        object.__setattr__(self, "member_indices", member_indices)
        object.__setattr__(self, "mean_coordinate", mean_coordinate)

    @property
    def size(self) -> int:
        """Number of measurement points belonging to this grain.

        A pixel count, not a physical area. For area or diameter in specimen
        units use :meth:`GrainSegmentation.grain_areas` or
        :meth:`GrainSegmentation.grain_equivalent_diameters`, which apply the
        map step sizes.
        """

        return int(self.member_indices.size)


@dataclass(frozen=True, slots=True)
class GrainBoundarySegment:
    """One pixel face separating two grains, with its misorientation.

    Attributes
    ----------
    left_index, right_index : int
        The two measurement points; must be distinct.
    left_grain_id, right_grain_id : int
        Their grains; must be distinct, since a segment by definition
        straddles a boundary.
    misorientation_deg : float
        Non-negative; symmetry-reduced when the segmentation was.
    length : float
        Length of the shared cell face in map coordinate units: ``dx`` or
        ``dy`` on a rectangular grid, the Voronoi face on a hexagonal grid,
        zero for a diagonal (corner-only) contact under 8-connectivity, and the
        centre distance as a proxy on an unstructured map.
    midpoint : np.ndarray
        Face centre, for plotting the boundary network.
    provenance : ProvenanceRecord, optional
    """

    left_index: int
    right_index: int
    left_grain_id: int
    right_grain_id: int
    misorientation_deg: float
    length: float
    midpoint: np.ndarray
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        if self.left_index == self.right_index:
            raise ValueError("GrainBoundarySegment endpoints must be distinct.")
        if self.left_grain_id == self.right_grain_id:
            raise ValueError("GrainBoundarySegment must connect two distinct grains.")
        if self.misorientation_deg < 0.0:
            raise ValueError("GrainBoundarySegment.misorientation_deg must be non-negative.")
        if self.length < 0.0:
            raise ValueError("GrainBoundarySegment.length must be non-negative.")
        midpoint = np.asarray(self.midpoint, dtype=np.float64)
        if midpoint.ndim != 1:
            raise ValueError("GrainBoundarySegment.midpoint must be a 1D array.")
        midpoint = np.ascontiguousarray(midpoint)
        midpoint.setflags(write=False)
        object.__setattr__(self, "midpoint", midpoint)

    def classify(self, *, high_angle_threshold_deg: float = 15.0) -> str:
        """Label this segment ``"high_angle"`` or ``"low_angle"``.

        The 15-degree default threshold is the conventional dividing line
        between low-angle (dislocation-wall) and high-angle boundaries in the
        Read-Shockley picture; it is a convention, not a physical constant, and
        is exposed so it can be set to whatever a study uses. The cutoff is
        inclusive with a 1e-10 degree allowance for numerical round-off.
        """

        if high_angle_threshold_deg < 0.0:
            raise ValueError("high_angle_threshold_deg must be non-negative.")
        cutoff = high_angle_threshold_deg - _BOUNDARY_ANGLE_ROUNDOFF_DEG
        return "high_angle" if self.misorientation_deg >= cutoff else "low_angle"


@dataclass(frozen=True, slots=True)
class GrainBoundaryNetwork:
    """Every boundary segment of a segmentation, with classification thresholds.

    Purpose
    -------
    The raw material for boundary-character statistics: segment
    misorientations, lengths, and the high-angle fraction. Collapse it with
    :meth:`grain_graph` when grain-scale adjacency is what is wanted.

    Attributes
    ----------
    segmentation : GrainSegmentation
        The segmentation the segments came from.
    segments : tuple of GrainBoundarySegment
    min_misorientation_deg : float
        The threshold below which segments were discarded.
    high_angle_threshold_deg : float
        Dividing line between low- and high-angle boundaries; 15 degrees by
        convention, and a convention rather than a physical constant.
    provenance : ProvenanceRecord, optional
    """

    segmentation: GrainSegmentation
    segments: tuple[GrainBoundarySegment, ...]
    min_misorientation_deg: float
    high_angle_threshold_deg: float = 15.0
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        if self.min_misorientation_deg < 0.0:
            raise ValueError("GrainBoundaryNetwork.min_misorientation_deg must be non-negative.")
        if self.high_angle_threshold_deg < 0.0:
            raise ValueError("GrainBoundaryNetwork.high_angle_threshold_deg must be non-negative.")
        object.__setattr__(self, "segments", tuple(self.segments))

    @property
    def count(self) -> int:
        """Number of boundary segments in the network."""

        return len(self.segments)

    @property
    def mean_misorientation_deg(self) -> float:
        """Mean segment misorientation in degrees; ``0.0`` for an empty network.

        Unweighted over segments. Because segments are pixel-face sized, this
        is close to a length-weighted mean on a regular grid, but it is not the
        same statistic on an irregular one.
        """

        if not self.segments:
            return 0.0
        return float(np.mean([segment.misorientation_deg for segment in self.segments]))

    def face_endpoints(self) -> np.ndarray:
        """End points of every segment's shared cell face, shape ``(count, 2, 2)``.

        Purpose
        -------
        Draw a boundary where it is: along the face two neighbouring cells
        share, not along the line joining their centres, which crosses the
        boundary at right angles. Every renderer uses this one construction.

        Method
        ------
        A face is the perpendicular bisector of the two centres, centred on the
        segment midpoint and :attr:`GrainBoundarySegment.length` long, so on a
        rectangular grid a column neighbour's face is one ``dy`` step tall and
        a hexagonal face is the Voronoi side. A corner-only contact has zero
        length and its two end points coincide; renderers may skip it.

        Returns
        -------
        np.ndarray
            ``[segment, end, (x, y)]`` in map coordinates, read-only.
        """

        if not self.segments:
            empty = np.empty((0, 2, 2), dtype=np.float64)
            empty.setflags(write=False)
            return empty
        coordinates = np.asarray(self.segmentation.crystal_map.coordinates, dtype=np.float64)[
            :, :2
        ]
        pairs = np.array(
            [[segment.left_index, segment.right_index] for segment in self.segments],
            dtype=np.int64,
        )
        lengths = np.array([segment.length for segment in self.segments], dtype=np.float64)
        midpoints = np.array(
            [np.asarray(segment.midpoint, dtype=np.float64)[:2] for segment in self.segments]
        )
        joining = coordinates[pairs[:, 1]] - coordinates[pairs[:, 0]]
        norms = np.linalg.norm(joining, axis=1)
        normals = np.column_stack([-joining[:, 1], joining[:, 0]]) / np.where(
            norms > 0.0, norms, 1.0
        )[:, None]
        half = 0.5 * lengths[:, None] * normals
        endpoints = np.ascontiguousarray(np.stack([midpoints - half, midpoints + half], axis=1))
        endpoints.setflags(write=False)
        return endpoints

    @property
    def total_length(self) -> float:
        """Summed length of all boundary segments, in map coordinate units."""

        return float(np.sum([segment.length for segment in self.segments]))

    @property
    def high_angle_count(self) -> int:
        """Number of segments at or above the network's high-angle threshold."""

        return int(
            sum(
                segment.classify(high_angle_threshold_deg=self.high_angle_threshold_deg)
                == "high_angle"
                for segment in self.segments
            )
        )

    def grain_graph(self) -> GrainGraph:
        """Collapse the segment list into a grain-adjacency graph.

        Purpose
        -------
        The segment network is per pixel face; most grain-scale reasoning —
        neighbour queries, CSL classification, parent-grain reconstruction —
        wants one edge per grain pair instead. This groups segments by grain
        pair and summarizes each pair's total length, mean misorientation, and
        high-angle fraction.

        Returns
        -------
        GrainGraph
            Nodes are grain ids, edges are grain pairs, in sorted pair order so
            the graph is reproducible.
        """

        edge_groups: dict[tuple[int, int], list[tuple[int, GrainBoundarySegment]]] = {}
        for index, segment in enumerate(self.segments):
            left_grain_id, right_grain_id = sorted((segment.left_grain_id, segment.right_grain_id))
            edge_key = (left_grain_id, right_grain_id)
            edge_groups.setdefault(edge_key, []).append((index, segment))
        edges: list[GrainGraphEdge] = []
        for edge_key, members in sorted(edge_groups.items()):
            segment_indices = np.array(
                [member_index for member_index, _ in members], dtype=np.int64
            )
            segments = [segment for _, segment in members]
            total_length = float(np.sum([segment.length for segment in segments]))
            mean_misorientation = float(
                np.mean([segment.misorientation_deg for segment in segments])
            )
            high_angle_fraction = float(
                np.mean(
                    [
                        segment.classify(high_angle_threshold_deg=self.high_angle_threshold_deg)
                        == "high_angle"
                        for segment in segments
                    ]
                )
            )
            edges.append(
                GrainGraphEdge(
                    left_grain_id=edge_key[0],
                    right_grain_id=edge_key[1],
                    segment_indices=segment_indices,
                    total_length=total_length,
                    mean_misorientation_deg=mean_misorientation,
                    high_angle_fraction=high_angle_fraction,
                )
            )
        node_grain_ids = np.array(
            [grain.grain_id for grain in self.segmentation.grains], dtype=np.int64
        )
        return GrainGraph(
            segmentation=self.segmentation,
            edges=tuple(edges),
            node_grain_ids=node_grain_ids,
            high_angle_threshold_deg=self.high_angle_threshold_deg,
            provenance=self.provenance,
        )

    def _segment_misorientation_matrices(self) -> np.ndarray:
        matrices = self.segmentation.crystal_map.orientations.as_matrices()
        left = np.array(
            [matrices[segment.left_index] for segment in self.segments], dtype=np.float64
        )
        right = np.array(
            [matrices[segment.right_index] for segment in self.segments], dtype=np.float64
        )
        if left.size == 0:
            return np.empty((0, 3, 3), dtype=np.float64)
        return _relative_rotation_matrices(left, right)

    def _cubic_operators(self) -> np.ndarray:
        crystal_map = self.segmentation.crystal_map
        entries = crystal_map.resolved_phase_entries
        if len(entries) != 1:
            raise ValueError("CSL classification currently supports single-phase cubic maps only.")
        symmetry = entries[0].symmetry
        if symmetry is None or symmetry.point_group not in {"m-3m", "m-3", "432", "23"}:
            raise ValueError(
                "CSL classification requires a cubic crystal symmetry "
                "(point group 23, m-3, 432, or m-3m)."
            )
        return symmetry.operators

    def classify_csl(
        self,
        *,
        theta0_deg: float = 15.0,
        include_sigma1: bool = False,
    ) -> tuple[Any, ...]:
        """Classify each boundary segment against the cubic CSL registry.

        Returns one entry per segment: a ``CSLMatch`` (with the assigned Sigma
        and deviation) or ``None`` when no CSL type fits within the Brandon
        criterion. Requires a single-phase cubic map.
        """

        from pytex.ebsd.csl import classify_misorientations

        matrices = self._segment_misorientation_matrices()
        if matrices.shape[0] == 0:
            return ()
        return tuple(
            classify_misorientations(
                matrices,
                operators=self._cubic_operators(),
                theta0_deg=theta0_deg,
                include_sigma1=include_sigma1,
            )
        )

    def csl_fraction(self, sigma: int, *, theta0_deg: float = 15.0) -> float:
        """Fraction of boundary length classified as the given CSL Sigma."""

        matches = self.classify_csl(theta0_deg=theta0_deg)
        if not matches:
            return 0.0
        total_length = self.total_length
        if total_length <= 0.0:
            return 0.0
        matched_length = sum(
            segment.length
            for segment, match in zip(self.segments, matches, strict=True)
            if match is not None and match.sigma == sigma
        )
        return float(matched_length / total_length)

    def select_csl(
        self, sigma: int, *, theta0_deg: float = 15.0
    ) -> tuple[GrainBoundarySegment, ...]:
        """Return the boundary segments classified as the given CSL Sigma."""

        matches = self.classify_csl(theta0_deg=theta0_deg)
        return tuple(
            segment
            for segment, match in zip(self.segments, matches, strict=True)
            if match is not None and match.sigma == sigma
        )

    def merge_by_csl(self, sigma: int, *, theta0_deg: float = 15.0) -> GrainSegmentation:
        """Merge grains joined by the given CSL boundary type into parent grains.

        Grains connected across a boundary classified as the requested CSL Sigma
        are unioned; a new `GrainSegmentation` is returned in which each such
        connected group carries a single label (an MTEX-style twin-merged parent
        grain). The underlying crystal map is unchanged.
        """

        segmentation = self.segmentation
        grain_ids = [grain.grain_id for grain in segmentation.grains]
        parent = {grain_id: grain_id for grain_id in grain_ids}

        def find(grain_id: int) -> int:
            root = grain_id
            while parent[root] != root:
                root = parent[root]
            while parent[grain_id] != root:
                parent[grain_id], grain_id = root, parent[grain_id]
            return root

        matches = self.classify_csl(theta0_deg=theta0_deg)
        for segment, match in zip(self.segments, matches, strict=True):
            if match is not None and match.sigma == sigma:
                left_root = find(segment.left_grain_id)
                right_root = find(segment.right_grain_id)
                if left_root != right_root:
                    parent[right_root] = left_root
        merged_labels = np.array(
            [find(int(label)) for label in segmentation.labels], dtype=np.int64
        )
        return segmentation.crystal_map._segmentation_from_labels(
            merged_labels,
            max_misorientation_deg=segmentation.max_misorientation_deg,
            symmetry_aware=segmentation.symmetry_aware,
            connectivity=segmentation.connectivity,
        )

    def twin_merge(self, *, theta0_deg: float = 15.0) -> GrainSegmentation:
        """Merge Sigma3-twin-related grains into parent grains."""

        return self.merge_by_csl(3, theta0_deg=theta0_deg)


@dataclass(frozen=True, slots=True)
class GrainGraphEdge:
    """The adjacency between two grains, summarizing their shared boundary.

    Attributes
    ----------
    left_grain_id, right_grain_id : int
        The connected grains; must be distinct.
    segment_indices : np.ndarray
        The boundary segments forming this edge; non-empty.
    total_length : float
        Shared boundary length. This is the natural weight for voting
        algorithms — a long shared boundary is stronger evidence than a
        single shared pixel face.
    mean_misorientation_deg : float
    high_angle_fraction : float
        Fraction of the shared boundary above the high-angle threshold, in
        ``[0, 1]``.
    provenance : ProvenanceRecord, optional
    """

    left_grain_id: int
    right_grain_id: int
    segment_indices: np.ndarray
    total_length: float
    mean_misorientation_deg: float
    high_angle_fraction: float
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        if self.left_grain_id == self.right_grain_id:
            raise ValueError("GrainGraphEdge must connect distinct grains.")
        object.__setattr__(
            self,
            "segment_indices",
            np.ascontiguousarray(np.asarray(self.segment_indices, dtype=np.int64)),
        )
        if self.segment_indices.ndim != 1 or self.segment_indices.size == 0:
            raise ValueError("GrainGraphEdge.segment_indices must be a non-empty 1D array.")
        if self.total_length < 0.0:
            raise ValueError("GrainGraphEdge.total_length must be non-negative.")
        if self.mean_misorientation_deg < 0.0:
            raise ValueError("GrainGraphEdge.mean_misorientation_deg must be non-negative.")
        if not 0.0 <= self.high_angle_fraction <= 1.0:
            raise ValueError("GrainGraphEdge.high_angle_fraction must lie in [0, 1].")

    @property
    def grain_pair(self) -> tuple[int, int]:
        """The ``(left_grain_id, right_grain_id)`` pair this edge connects."""

        return (self.left_grain_id, self.right_grain_id)


@dataclass(frozen=True, slots=True)
class GrainGraph:
    """The grain-adjacency graph of a segmentation.

    Purpose
    -------
    Grain-scale connectivity: one edge per grain pair rather than one per
    pixel face. This is the structure region-growing algorithms iterate on —
    parent-grain reconstruction, twin merging, small-grain absorption.

    Attributes
    ----------
    segmentation : GrainSegmentation
    edges : tuple of GrainGraphEdge
        In sorted grain-pair order, so the graph is reproducible.
    node_grain_ids : np.ndarray
        Grain ids in adjacency-matrix row order. Note that row ``i``
        corresponds to ``node_grain_ids[i]``, not to grain id ``i``.
    high_angle_threshold_deg : float
    provenance : ProvenanceRecord, optional
    """

    segmentation: GrainSegmentation
    edges: tuple[GrainGraphEdge, ...]
    node_grain_ids: np.ndarray
    high_angle_threshold_deg: float
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "edges", tuple(self.edges))
        node_ids = np.ascontiguousarray(np.asarray(self.node_grain_ids, dtype=np.int64))
        if node_ids.ndim != 1:
            raise ValueError("GrainGraph.node_grain_ids must be a 1D array.")
        object.__setattr__(self, "node_grain_ids", node_ids)
        if self.high_angle_threshold_deg < 0.0:
            raise ValueError("GrainGraph.high_angle_threshold_deg must be non-negative.")

    @property
    def edge_count(self) -> int:
        """Number of grain-pair edges in the graph."""

        return len(self.edges)

    @property
    def adjacency_matrix(self) -> np.ndarray:
        """Symmetric 0/1 adjacency matrix over :attr:`node_grain_ids`.

        Row and column ``i`` correspond to ``node_grain_ids[i]``, *not* to grain
        id ``i``. Returned read-only.
        """

        node_index = {int(grain_id): idx for idx, grain_id in enumerate(self.node_grain_ids)}
        matrix = np.zeros((len(self.node_grain_ids), len(self.node_grain_ids)), dtype=np.int64)
        for edge in self.edges:
            left = node_index[int(edge.left_grain_id)]
            right = node_index[int(edge.right_grain_id)]
            matrix[left, right] = 1
            matrix[right, left] = 1
        matrix = np.ascontiguousarray(matrix)
        matrix.setflags(write=False)
        return matrix

    def neighbors(self, grain_id: int) -> np.ndarray:
        """Sorted grain ids adjacent to ``grain_id``.

        Returns an empty array for an isolated grain. This is the primitive that
        region-growing algorithms — parent-grain reconstruction, twin merging,
        small-grain absorption — iterate on.
        """

        neighbors = [
            edge.right_grain_id if edge.left_grain_id == grain_id else edge.left_grain_id
            for edge in self.edges
            if grain_id in edge.grain_pair
        ]
        array = np.asarray(sorted(neighbors), dtype=np.int64)
        array = np.ascontiguousarray(array)
        array.setflags(write=False)
        return array
