"""Reflection families, kinematic spots, patterns, and the results of indexing.

Private part of :mod:`pytex.diffraction.models`, which re-exports its public names.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from pytex.core._arrays import (
    as_float_array,
    as_int_array,
)
from pytex.core.lattice import (
    Phase,
)
from pytex.core.orientation import Orientation
from pytex.core.provenance import ProvenanceRecord

if TYPE_CHECKING:
    pass
from pytex.diffraction._diffraction_geometry import DiffractionGeometry

if TYPE_CHECKING:
    from pytex.diffraction._diffraction_simulation import KinematicSimulation


@dataclass(frozen=True, slots=True)
class ReflectionFamily:
    """A group of symmetry-equivalent reflections in a simulation.

    Purpose
    -------
    Symmetry-equivalent reflections carry the same structure factor and
    d-spacing, so they succeed or fail together. Grouping them lets an
    indexing report say *which family* went unmatched, which distinguishes a
    wrong centring or wrong phase from a wrong orientation.

    Attributes
    ----------
    representative_miller_indices : np.ndarray
        The family's representative ``(hkl)``.
    member_miller_indices : np.ndarray
        ``(m, 3)`` all members of the family.
    representative_spot_index : int
    spot_indices : np.ndarray
        Indices of the simulated spots belonging to this family.
    multiplicity : int
        Family size; strictly positive.
    total_intensity : float
        Summed intensity over the family's spots.
    """

    representative_miller_indices: np.ndarray
    member_miller_indices: np.ndarray
    representative_spot_index: int
    spot_indices: np.ndarray
    multiplicity: int
    total_intensity: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "representative_miller_indices",
            as_int_array(self.representative_miller_indices, shape=(3,)),
        )
        object.__setattr__(
            self,
            "member_miller_indices",
            as_int_array(self.member_miller_indices, shape=(None, 3)),
        )
        object.__setattr__(self, "spot_indices", as_int_array(self.spot_indices, shape=(None,)))
        if self.multiplicity <= 0:
            raise ValueError("ReflectionFamily.multiplicity must be positive.")
        if (
            self.spot_indices.shape[0] == 0
            or self.spot_indices.shape[0] > self.member_miller_indices.shape[0]
        ):
            raise ValueError(
                "ReflectionFamily.spot_indices must contain between one and "
                "the full set of member indices."
            )
        if not np.isfinite(self.total_intensity) or self.total_intensity < 0.0:
            raise ValueError("ReflectionFamily.total_intensity must be finite and non-negative.")


@dataclass(frozen=True, slots=True)
class KinematicSpot:
    """One simulated reflection, with its geometry and intensity.

    Attributes
    ----------
    miller_indices : np.ndarray
        The reflection ``(hkl)``.
    reciprocal_vector_lab : np.ndarray
        ``g`` in the laboratory frame, in inverse angstroms.
    outgoing_direction_lab : np.ndarray
        Unit diffracted-beam direction.
    detector_coordinates_px : np.ndarray
        Where the beam meets the detector.
    excitation_error_inv_angstrom : float
        Distance from the Ewald sphere. Zero is exact Bragg; the further from
        zero, the weaker the reflection.
    intensity : float
        Kinematic intensity, relative and not absolute.
    two_theta_rad, azimuth_rad : float
        Detector polar coordinates of the spot.
    on_detector : bool
        Whether the beam intersects the detector plane at all.
    accepted_by_mask : bool
        Whether it also falls inside the acceptance mask.
    family_id : int, optional
        Index into the simulation's reflection families.
    """

    miller_indices: np.ndarray
    reciprocal_vector_lab: np.ndarray
    outgoing_direction_lab: np.ndarray
    detector_coordinates_px: np.ndarray
    excitation_error_inv_angstrom: float
    intensity: float
    two_theta_rad: float
    azimuth_rad: float
    on_detector: bool
    accepted_by_mask: bool = True
    family_id: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "miller_indices", as_int_array(self.miller_indices, shape=(3,)))
        object.__setattr__(
            self,
            "reciprocal_vector_lab",
            as_float_array(self.reciprocal_vector_lab, shape=(3,)),
        )
        object.__setattr__(
            self,
            "outgoing_direction_lab",
            as_float_array(self.outgoing_direction_lab, shape=(3,)),
        )
        object.__setattr__(
            self,
            "detector_coordinates_px",
            as_float_array(self.detector_coordinates_px, shape=(2,)),
        )
        if np.any(~np.isfinite(self.reciprocal_vector_lab)):
            raise ValueError("KinematicSpot.reciprocal_vector_lab must be finite.")
        if np.any(~np.isfinite(self.outgoing_direction_lab)):
            raise ValueError("KinematicSpot.outgoing_direction_lab must be finite.")
        if not np.isfinite(self.excitation_error_inv_angstrom):
            raise ValueError("KinematicSpot.excitation_error_inv_angstrom must be finite.")
        if not np.isfinite(self.intensity) or self.intensity < 0.0:
            raise ValueError("KinematicSpot.intensity must be finite and non-negative.")
        if not np.isfinite(self.two_theta_rad) or self.two_theta_rad < 0.0:
            raise ValueError("KinematicSpot.two_theta_rad must be finite and non-negative.")
        if not np.isfinite(self.azimuth_rad):
            raise ValueError("KinematicSpot.azimuth_rad must be finite.")
        if self.accepted_by_mask and not self.on_detector:
            raise ValueError(
                "KinematicSpot.accepted_by_mask cannot be true for off-detector spots."
            )
        if self.on_detector:
            if np.any(~np.isfinite(self.detector_coordinates_px)):
                raise ValueError(
                    "KinematicSpot.detector_coordinates_px must be finite for on-detector spots."
                )


@dataclass(frozen=True, slots=True)
class DiffractionPattern:
    """A measured diffraction pattern: spot positions and intensities.

    Purpose
    -------
    The observation side of indexing. Because it carries its geometry and
    phase, the detector coordinates can be converted to scattering vectors
    and angles without the caller restating the experiment.

    Attributes
    ----------
    coordinates_px : np.ndarray
        ``(n, 2)`` detected positions in detector pixels.
    intensities : np.ndarray
        ``(n,)`` intensities; must be finite and non-negative.
    geometry : DiffractionGeometry
    phase : Phase
    orientation : Orientation, optional
        When known; its frames and phase are checked against the geometry
        and phase rather than assumed compatible.
    provenance : ProvenanceRecord, optional
    """

    coordinates_px: np.ndarray
    intensities: np.ndarray
    geometry: DiffractionGeometry
    phase: Phase
    orientation: Orientation | None = None
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        coordinates = as_float_array(self.coordinates_px, shape=(None, 2))
        intensities = as_float_array(self.intensities, shape=(coordinates.shape[0],))
        if np.any(~np.isfinite(intensities)) or np.any(intensities < 0.0):
            raise ValueError("DiffractionPattern intensities must be finite and non-negative.")
        if self.orientation is not None:
            if self.orientation.specimen_frame != self.geometry.specimen_frame:
                raise ValueError(
                    "DiffractionPattern.orientation.specimen_frame must match "
                    "geometry.specimen_frame."
                )
            if self.orientation.crystal_frame != self.phase.crystal_frame:
                raise ValueError(
                    "DiffractionPattern.orientation.crystal_frame must match phase.crystal_frame."
                )
            if self.orientation.phase is not None and self.orientation.phase != self.phase:
                raise ValueError("DiffractionPattern.orientation.phase must match phase.")
        object.__setattr__(self, "coordinates_px", coordinates)
        object.__setattr__(self, "intensities", intensities)

    def detector_coordinates_mm(self) -> np.ndarray:
        """Detector-plane offsets of the observed spots, in millimetres."""

        return self.geometry.detector_coordinates_mm(self.coordinates_px)

    def outgoing_directions_lab(self) -> np.ndarray:
        """Unit scattered-beam directions of the observed spots, in the lab frame."""

        return self.geometry.outgoing_directions_lab(self.coordinates_px)

    def scattering_vectors_lab(self) -> np.ndarray:
        """Scattering vectors ``q`` of the observed spots, in inverse angstroms.

        These are the measured reciprocal-space positions that indexing compares
        against computed reciprocal-lattice vectors.
        """

        return self.geometry.scattering_vectors_lab(self.coordinates_px)

    def two_theta_rad(self) -> np.ndarray:
        """Scattering angles ``2*theta`` of the observed spots, in radians."""

        return self.geometry.two_theta_rad(self.coordinates_px)

    def azimuth_rad(self) -> np.ndarray:
        """Azimuthal angles of the observed spots about the beam, in radians."""

        return self.geometry.azimuth_rad(self.coordinates_px)

    def cluster_observations(
        self, *, max_distance_px: float = 5.0
    ) -> tuple[DetectedSpotCluster, ...]:
        """Group nearby detections into spot clusters.

        Purpose
        -------
        A measured spot usually appears as several detections. Indexing needs
        one position per physical reflection, so detections within
        ``max_distance_px`` of one another are merged by single-linkage
        clustering and reduced to an intensity-weighted centroid — sub-pixel
        accurate, and robust to asymmetric spot shapes.

        Parameters
        ----------
        max_distance_px : float
            Linkage radius. Too large merges genuinely distinct reflections;
            too small splits one spot into several.

        Returns
        -------
        tuple of DetectedSpotCluster
            Each carrying its member detection indices, weighted centre, and
            total intensity. Clusters of zero total intensity fall back to the
            unweighted centroid.
        """

        if max_distance_px <= 0.0:
            raise ValueError("max_distance_px must be strictly positive.")
        unassigned = set(range(self.coordinates_px.shape[0]))
        clusters: list[DetectedSpotCluster] = []
        cluster_id = 0
        while unassigned:
            seed = min(unassigned)
            members = {seed}
            frontier = [seed]
            unassigned.remove(seed)
            while frontier:
                current = frontier.pop()
                current_coordinate = self.coordinates_px[current]
                close_indices = [
                    candidate
                    for candidate in list(unassigned)
                    if np.linalg.norm(self.coordinates_px[candidate] - current_coordinate)
                    <= max_distance_px
                ]
                for candidate in close_indices:
                    unassigned.remove(candidate)
                    members.add(candidate)
                    frontier.append(candidate)
            member_indices = np.array(sorted(members), dtype=np.int64)
            weights = self.intensities[member_indices]
            if np.isclose(float(np.sum(weights)), 0.0):
                center = np.mean(self.coordinates_px[member_indices], axis=0)
            else:
                center = np.average(self.coordinates_px[member_indices], axis=0, weights=weights)
            clusters.append(
                DetectedSpotCluster(
                    cluster_id=cluster_id,
                    member_indices=member_indices,
                    center_px=center,
                    total_intensity=float(np.sum(weights)),
                )
            )
            cluster_id += 1
        return tuple(clusters)


@dataclass(frozen=True, slots=True)
class DetectedSpotCluster:
    """A group of detections merged into one observed reflection.

    Purpose
    -------
    A measured spot usually appears as several detections. Indexing needs one
    position per physical reflection, so detections are clustered and reduced
    to an intensity-weighted centroid — sub-pixel accurate and robust to
    asymmetric spot shapes.

    Attributes
    ----------
    cluster_id : int
    member_indices : np.ndarray
        Indices of the detections merged; must be non-empty.
    center_px : np.ndarray
        Intensity-weighted centre.
    total_intensity : float
        Summed intensity; finite and non-negative.
    """

    cluster_id: int
    member_indices: np.ndarray
    center_px: np.ndarray
    total_intensity: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "member_indices", as_int_array(self.member_indices, shape=(None,)))
        object.__setattr__(self, "center_px", as_float_array(self.center_px, shape=(2,)))
        if self.member_indices.size == 0:
            raise ValueError("DetectedSpotCluster.member_indices must be non-empty.")
        if not np.isfinite(self.total_intensity) or self.total_intensity < 0.0:
            raise ValueError("DetectedSpotCluster.total_intensity must be finite and non-negative.")


@dataclass(frozen=True, slots=True)
class SpotAssignment:
    """A match between one observed spot cluster and one simulated reflection.

    Attributes
    ----------
    observed_cluster_id : int
    simulated_spot_index : int
    residual_px : float
        Detector-plane distance between the two; finite and non-negative.
        This is the per-spot accuracy of the indexing solution.
    family_id : int, optional
        The reflection family the matched spot belongs to.
    """

    observed_cluster_id: int
    simulated_spot_index: int
    residual_px: float
    family_id: int | None = None

    def __post_init__(self) -> None:
        if self.observed_cluster_id < 0:
            raise ValueError("SpotAssignment.observed_cluster_id must be non-negative.")
        if self.simulated_spot_index < 0:
            raise ValueError("SpotAssignment.simulated_spot_index must be non-negative.")
        if not np.isfinite(self.residual_px) or self.residual_px < 0.0:
            raise ValueError("SpotAssignment.residual_px must be finite and non-negative.")


@dataclass(frozen=True, slots=True)
class IndexingCandidate:
    """One indexing solution, with everything needed to judge it.

    Purpose
    -------
    Reports not only the matches but both unmatched sets — observed clusters
    with no reflection, and predicted reflections with no observation. Those
    are as diagnostic as the matches: unexplained observations suggest a
    wrong phase or a second grain, while unobserved predictions suggest wrong
    centring or an intensity cut-off set too low.

    Attributes
    ----------
    pattern : DiffractionPattern
        The observation.
    simulation : KinematicSimulation
        The prediction being tested.
    observation_clusters : tuple of DetectedSpotCluster
    matches : tuple of SpotAssignment
    unmatched_observed_cluster_ids : np.ndarray
    unmatched_simulated_spot_indices : np.ndarray
    """

    pattern: DiffractionPattern
    simulation: KinematicSimulation
    observation_clusters: tuple[DetectedSpotCluster, ...]
    matches: tuple[SpotAssignment, ...]
    unmatched_observed_cluster_ids: np.ndarray
    unmatched_simulated_spot_indices: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "observation_clusters", tuple(self.observation_clusters))
        object.__setattr__(self, "matches", tuple(self.matches))
        object.__setattr__(
            self,
            "unmatched_observed_cluster_ids",
            as_int_array(self.unmatched_observed_cluster_ids, shape=(None,)),
        )
        object.__setattr__(
            self,
            "unmatched_simulated_spot_indices",
            as_int_array(self.unmatched_simulated_spot_indices, shape=(None,)),
        )

    @property
    def match_fraction(self) -> float:
        """Fraction of observed spot clusters that received an assignment.

        In ``[0, 1]``; ``0.0`` when there were no observations. The recall side
        of indexing quality.
        """

        if not self.observation_clusters:
            return 0.0
        return float(len(self.matches) / len(self.observation_clusters))

    @property
    def mean_residual_px(self) -> float:
        """Mean detector-plane residual of the assigned spots, in pixels.

        ``inf`` when nothing matched, so an empty solution never wins a
        smallest-residual comparison. The precision side of indexing quality.
        """

        if not self.matches:
            return np.inf
        return float(np.mean([match.residual_px for match in self.matches]))

    @property
    def score(self) -> float:
        """Combined indexing quality in ``[0, 1]``, larger is better.

        ``match_fraction / (1 + mean_residual_px)``: a solution must both explain
        many observed spots and place them accurately. A high match fraction
        with poor residuals, or tight residuals on a handful of spots, both
        score low. This is a heuristic ranking score, not a likelihood.
        """

        if not self.matches:
            return 0.0
        residual_penalty = 1.0 / (1.0 + self.mean_residual_px)
        return float(self.match_fraction * residual_penalty)

    def family_reports(self) -> tuple[FamilyIndexingReport, ...]:
        """Per-reflection-family breakdown of this indexing solution.

        Purpose
        -------
        An overall score hides *which* reflections were explained. Reporting per
        symmetry family exposes the diagnostic pattern — for example a family
        systematically unmatched, which points to a wrong centring assumption or
        a wrong phase rather than to a wrong orientation.

        Returns
        -------
        tuple of FamilyIndexingReport
            One entry per simulated family, with matched counts, matched
            fraction, total family intensity, and mean residual. Empty when the
            simulation carried no family grouping.
        """

        if not self.simulation.reflection_families:
            return ()
        matches_by_family: dict[int, list[SpotAssignment]] = {}
        for match in self.matches:
            if match.family_id is None:
                continue
            matches_by_family.setdefault(match.family_id, []).append(match)
        reports: list[FamilyIndexingReport] = []
        for family_id, family in enumerate(self.simulation.reflection_families):
            family_matches = matches_by_family.get(family_id, [])
            observed_cluster_ids = np.array(
                [match.observed_cluster_id for match in family_matches],
                dtype=np.int64,
            )
            mean_residual_px = (
                float(np.mean([match.residual_px for match in family_matches]))
                if family_matches
                else np.inf
            )
            simulated_spot_count = int(family.spot_indices.shape[0])
            reports.append(
                FamilyIndexingReport(
                    family_id=family_id,
                    representative_miller_indices=family.representative_miller_indices,
                    multiplicity=family.multiplicity,
                    simulated_spot_count=simulated_spot_count,
                    matched_spot_count=len(family_matches),
                    matched_fraction=float(
                        len(family_matches) / simulated_spot_count if simulated_spot_count else 0.0
                    ),
                    total_family_intensity=family.total_intensity,
                    mean_residual_px=mean_residual_px,
                    observed_cluster_ids=observed_cluster_ids,
                )
            )
        return tuple(reports)


@dataclass(frozen=True, slots=True)
class OrientationIndexingCandidate:
    """One candidate orientation together with its indexing solution.

    The unit that :meth:`KinematicSimulation.rank_orientation_candidates`
    sorts, pairing the trial orientation with the quality of the pattern
    match it produced.

    Attributes
    ----------
    orientation_index : int
        Position in the candidate list.
    orientation : Orientation
    indexing : IndexingCandidate
    """

    orientation_index: int
    orientation: Orientation
    indexing: IndexingCandidate

    @property
    def score(self) -> float:
        """Indexing quality of this orientation candidate; see
        :attr:`IndexingCandidate.score`.
        """

        return self.indexing.score


@dataclass(frozen=True, slots=True)
class FamilyIndexingReport:
    """How one reflection family fared in an indexing solution.

    Purpose
    -------
    The per-family breakdown that an overall score hides. A family
    systematically unmatched — high simulated count, zero matches — points to
    a wrong centring assumption or a wrong phase, not to a wrong orientation.

    Attributes
    ----------
    family_id : int
    representative_miller_indices : np.ndarray
    multiplicity : int
    simulated_spot_count : int
    matched_spot_count : int
    matched_fraction : float
    total_family_intensity : float
        Strong families that go unmatched are the informative ones.
    mean_residual_px : float
        ``inf`` when nothing in the family matched.
    observed_cluster_ids : np.ndarray
    """

    family_id: int
    representative_miller_indices: np.ndarray
    multiplicity: int
    simulated_spot_count: int
    matched_spot_count: int
    matched_fraction: float
    total_family_intensity: float
    mean_residual_px: float
    observed_cluster_ids: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "representative_miller_indices",
            as_int_array(self.representative_miller_indices, shape=(3,)),
        )
        object.__setattr__(
            self,
            "observed_cluster_ids",
            as_int_array(self.observed_cluster_ids, shape=(None,)),
        )
        if self.family_id < 0:
            raise ValueError("FamilyIndexingReport.family_id must be non-negative.")
        if self.multiplicity <= 0:
            raise ValueError("FamilyIndexingReport.multiplicity must be positive.")
        if self.simulated_spot_count <= 0:
            raise ValueError("FamilyIndexingReport.simulated_spot_count must be positive.")
        if self.matched_spot_count < 0 or self.matched_spot_count > self.simulated_spot_count:
            raise ValueError(
                "FamilyIndexingReport.matched_spot_count must lie between "
                "zero and simulated_spot_count."
            )
        if not np.isfinite(self.matched_fraction) or not (0.0 <= self.matched_fraction <= 1.0):
            raise ValueError("FamilyIndexingReport.matched_fraction must lie in [0, 1].")
        if not np.isfinite(self.total_family_intensity) or self.total_family_intensity < 0.0:
            raise ValueError(
                "FamilyIndexingReport.total_family_intensity must be finite and non-negative."
            )
        if not np.isfinite(self.mean_residual_px) and self.matched_spot_count > 0:
            raise ValueError(
                "FamilyIndexingReport.mean_residual_px must be finite when matches exist."
            )


@dataclass(frozen=True, slots=True)
class OrientationRefinementResult:
    """The outcome of a local orientation refinement, with its search history.

    Purpose
    -------
    Records not just the refined orientation but how it was reached — how
    many candidates were evaluated, over how many iterations, and how the
    search window shrank — so convergence can be inspected rather than
    assumed. Refinement is a local search: it improves a good estimate and
    cannot recover from a wrong one.

    Attributes
    ----------
    seed_orientation : Orientation
        The starting estimate.
    refined_candidate : OrientationIndexingCandidate
        The best solution found.
    evaluated_candidates : int
    iterations : int
    initial_search_half_width_deg : float
    final_step_deg : float
        The final angular step, which bounds the achieved precision.
    """

    seed_orientation: Orientation
    refined_candidate: OrientationIndexingCandidate
    evaluated_candidates: int
    iterations: int
    initial_search_half_width_deg: float
    final_step_deg: float

    def __post_init__(self) -> None:
        if self.evaluated_candidates <= 0:
            raise ValueError("OrientationRefinementResult.evaluated_candidates must be positive.")
        if self.iterations <= 0:
            raise ValueError("OrientationRefinementResult.iterations must be positive.")
        if self.initial_search_half_width_deg < 0.0:
            raise ValueError(
                "OrientationRefinementResult.initial_search_half_width_deg must be non-negative."
            )
        if self.final_step_deg <= 0.0:
            raise ValueError("OrientationRefinementResult.final_step_deg must be positive.")
