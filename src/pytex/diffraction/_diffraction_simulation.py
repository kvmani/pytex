"""Kinematic simulation of a diffraction pattern.

Private part of :mod:`pytex.diffraction.models`, which re-exports its public names.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from pytex.core._arrays import (
    as_float_array,
    normalize_vectors,
)
from pytex.core.lattice import (
    Phase,
    ZoneAxis,
)
from pytex.core.orientation import Orientation, OrientationSet, Rotation
from pytex.core.provenance import ProvenanceRecord

if TYPE_CHECKING:
    pass
from pytex.diffraction._diffraction_geometry import (
    _ZONE_AXIS_ORTHOGONALITY_ATOL,
    DetectorAcceptanceMask,
    DiffractionGeometry,
    _CandidateSpot,
    _kinematic_intensity,
    _reflection_family_key,
)
from pytex.diffraction._diffraction_patterns import (
    DiffractionPattern,
    IndexingCandidate,
    KinematicSpot,
    OrientationIndexingCandidate,
    OrientationRefinementResult,
    ReflectionFamily,
    SpotAssignment,
)


def _require_simulation_settings(
    max_excitation_error_inv_angstrom: float,
    excitation_sigma_inv_angstrom: float,
    foil_thickness_angstrom: float | None,
) -> None:
    """The relrod cut-off is non-negative, the falloff width and any foil thickness positive."""

    if max_excitation_error_inv_angstrom < 0.0:
        raise ValueError("max_excitation_error_inv_angstrom must be non-negative.")
    if excitation_sigma_inv_angstrom <= 0.0:
        raise ValueError("excitation_sigma_inv_angstrom must be strictly positive.")
    if foil_thickness_angstrom is not None and (
        not np.isfinite(foil_thickness_angstrom) or foil_thickness_angstrom <= 0.0
    ):
        raise ValueError(
            "foil_thickness_angstrom must be finite and strictly positive when set."
        )


def _require_orientation_matches(
    orientation: Orientation, phase: Phase, geometry: DiffractionGeometry
) -> None:
    """The orientation is of this phase, from its crystal frame to the geometry's specimen."""

    if orientation.phase is not None and orientation.phase != phase:
        raise ValueError("orientation.phase must match phase when specified.")
    if orientation.crystal_frame != phase.crystal_frame:
        raise ValueError("orientation.crystal_frame must match phase.crystal_frame.")
    if orientation.specimen_frame != geometry.specimen_frame:
        raise ValueError("orientation.specimen_frame must match geometry.specimen_frame.")


def _zone_mask(reciprocal_specimen: np.ndarray, zone_axis: ZoneAxis | None) -> np.ndarray:
    """Which reflections lie in the zone (all of them without a zone axis)."""

    if zone_axis is None:
        return np.ones(reciprocal_specimen.shape[0], dtype=bool)
    zone_dot = reciprocal_specimen @ zone_axis.unit_vector
    zone_scale = np.maximum(1.0, np.linalg.norm(reciprocal_specimen, axis=1))
    in_zone: np.ndarray = np.abs(zone_dot) <= _ZONE_AXIS_ORTHOGONALITY_ATOL * zone_scale
    return in_zone


def _detector_flags(
    geometry: DiffractionGeometry,
    coordinates_px: np.ndarray,
    valid: np.ndarray,
    acceptance_mask: DetectorAcceptanceMask | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Which spots land on the detector, and which of those the acceptance mask accepts."""

    finite = np.all(np.isfinite(coordinates_px), axis=1)
    on_detector = (
        valid
        & finite
        & (coordinates_px[:, 0] >= 0.0)
        & (coordinates_px[:, 0] <= geometry.detector_shape[1] - 1)
        & (coordinates_px[:, 1] >= 0.0)
        & (coordinates_px[:, 1] <= geometry.detector_shape[0] - 1)
    )
    if acceptance_mask is None:
        return on_detector, on_detector
    accepted = (
        np.asarray(acceptance_mask.contains(geometry, coordinates_px), dtype=bool) & on_detector
    )
    return on_detector, accepted


def _candidate_spots(
    geometry: DiffractionGeometry,
    phase: Phase,
    miller_int_all: np.ndarray,
    *,
    orientation: Orientation | None,
    zone_axis: ZoneAxis | None,
    max_excitation_error_inv_angstrom: float,
    intensity_model: str,
    excitation_sigma_inv_angstrom: float,
    foil_thickness_angstrom: float | None,
    acceptance_mask: DetectorAcceptanceMask | None,
) -> list[_CandidateSpot]:
    """Every reflection in the zone and within the relrod cut-off, with where it lands.

    Vectorised over all candidate reflections. Only zone-axis orthogonality and excitation
    error remove reflections; on-detector / acceptance are stored fields, not filters. Geometry
    is batched; the trivial per-reflection intensity and family key are kept in the survivor
    assembly loop for an exact match with the scalar path.
    """

    incident = geometry.incident_wavevector_lab
    incident_magnitude = float(np.linalg.norm(incident))
    reciprocal_basis = phase.lattice.reciprocal_basis().matrix
    reciprocal_crystal = miller_int_all.astype(np.float64) @ reciprocal_basis.T
    if orientation is not None:
        reciprocal_specimen = reciprocal_crystal @ orientation.rotation.as_matrix().T
    else:
        reciprocal_specimen = reciprocal_crystal
    zone_ok = _zone_mask(reciprocal_specimen, zone_axis)
    reciprocal_lab_all = geometry.specimen_vectors_to_lab(reciprocal_specimen)
    outgoing_wavevectors = incident[None, :] + reciprocal_lab_all
    excitation_all = np.linalg.norm(outgoing_wavevectors, axis=1) - incident_magnitude
    excitation_ok = np.abs(excitation_all) <= max_excitation_error_inv_angstrom
    survivors = np.flatnonzero(zone_ok & excitation_ok)
    candidate_spots: list[_CandidateSpot] = []
    if not survivors.size:
        return candidate_spots
    outgoing_directions = normalize_vectors(outgoing_wavevectors[survivors])
    coordinates_px_all, valid_all = geometry.project_directions_to_detector_px(
        outgoing_directions
    )
    basis = geometry.detector_basis_lab
    two_theta_all = np.arccos(
        np.clip(outgoing_directions @ geometry.beam_direction_lab, -1.0, 1.0)
    )
    azimuth_all = np.arctan2(
        outgoing_directions @ basis[:, 1], outgoing_directions @ basis[:, 0]
    )
    on_detector_all, accepted_all = _detector_flags(
        geometry, coordinates_px_all, valid_all, acceptance_mask
    )
    reciprocal_lab_survivors = reciprocal_lab_all[survivors]
    for local, global_index in enumerate(survivors):
        miller_triplet_int = miller_int_all[global_index]
        excitation_error = float(excitation_all[global_index])
        candidate_spots.append(
            {
                "miller_indices": miller_triplet_int,
                "reciprocal_vector_lab": reciprocal_lab_survivors[local],
                "outgoing_direction_lab": outgoing_directions[local],
                "detector_coordinates_px": coordinates_px_all[local],
                "excitation_error_inv_angstrom": excitation_error,
                "intensity": _kinematic_intensity(
                    reciprocal_lab_survivors[local],
                    excitation_error,
                    model=intensity_model,
                    excitation_sigma_inv_angstrom=excitation_sigma_inv_angstrom,
                    foil_thickness_angstrom=foil_thickness_angstrom,
                ),
                "two_theta_rad": float(two_theta_all[local]),
                "azimuth_rad": float(azimuth_all[local]),
                "on_detector": bool(on_detector_all[local]),
                "accepted_by_mask": bool(accepted_all[local]),
                "family_key": _reflection_family_key(miller_triplet_int, phase),
            }
        )
    return candidate_spots


def _family_members(candidate_spots: list[_CandidateSpot]) -> list[list[int]]:
    """Spot indices grouped by symmetry-equivalent reflection, in order of first appearance."""

    family_index_by_key: dict[tuple[float, ...], int] = {}
    family_members: list[list[int]] = []
    for index, spot in enumerate(candidate_spots):
        family_key = spot["family_key"]
        if family_key not in family_index_by_key:
            family_index_by_key[family_key] = len(family_members)
            family_members.append([])
        family_members[family_index_by_key[family_key]].append(index)
    return family_members


def _reflection_families(
    candidate_spots: list[_CandidateSpot], family_members: list[list[int]]
) -> tuple[np.ndarray, list[ReflectionFamily], list[int]]:
    """Each spot's family id, the families, and each family's representative spot.

    The representative is the strongest member, then the one nearest the Ewald sphere, then the
    one with the smallest indices.
    """

    family_id_by_index = np.full(len(candidate_spots), -1, dtype=np.int64)
    reflection_families: list[ReflectionFamily] = []
    representative_indices: list[int] = []
    for family_id, spot_indices in enumerate(family_members):
        member_rows = [candidate_spots[index] for index in spot_indices]
        for index in spot_indices:
            family_id_by_index[index] = family_id
        representative_index = max(
            spot_indices,
            key=lambda idx: (
                float(candidate_spots[idx]["intensity"]),
                -abs(float(candidate_spots[idx]["excitation_error_inv_angstrom"])),
                -float(np.linalg.norm(candidate_spots[idx]["miller_indices"])),
            ),
        )
        representative_indices.append(representative_index)
        reflection_families.append(
            ReflectionFamily(
                representative_miller_indices=candidate_spots[representative_index][
                    "miller_indices"
                ],
                member_miller_indices=np.stack(
                    [row["miller_indices"] for row in member_rows],
                    axis=0,
                ),
                representative_spot_index=representative_index,
                spot_indices=np.array(spot_indices, dtype=np.int64),
                multiplicity=len(spot_indices),
                total_intensity=sum(float(row["intensity"]) for row in member_rows),
            )
        )
    return family_id_by_index, reflection_families, representative_indices


def _one_spot_families(families: list[ReflectionFamily]) -> list[ReflectionFamily]:
    """The families re-indexed for a pattern that keeps one spot, the representative, each."""

    return [
        ReflectionFamily(
            representative_miller_indices=family.representative_miller_indices,
            member_miller_indices=family.member_miller_indices,
            representative_spot_index=family_id,
            spot_indices=np.array([family_id], dtype=np.int64),
            multiplicity=family.multiplicity,
            total_intensity=family.total_intensity,
        )
        for family_id, family in enumerate(families)
    ]


@dataclass(frozen=True, slots=True)
class KinematicSimulation:
    """A simulated kinematic diffraction pattern with its full context.

    Purpose
    -------
    The forward model that pattern indexing inverts: given geometry, phase,
    and orientation, the reflections that appear and where. It also carries
    the matching and orientation-search entry points, so simulation and
    comparison stay bound to the same conventions.

    Limits
    ------
    Kinematic (single-scattering) throughout. Multiple scattering, dynamical
    intensity transfer, and absorption are not modelled, so intensities are
    indicative; relative intensities within one zone are the meaningful
    output.

    Attributes
    ----------
    geometry : DiffractionGeometry
    phase : Phase
    spots : tuple of KinematicSpot
        Every simulated reflection, including those off the detector. Use
        :meth:`accepted_spots` when comparing against a measurement.
    reflection_families : tuple of ReflectionFamily
    orientation : Orientation, optional
    zone_axis : ZoneAxis, optional
    provenance : ProvenanceRecord, optional
    """

    geometry: DiffractionGeometry
    phase: Phase
    spots: tuple[KinematicSpot, ...]
    reflection_families: tuple[ReflectionFamily, ...] = ()
    orientation: Orientation | None = None
    zone_axis: ZoneAxis | None = None
    provenance: ProvenanceRecord | None = None

    def accepted_spots(self) -> tuple[KinematicSpot, ...]:
        """The simulated spots that fell inside the detector acceptance mask.

        Use these, not :attr:`spots`, when comparing against a measurement: the
        rejected ones were never observable.
        """

        return tuple(spot for spot in self.spots if spot.accepted_by_mask)

    @classmethod
    def rank_orientation_candidates(
        cls,
        geometry: DiffractionGeometry,
        phase: Phase,
        pattern: DiffractionPattern,
        miller_indices: np.ndarray,
        candidate_orientations: list[Orientation] | OrientationSet,
        *,
        zone_axis: ZoneAxis | None = None,
        max_excitation_error_inv_angstrom: float = 5e-2,
        intensity_model: str = "kinematic_proxy",
        excitation_sigma_inv_angstrom: float = 5e-2,
        foil_thickness_angstrom: float | None = None,
        acceptance_mask: DetectorAcceptanceMask | None = None,
        max_distance_px: float = 10.0,
        cluster_radius_px: float = 5.0,
        use_only_accepted: bool = True,
    ) -> tuple[OrientationIndexingCandidate, ...]:
        """Score a list of candidate orientations against an observed pattern.

        Purpose
        -------
        Orientation determination by exhaustive comparison: simulate the pattern
        for each candidate, match it to the observation, and rank by agreement.
        This is the geometric ancestor of dictionary indexing.

        Parameters
        ----------
        geometry : DiffractionGeometry
            Beam, specimen, and detector geometry used for every simulation.
        phase : Phase
            Crystal structure and symmetry used to construct reciprocal vectors.
        miller_indices : np.ndarray
            Candidate reflection indices passed to :meth:`simulate_spots`.
        pattern : DiffractionPattern
            The observation to match against.
        candidate_orientations : list of Orientation or OrientationSet
            The search space. Its resolution bounds the achievable angular
            accuracy; refine the winner with
            :meth:`refine_orientation_candidate`.
        zone_axis : ZoneAxis or None
            Optional zone-axis constraint passed to :meth:`simulate_spots`.
        max_excitation_error_inv_angstrom : float
            Maximum excitation error retained by :meth:`simulate_spots`.
        intensity_model : str
            Reflection intensity model used by :meth:`simulate_spots`.
        excitation_sigma_inv_angstrom : float
            Excitation-error width used by the kinematic intensity proxy.
        foil_thickness_angstrom : float or None
            Optional finite-thickness shape-factor input.
        acceptance_mask : DetectorAcceptanceMask or None
            Optional detector region in which simulated spots are observable.
        max_distance_px : float
            Largest observed-to-simulated spot separation accepted as a match.
        cluster_radius_px : float
            Radius used to cluster nearby observed spots before association.
        use_only_accepted : bool
            If true, compare only observations accepted by the detector mask.

        Returns
        -------
        tuple of OrientationIndexingCandidate
            Sorted best first by :attr:`IndexingCandidate.score`.
        """

        if isinstance(candidate_orientations, OrientationSet):
            orientations = [
                candidate_orientations[index] for index in range(len(candidate_orientations))
            ]
        else:
            orientations = list(candidate_orientations)
        candidates: list[OrientationIndexingCandidate] = []
        for orientation_index, orientation in enumerate(orientations):
            simulation = cls.simulate_spots(
                geometry,
                phase,
                miller_indices,
                orientation=orientation,
                zone_axis=zone_axis,
                max_excitation_error_inv_angstrom=max_excitation_error_inv_angstrom,
                intensity_model=intensity_model,
                excitation_sigma_inv_angstrom=excitation_sigma_inv_angstrom,
                foil_thickness_angstrom=foil_thickness_angstrom,
                acceptance_mask=acceptance_mask,
            )
            indexing = simulation.associate_to_pattern(
                pattern,
                max_distance_px=max_distance_px,
                cluster_radius_px=cluster_radius_px,
                use_only_accepted=use_only_accepted,
            )
            candidates.append(
                OrientationIndexingCandidate(
                    orientation_index=orientation_index,
                    orientation=orientation,
                    indexing=indexing,
                )
            )
        candidates = sorted(
            candidates,
            key=lambda candidate: (
                -candidate.score,
                candidate.indexing.mean_residual_px,
                -candidate.indexing.match_fraction,
            ),
        )
        return tuple(candidates)

    @classmethod
    def refine_orientation_candidate(
        cls,
        geometry: DiffractionGeometry,
        phase: Phase,
        pattern: DiffractionPattern,
        miller_indices: np.ndarray,
        initial_orientation: Orientation,
        *,
        zone_axis: ZoneAxis | None = None,
        max_excitation_error_inv_angstrom: float = 5e-2,
        intensity_model: str = "kinematic_proxy",
        excitation_sigma_inv_angstrom: float = 5e-2,
        foil_thickness_angstrom: float | None = None,
        acceptance_mask: DetectorAcceptanceMask | None = None,
        max_distance_px: float = 10.0,
        cluster_radius_px: float = 5.0,
        use_only_accepted: bool = True,
        search_half_width_deg: float = 2.0,
        step_deg: float = 1.0,
        iterations: int = 2,
    ) -> OrientationRefinementResult:
        """Locally refine an orientation estimate against an observed pattern.

        Purpose
        -------
        Improve an orientation beyond the resolution of the coarse candidate
        list, by searching a shrinking neighbourhood around the current best.

        Method
        ------
        Iterative local grid search: at each iteration, orientations within
        ``search_half_width_deg`` are sampled at ``step_deg``, scored as in
        :meth:`rank_orientation_candidates`, and the best becomes the next
        centre with a reduced step. This is a local search — it improves a good
        estimate and cannot recover from a wrong one.

        Parameters
        ----------
        initial_orientation : Orientation
            Starting estimate, typically the winner from
            :meth:`rank_orientation_candidates`.
        search_half_width_deg : float
            Half-width of the first search neighbourhood.
        step_deg : float
            Initial angular step.
        iterations : int
            Number of refinement rounds.
        Other parameters : see :meth:`simulate_spots` and
            :meth:`associate_to_pattern`.

        Returns
        -------
        OrientationRefinementResult
            The refined orientation and the score history, so convergence can be
            inspected rather than assumed.
        """

        if search_half_width_deg < 0.0:
            raise ValueError("search_half_width_deg must be non-negative.")
        if step_deg <= 0.0:
            raise ValueError("step_deg must be strictly positive.")
        if iterations <= 0:
            raise ValueError("iterations must be strictly positive.")
        best_orientation = initial_orientation
        best_simulation = cls.simulate_spots(
            geometry,
            phase,
            miller_indices,
            orientation=best_orientation,
            zone_axis=zone_axis,
            max_excitation_error_inv_angstrom=max_excitation_error_inv_angstrom,
            intensity_model=intensity_model,
            excitation_sigma_inv_angstrom=excitation_sigma_inv_angstrom,
            foil_thickness_angstrom=foil_thickness_angstrom,
            acceptance_mask=acceptance_mask,
        )
        best_indexing = best_simulation.associate_to_pattern(
            pattern,
            max_distance_px=max_distance_px,
            cluster_radius_px=cluster_radius_px,
            use_only_accepted=use_only_accepted,
        )
        evaluated_candidates = 1
        current_half_width = float(search_half_width_deg)
        current_step = float(step_deg)
        for _ in range(iterations):
            center_phi1, center_phi, center_phi2 = best_orientation.rotation.to_bunge_euler()
            offsets = np.arange(
                -current_half_width,
                current_half_width + 0.5 * current_step,
                current_step,
                dtype=np.float64,
            )
            candidates: list[OrientationIndexingCandidate] = []
            for delta_phi1 in offsets:
                for delta_phi in offsets:
                    for delta_phi2 in offsets:
                        candidate_orientation = Orientation(
                            rotation=Rotation.from_bunge_euler(
                                center_phi1 + float(delta_phi1),
                                center_phi + float(delta_phi),
                                center_phi2 + float(delta_phi2),
                            ),
                            crystal_frame=initial_orientation.crystal_frame,
                            specimen_frame=initial_orientation.specimen_frame,
                            symmetry=initial_orientation.symmetry,
                            phase=initial_orientation.phase,
                            provenance=initial_orientation.provenance,
                        )
                        candidate_simulation = cls.simulate_spots(
                            geometry,
                            phase,
                            miller_indices,
                            orientation=candidate_orientation,
                            zone_axis=zone_axis,
                            max_excitation_error_inv_angstrom=max_excitation_error_inv_angstrom,
                            intensity_model=intensity_model,
                            excitation_sigma_inv_angstrom=excitation_sigma_inv_angstrom,
                            foil_thickness_angstrom=foil_thickness_angstrom,
                            acceptance_mask=acceptance_mask,
                        )
                        candidate_indexing = candidate_simulation.associate_to_pattern(
                            pattern,
                            max_distance_px=max_distance_px,
                            cluster_radius_px=cluster_radius_px,
                            use_only_accepted=use_only_accepted,
                        )
                        candidates.append(
                            OrientationIndexingCandidate(
                                orientation_index=-1,
                                orientation=candidate_orientation,
                                indexing=candidate_indexing,
                            )
                        )
            evaluated_candidates += len(candidates)
            best_candidate = sorted(
                candidates,
                key=lambda candidate: (
                    -candidate.score,
                    candidate.indexing.mean_residual_px,
                    -candidate.indexing.match_fraction,
                ),
            )[0]
            best_orientation = best_candidate.orientation
            best_indexing = best_candidate.indexing
            current_half_width *= 0.5
            current_step *= 0.5
        return OrientationRefinementResult(
            seed_orientation=initial_orientation,
            refined_candidate=OrientationIndexingCandidate(
                orientation_index=-1,
                orientation=best_orientation,
                indexing=best_indexing,
            ),
            evaluated_candidates=evaluated_candidates,
            iterations=iterations,
            initial_search_half_width_deg=float(search_half_width_deg),
            final_step_deg=float(current_step),
        )

    def associate_to_pattern(
        self,
        pattern: DiffractionPattern,
        *,
        max_distance_px: float = 10.0,
        cluster_radius_px: float = 5.0,
        use_only_accepted: bool = True,
    ) -> IndexingCandidate:
        """Match this simulation's spots against an observed pattern.

        Purpose
        -------
        The assignment step of indexing: pair each observed spot cluster with
        the nearest unused simulated reflection, and report what was left over
        on both sides.

        Parameters
        ----------
        pattern : DiffractionPattern
            The observation. Its geometry and phase must equal this
            simulation's; a mismatch raises rather than producing a meaningless
            match.
        max_distance_px : float
            Largest accepted separation between an observation and its assigned
            reflection.
        cluster_radius_px : float
            Radius used to merge raw detections into spot clusters first.
        use_only_accepted : bool
            Match only against detector-accepted spots (default).

        Returns
        -------
        IndexingCandidate
            Matches, unmatched observed clusters, and unmatched simulated spots
            — the unmatched sets are as diagnostic as the matches.
        """

        if pattern.geometry != self.geometry:
            raise ValueError("pattern.geometry must match simulation.geometry.")
        if pattern.phase != self.phase:
            raise ValueError("pattern.phase must match simulation.phase.")
        if max_distance_px <= 0.0:
            raise ValueError("max_distance_px must be strictly positive.")
        clusters = pattern.cluster_observations(max_distance_px=cluster_radius_px)
        candidate_spots = self.accepted_spots() if use_only_accepted else self.spots
        remaining_spots = set(range(len(candidate_spots)))
        matches: list[SpotAssignment] = []
        for cluster in clusters:
            if not remaining_spots:
                break
            best_spot_index = min(
                remaining_spots,
                key=lambda spot_index: float(
                    np.linalg.norm(
                        candidate_spots[spot_index].detector_coordinates_px - cluster.center_px
                    )
                ),
            )
            residual = float(
                np.linalg.norm(
                    candidate_spots[best_spot_index].detector_coordinates_px - cluster.center_px
                )
            )
            if residual <= max_distance_px:
                remaining_spots.remove(best_spot_index)
                matches.append(
                    SpotAssignment(
                        observed_cluster_id=cluster.cluster_id,
                        simulated_spot_index=best_spot_index,
                        residual_px=residual,
                        family_id=candidate_spots[best_spot_index].family_id,
                    )
                )
        matched_cluster_ids = {match.observed_cluster_id for match in matches}
        unmatched_clusters = np.array(
            [
                cluster.cluster_id
                for cluster in clusters
                if cluster.cluster_id not in matched_cluster_ids
            ],
            dtype=np.int64,
        )
        unmatched_spots = np.array(sorted(remaining_spots), dtype=np.int64)
        return IndexingCandidate(
            pattern=pattern,
            simulation=self,
            observation_clusters=tuple(clusters),
            matches=tuple(matches),
            unmatched_observed_cluster_ids=unmatched_clusters,
            unmatched_simulated_spot_indices=unmatched_spots,
        )

    @classmethod
    def simulate_spots(
        cls,
        geometry: DiffractionGeometry,
        phase: Phase,
        miller_indices: np.ndarray,
        *,
        orientation: Orientation | None = None,
        zone_axis: ZoneAxis | None = None,
        max_excitation_error_inv_angstrom: float = 5e-2,
        intensity_model: str = "kinematic_proxy",
        excitation_sigma_inv_angstrom: float = 5e-2,
        foil_thickness_angstrom: float | None = None,
        acceptance_mask: DetectorAcceptanceMask | None = None,
        deduplicate_families: bool = False,
        provenance: ProvenanceRecord | None = None,
    ) -> KinematicSimulation:
        """Simulate a kinematic diffraction pattern on the detector.

        Purpose
        -------
        Given a geometry, a phase, and a set of reflections, compute where each
        reflection lands and how strong it is — the forward model that pattern
        indexing inverts.

        Method and limits
        -----------------
        Kinematic (single-scattering) theory throughout: intensities are
        ``|F|^2`` modulated by an excitation-error term. Multiple scattering,
        dynamical intensity transfer, and absorption are not modelled, so
        absolute intensities are indicative and relative intensities within a
        zone are the meaningful output.

        Parameters
        ----------
        geometry : DiffractionGeometry
            Detector, beam, and frame definitions.
        phase : Phase
            Supplies the lattice and scattering factors.
        miller_indices : np.ndarray
            ``(n, 3)`` integer-valued reflections to consider.
        orientation : Orientation, optional
            Crystal orientation. Must be consistent with ``phase`` when its
            phase is set.
        zone_axis : ZoneAxis, optional
            Zone axis to align to, for zone-axis pattern simulation.
        max_excitation_error_inv_angstrom : float
            Reflections further than this from the Ewald sphere are dropped.
            This is the relrod cut-off; widening it admits weaker, more
            off-axis reflections.
        intensity_model : str
            Intensity weighting model, ``"kinematic_proxy"`` by default.
        excitation_sigma_inv_angstrom : float
            Width of the legacy Lorentzian excitation-error falloff. Used only
            when ``foil_thickness_angstrom`` is ``None``.
        foil_thickness_angstrom : float, optional
            Positive plane-parallel foil thickness. When supplied, the exact
            normalized ``sinc^2(t s_g)`` shape factor replaces the legacy
            Lorentzian excitation-error proxy.
        acceptance_mask : DetectorAcceptanceMask, optional
            Marks which spots would be observable.
        deduplicate_families : bool
            Collapse symmetry-equivalent reflections to one representative each.
        provenance : ProvenanceRecord, optional

        Returns
        -------
        KinematicSimulation
            Spots with Miller indices, detector coordinates, intensities, and
            acceptance flags, plus reflection-family grouping.
        """

        miller_array = as_float_array(miller_indices, shape=(None, 3))
        _require_simulation_settings(
            max_excitation_error_inv_angstrom,
            excitation_sigma_inv_angstrom,
            foil_thickness_angstrom,
        )
        rounded_miller = np.rint(miller_array)
        if not np.allclose(miller_array, rounded_miller, atol=1e-12):
            raise ValueError("miller_indices must contain integer-valued triplets.")
        if orientation is not None:
            _require_orientation_matches(orientation, phase, geometry)
        if zone_axis is not None and zone_axis.phase != phase:
            raise ValueError("zone_axis.phase must match phase.")

        candidate_spots = _candidate_spots(
            geometry,
            phase,
            np.rint(miller_array).astype(np.int64),
            orientation=orientation,
            zone_axis=zone_axis,
            max_excitation_error_inv_angstrom=max_excitation_error_inv_angstrom,
            intensity_model=intensity_model,
            excitation_sigma_inv_angstrom=excitation_sigma_inv_angstrom,
            foil_thickness_angstrom=foil_thickness_angstrom,
            acceptance_mask=acceptance_mask,
        )
        family_members = _family_members(candidate_spots)
        family_id_by_index, reflection_families, representative_indices = _reflection_families(
            candidate_spots, family_members
        )
        instantiated_spots = [
            KinematicSpot(
                miller_indices=spot["miller_indices"],
                reciprocal_vector_lab=spot["reciprocal_vector_lab"],
                outgoing_direction_lab=spot["outgoing_direction_lab"],
                detector_coordinates_px=spot["detector_coordinates_px"],
                excitation_error_inv_angstrom=spot["excitation_error_inv_angstrom"],
                intensity=spot["intensity"],
                two_theta_rad=spot["two_theta_rad"],
                azimuth_rad=spot["azimuth_rad"],
                on_detector=spot["on_detector"],
                accepted_by_mask=spot["accepted_by_mask"],
                family_id=int(family_id_by_index[index]),
            )
            for index, spot in enumerate(candidate_spots)
        ]
        if deduplicate_families:
            selected = set(representative_indices)
            spots = tuple(
                spot for index, spot in enumerate(instantiated_spots) if index in selected
            )
            reflection_families = _one_spot_families(reflection_families)
        else:
            spots = tuple(instantiated_spots)
        return cls(
            geometry=geometry,
            phase=phase,
            spots=spots,
            reflection_families=tuple(reflection_families),
            orientation=orientation,
            zone_axis=zone_axis,
            provenance=provenance,
        )
