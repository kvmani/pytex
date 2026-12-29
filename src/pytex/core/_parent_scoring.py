from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from pytex.core.lattice import phases_semantically_match
from pytex.core.orientation import Orientation, OrientationSet
from pytex.core.provenance import ProvenanceRecord
from pytex.core.symmetry import SymmetrySpec
from pytex.core.transformation import PhaseTransformationRecord

ReductionMode = Literal["mean", "median", "max"]


def _rotation_angles_from_matrices(matrices: np.ndarray) -> np.ndarray:
    traces = np.trace(matrices, axis1=-2, axis2=-1)
    cos_theta = np.clip((traces - 1.0) * 0.5, -1.0, 1.0)
    return np.asarray(np.arccos(cos_theta), dtype=np.float64)


def _disorientation_angles(
    relative_matrices: np.ndarray,
    *,
    left_symmetry: SymmetrySpec | None,
    right_symmetry: SymmetrySpec | None,
) -> np.ndarray:
    left_ops = (
        left_symmetry.operators
        if left_symmetry is not None
        else np.eye(3, dtype=np.float64)[None, :, :]
    )
    right_ops = (
        right_symmetry.operators
        if right_symmetry is not None
        else np.eye(3, dtype=np.float64)[None, :, :]
    )
    left_applied = np.einsum("aij,mnjk->mnaik", left_ops, relative_matrices, optimize=True)
    candidates = np.einsum(
        "mnaij,bkj->mnabik",
        left_applied,
        right_ops,
        optimize=True,
    )
    angles = _rotation_angles_from_matrices(candidates.reshape(-1, 3, 3)).reshape(
        relative_matrices.shape[0],
        relative_matrices.shape[1],
        left_ops.shape[0] * right_ops.shape[0],
    )
    return np.asarray(np.min(angles, axis=2), dtype=np.float64)


def _resolved_child_symmetry(record: PhaseTransformationRecord) -> SymmetrySpec | None:
    if record.child_orientations.phase is not None:
        return record.child_orientations.phase.symmetry
    return record.child_orientations.symmetry


def _variant_rotation_matrices(record: PhaseTransformationRecord) -> np.ndarray:
    child_count = len(record.child_orientations)
    if record.variant_indices is None:
        matrix = record.orientation_relationship.parent_to_child_rotation.as_matrix()
        return np.repeat(matrix[None, :, :], child_count, axis=0)
    variant_lookup = {
        variant.variant_index: variant.parent_to_child_rotation.as_matrix()
        for variant in record.orientation_relationship.generate_variants()
    }
    variant_indices = np.asarray(record.variant_indices, dtype=np.int64)
    unique_indices, inverse = np.unique(variant_indices, return_inverse=True)
    missing = [
        int(index) for index in unique_indices.tolist() if int(index) not in variant_lookup
    ]
    if missing:
        raise ValueError(
            "PhaseTransformationRecord.variant_indices contain values not produced by "
            "OrientationRelationship.generate_variants(): "
            + ", ".join(str(value) for value in missing)
        )
    unique_matrices = np.stack(
        [variant_lookup[int(index)] for index in unique_indices.tolist()],
        axis=0,
    )
    return np.asarray(unique_matrices[inverse], dtype=np.float64)


def _validate_candidate_parent_set(
    record: PhaseTransformationRecord,
    candidate_parents: OrientationSet,
) -> None:
    reference_parent = record.parent_orientation
    if candidate_parents.crystal_frame != reference_parent.crystal_frame:
        raise ValueError("Candidate parent orientations must use the parent crystal frame.")
    if candidate_parents.specimen_frame != reference_parent.specimen_frame:
        raise ValueError("Candidate parent orientations must use the parent specimen frame.")
    if not phases_semantically_match(candidate_parents.phase, reference_parent.phase):
        raise ValueError("Candidate parent orientations must match the parent phase semantics.")
    if candidate_parents.symmetry != reference_parent.symmetry:
        raise ValueError("Candidate parent orientations must match the parent symmetry.")


def _reduce_candidate_scores(
    angles_rad: np.ndarray,
    *,
    reduction: ReductionMode,
) -> np.ndarray:
    if reduction == "mean":
        return np.asarray(np.mean(angles_rad, axis=1), dtype=np.float64)
    if reduction == "median":
        return np.asarray(np.median(angles_rad, axis=1), dtype=np.float64)
    return np.asarray(np.max(angles_rad, axis=1), dtype=np.float64)


def _predicted_child_matrices(
    record: PhaseTransformationRecord,
    candidate_parent_matrices: np.ndarray,
) -> np.ndarray:
    variant_matrices = _variant_rotation_matrices(record)
    # Canonical crystal->specimen convention: C = P @ V^T per candidate/child.
    return np.asarray(
        np.einsum("mij,nkj->mnik", candidate_parent_matrices, variant_matrices, optimize=True),
        dtype=np.float64,
    )


@dataclass(frozen=True, slots=True)
class ParentReconstructionResult:
    """Scores of candidate parent orientations against observed children.

    Returned by :func:`score_parent_orientations`. For every candidate parent
    the variants of the orientation relationship predict child orientations;
    ``scores_rad`` holds, per candidate, the ``reduction`` (mean, median or
    maximum) of the angles between those predictions and the observed children,
    taken as disorientations under the child symmetry when ``symmetry_aware``.
    A smaller score is a better parent.

    Attributes
    ----------
    record : PhaseTransformationRecord
        The orientation relationship and the observed child orientations.
    candidate_parents : OrientationSet
        The parent hypotheses that were scored, in input order.
    scores_rad : numpy.ndarray
        One score per candidate, radians, read-only.
    reduction : {"mean", "median", "max"}
        How the per-child residuals were combined.
    symmetry_aware : bool
        Whether residuals are disorientations (``True``) or raw misorientation
        angles.
    provenance : ProvenanceRecord, optional
        Carried onto orientations materialized from the result.
    """
    record: PhaseTransformationRecord
    candidate_parents: OrientationSet
    scores_rad: np.ndarray
    reduction: ReductionMode
    symmetry_aware: bool
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        if self.reduction not in {"mean", "median", "max"}:
            raise ValueError("reduction must be 'mean', 'median', or 'max'.")
        scores = np.asarray(self.scores_rad, dtype=np.float64).reshape(-1)
        if scores.shape != (len(self.candidate_parents),):
            raise ValueError("scores_rad must contain one score per candidate parent orientation.")
        scores = np.ascontiguousarray(scores)
        scores.setflags(write=False)
        object.__setattr__(self, "scores_rad", scores)

    @property
    def scores_deg(self) -> np.ndarray:
        """The candidate scores in degrees, read-only."""
        values = np.asarray(np.rad2deg(self.scores_rad), dtype=np.float64)
        values.setflags(write=False)
        return values

    @property
    def best_index(self) -> int:
        """Index of the candidate with the smallest score (the first on a tie)."""
        return int(np.argmin(self.scores_rad))

    @property
    def best_score_rad(self) -> float:
        """The smallest candidate score, radians."""
        return float(self.scores_rad[self.best_index])

    @property
    def best_score_deg(self) -> float:
        """The smallest candidate score, degrees."""
        return float(np.rad2deg(self.best_score_rad))

    def best_parent_orientation(self) -> Orientation:
        """The best-scoring candidate parent orientation."""
        return self.candidate_parents[self.best_index]

    def predicted_child_orientations(self, *, index: int | None = None) -> OrientationSet:
        """The child orientations a candidate parent predicts, one per variant.

        Applies every variant of the orientation relationship to the candidate
        (``C = P V^T`` in the crystal-to-specimen convention), so the predictions can
        be compared with or plotted beside the observed children.

        Parameters
        ----------
        index : int, optional
            The candidate to expand; the best-scoring one by default.

        Returns
        -------
        OrientationSet
            In the child frames, symmetry and phase of the record.
        """

        candidate_index = self.best_index if index is None else int(index)
        candidate_matrix = self.candidate_parents.as_matrices()[
            candidate_index : candidate_index + 1
        ]
        predicted = _predicted_child_matrices(self.record, candidate_matrix)[0]
        return OrientationSet.from_matrices(
            predicted,
            crystal_frame=self.record.child_orientations.crystal_frame,
            specimen_frame=self.record.child_orientations.specimen_frame,
            symmetry=self.record.child_orientations.symmetry,
            phase=self.record.child_orientations.phase,
            provenance=self.provenance or self.record.provenance,
        )


def score_parent_orientations(
    record: PhaseTransformationRecord,
    candidate_parents: OrientationSet,
    *,
    symmetry_aware: bool = True,
    reduction: ReductionMode = "mean",
    provenance: ProvenanceRecord | None = None,
) -> ParentReconstructionResult:
    """Score candidate parent orientations against observed child orientations.

    Shared internal scoring primitive for the stable bounded candidate report and
    the experimental facade. Map-scale reconstruction is not promoted by this reuse.

    Parameters
    ----------
    record:
        Transformation record containing the observed child orientations and any selected variant
        assignments.
    candidate_parents:
        Parent-orientation hypotheses to score. The set must match the parent frame, phase, and
        symmetry semantics recorded in ``record``.
    symmetry_aware:
        When ``True``, child-child comparison uses disorientation under the child symmetry.
        When ``False``, raw misorientation angles are used.
    reduction:
        Reduction applied across the per-child angular residuals for each candidate parent.
        Supported values are ``"mean"``, ``"median"``, and ``"max"``.
    provenance:
        Optional provenance attached to the result object and to any predicted-child orientations
        materialized from it.
    """

    if len(candidate_parents) == 0:
        raise ValueError("candidate_parents must contain at least one orientation.")
    _validate_candidate_parent_set(record, candidate_parents)
    parent_matrices = candidate_parents.as_matrices()
    predicted_child_matrices = _predicted_child_matrices(record, parent_matrices)
    observed_child_matrices = record.child_orientations.as_matrices()
    # Crystal-frame relative rotation per pair: M = C_observed^T C_predicted.
    relative = np.asarray(
        np.einsum(
            "nji,mnjk->mnik",
            observed_child_matrices,
            predicted_child_matrices,
            optimize=True,
        ),
        dtype=np.float64,
    )
    if symmetry_aware:
        child_symmetry = _resolved_child_symmetry(record)
        residuals = _disorientation_angles(
            relative,
            left_symmetry=child_symmetry,
            right_symmetry=child_symmetry,
        )
    else:
        residuals = _rotation_angles_from_matrices(relative)
    scores = _reduce_candidate_scores(residuals, reduction=reduction)
    return ParentReconstructionResult(
        record=record,
        candidate_parents=candidate_parents,
        scores_rad=scores,
        reduction=reduction,
        symmetry_aware=symmetry_aware,
        provenance=provenance or record.provenance or candidate_parents.provenance,
    )
