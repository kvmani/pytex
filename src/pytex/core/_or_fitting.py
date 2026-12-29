"""Deviation from, and least-squares fitting of, an orientation relationship.

Private part of :mod:`pytex.core.transformation`; import from there.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:  # pragma: no cover - import-cycle guard
    # parent_reconstruction imports this module, so the catalog type is
    # available for annotations only; the runtime import is local to the one
    # function that needs it.
    pass

from pytex.core._or_model import (
    OrientationRelationship,
    TransformationVariant,
    _rotation_angles_deg_from_matrices,
)
from pytex.core._orientation_kernels import _reduced_pair_disorientation_angles
from pytex.core.lattice import (
    phases_semantically_match,
)
from pytex.core.orientation import OrientationSet, Rotation
from pytex.core.provenance import ProvenanceRecord
from pytex.core.quaternions import matrices_to_quaternions


@dataclass(frozen=True, slots=True)
class ORDeviationReport:
    """Angular deviation of measured parent/child pairs from a nominal OR.

    ``deviations_deg[i]`` is the child-symmetry-reduced misorientation angle
    between observed child ``i`` and the closest variant prediction from
    parent ``i``; ``best_variant_indices[i]`` is that variant's 1-based index.
    A perfectly obeyed relationship gives zeros; systematic offsets measure
    how far the operative OR sits from the nominal one (e.g. children built
    with Greninger-Troiano deviate ~2.4 deg from Kurdjumov-Sachs).
    """

    relationship_name: str
    deviations_deg: np.ndarray
    best_variant_indices: np.ndarray
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        deviations = np.asarray(self.deviations_deg, dtype=np.float64).reshape(-1)
        indices = np.asarray(self.best_variant_indices, dtype=np.int64).reshape(-1)
        if deviations.shape != indices.shape:
            raise ValueError(
                "deviations_deg and best_variant_indices must have the same length."
            )
        if deviations.size == 0:
            raise ValueError("ORDeviationReport requires at least one pair.")
        if np.any(~np.isfinite(deviations)) or np.any(deviations < 0.0):
            raise ValueError("deviations_deg must be finite and non-negative.")
        if np.any(indices <= 0):
            raise ValueError("best_variant_indices must be strictly positive.")
        for array in (deviations, indices):
            array.setflags(write=False)
        object.__setattr__(self, "deviations_deg", deviations)
        object.__setattr__(self, "best_variant_indices", indices)

    @property
    def mean_deviation_deg(self) -> float:
        """Mean angular departure of the measured pairs from the nominal OR.

        The headline goodness-of-fit number: how well the nominal relationship
        describes the data, in degrees.
        """

        return float(np.mean(self.deviations_deg))

    @property
    def median_deviation_deg(self) -> float:
        """Median angular departure, in degrees.

        More robust than the mean to a few badly indexed pairs, and the more
        honest statistic when the pair set contains outliers.
        """

        return float(np.median(self.deviations_deg))

    @property
    def max_deviation_deg(self) -> float:
        """Largest angular departure over the measured pairs, in degrees.

        The worst-case number. A large maximum with a small median usually means
        misindexed points or a second, unaccounted-for relationship, rather than
        a poor overall fit.
        """

        return float(np.max(self.deviations_deg))

    def describe(self) -> str:
        """Prose summary: pair count, deviation statistics, variants used."""

        used = np.unique(self.best_variant_indices)
        variant_list = ", ".join(str(int(index)) for index in used[:12])
        if used.size > 12:
            variant_list += ", ..."
        return (
            f"Deviation from orientation relationship '{self.relationship_name}' over "
            f"{self.deviations_deg.size} parent/child pair(s): mean "
            f"{self.mean_deviation_deg:.3f} deg, median {self.median_deviation_deg:.3f} deg, "
            f"max {self.max_deviation_deg:.3f} deg (child-symmetry-reduced angles, minimum "
            f"over variants). Best-matching variants used: {variant_list}. Deviations near "
            "zero mean the relationship is obeyed; systematic offsets measure the distance "
            "of the operative relationship from the nominal one."
        )


def or_deviation(
    parent_orientations: OrientationSet,
    child_orientations: OrientationSet,
    relationship: OrientationRelationship,
    *,
    variants: tuple[TransformationVariant, ...] | None = None,
    provenance: ProvenanceRecord | None = None,
) -> ORDeviationReport:
    """Deviation of measured parent/child orientation pairs from a nominal OR.

    Purpose: the quantitative test of "does this transformation follow OR X".
    For each pair ``i``, every variant prediction ``V_k g_parent_i`` is
    compared with the observed child under the child symmetry, and the
    smallest disorientation angle (with the winning variant index) is
    reported. Zero deviations mean the relationship is obeyed exactly;
    the aggregate statistics quantify systematic departure and feed OR
    fitting.

    Inputs: paired ``OrientationSet`` objects (equal length, shared specimen
    frame, phases matching the relationship's parent and child), and
    optionally a precomputed variant tuple.

    Output: an ``ORDeviationReport``.
    """

    if len(parent_orientations) != len(child_orientations):
        raise ValueError(
            "parent_orientations and child_orientations must be paired (equal length)."
        )
    if len(parent_orientations) == 0:
        raise ValueError("or_deviation requires at least one orientation pair.")
    if not phases_semantically_match(parent_orientations.phase, relationship.parent_phase):
        raise ValueError("parent_orientations.phase must match the relationship parent phase.")
    if not phases_semantically_match(child_orientations.phase, relationship.child_phase):
        raise ValueError("child_orientations.phase must match the relationship child phase.")
    if parent_orientations.specimen_frame != child_orientations.specimen_frame:
        raise ValueError("Parent and child orientations must share a specimen frame.")
    resolved = relationship.generate_variants() if variants is None else variants
    variant_matrices = np.stack(
        [variant.parent_to_child_rotation.as_matrix() for variant in resolved], axis=0
    )
    parent_matrices = parent_orientations.as_matrices()
    child_matrices = child_orientations.as_matrices()
    predicted = np.einsum("nij,vkj->nvik", parent_matrices, variant_matrices, optimize=True)
    relative = np.einsum(
        "nji,nvjk->nvik", child_matrices, predicted, optimize=True
    )
    pair_count, variant_count = relative.shape[0], relative.shape[1]
    child_symmetry = relationship.child_phase.symmetry
    operators = (
        child_symmetry.operators
        if child_symmetry is not None
        else np.eye(3, dtype=np.float64)[None, :, :]
    )
    angles = _reduced_pair_disorientation_angles(
        relative.reshape(pair_count * variant_count, 3, 3), operators, operators
    ).reshape(pair_count, variant_count)
    best_columns = np.argmin(angles, axis=1)
    variant_indices = np.array(
        [resolved[int(column)].variant_index for column in best_columns], dtype=np.int64
    )
    deviations_deg = np.degrees(angles[np.arange(pair_count), best_columns])
    return ORDeviationReport(
        relationship_name=relationship.name,
        deviations_deg=deviations_deg,
        best_variant_indices=variant_indices,
        provenance=provenance or relationship.provenance,
    )


@dataclass(frozen=True, slots=True)
class OrientationRelationshipFitReport:
    """Result of fitting an orientation relationship to measured pairs.

    ``relationship`` is the fitted OR (same phases as the nominal one, name
    suffixed ``_fitted``, defining parallelisms deliberately not carried over
    because the fit is matrix-level). ``residuals_deg`` are the per-pair
    angles between each symmetry-aligned measurement and the fitted rotation;
    ``deviation_from_nominal_deg`` is the symmetry-reduced distance between
    the fitted and nominal relationships.
    """

    relationship: OrientationRelationship
    nominal_name: str
    residuals_deg: np.ndarray
    iterations: int
    converged: bool
    deviation_from_nominal_deg: float
    provenance: ProvenanceRecord | None = None
    pair_weights: np.ndarray | None = None

    def __post_init__(self) -> None:
        residuals = np.asarray(self.residuals_deg, dtype=np.float64).reshape(-1)
        if residuals.size == 0:
            raise ValueError("OrientationRelationshipFitReport requires at least one pair.")
        if np.any(~np.isfinite(residuals)) or np.any(residuals < 0.0):
            raise ValueError("residuals_deg must be finite and non-negative.")
        if self.iterations <= 0:
            raise ValueError("iterations must be positive.")
        residuals.setflags(write=False)
        object.__setattr__(self, "residuals_deg", residuals)
        object.__setattr__(self, "pair_weights", _normalized_pair_weights(
            self.pair_weights, residuals.size
        ))

    @property
    def weighted_mean_residual_deg(self) -> float:
        """Mean residual in degrees weighted by the declared pair evidence."""
        return float(np.average(self.residuals_deg, weights=self.pair_weights))

    @property
    def effective_pair_count(self) -> float:
        """Weight concentration, 1/sum(w**2); not a count of independent measurements."""
        return float(1.0 / np.sum(np.asarray(self.pair_weights) ** 2))

    @property
    def mean_residual_deg(self) -> float:
        """Mean angular residual of the fitted relationship, in degrees.

        The fit-quality number for a *fitted* OR. Compare it against the
        deviation from the nearest catalogued relationship to judge whether the
        data support a named OR or a genuinely distinct one.
        """

        return float(np.mean(self.residuals_deg))

    @property
    def max_residual_deg(self) -> float:
        """Largest angular residual of the fitted relationship, in degrees.
        """

        return float(np.max(self.residuals_deg))

    def describe(self) -> str:
        """Prose summary: fit quality, convergence, and distance from nominal."""

        convergence = (
            f"converged in {self.iterations} iteration(s)"
            if self.converged
            else f"did NOT converge within {self.iterations} iteration(s)"
        )
        misorientation = self.relationship.misorientation()
        axis = misorientation.rotation.axis
        return (
            f"Fitted orientation relationship '{self.relationship.name}' from "
            f"{self.residuals_deg.size} parent/child pair(s), starting from nominal "
            f"'{self.nominal_name}': {convergence}. Fitted misorientation representative: "
            f"{misorientation.angle_deg:.2f} deg about "
            f"<{axis[0]:.3f} {axis[1]:.3f} {axis[2]:.3f}>. Per-pair residuals: mean "
            f"{self.mean_residual_deg:.3f} deg, max {self.max_residual_deg:.3f} deg "
            f"(symmetry-aligned angles). The fit sits "
            f"{self.deviation_from_nominal_deg:.3f} deg from the nominal relationship; "
            "a large value means the operative relationship differs systematically "
            "from the assumed one."
            f" Weighted mean residual: {self.weighted_mean_residual_deg:.3f} deg; "
            f"effective pair count {self.effective_pair_count:.2f}. Zero-weight pairs "
            "remain in the residuals but do not influence the fit. This is a scalar-weighted "
            "quaternion eigen-mean (Markley et al., 2007, doi:10.2514/1.28949), not a "
            "confidence interval. Rotations map parent crystal to child crystal, C^T P."
        )


def _normalized_pair_weights(weights: ArrayLike | None, count: int) -> np.ndarray:
    """Own and normalize nonnegative scalar evidence weights without overflow."""
    values = np.ones(count) if weights is None else np.array(weights, dtype=np.float64, copy=True)
    if values.shape != (count,):
        raise ValueError("pair_weights must have one value per orientation pair.")
    if not np.all(np.isfinite(values)) or np.any(values < 0.0) or not np.any(values > 0.0):
        raise ValueError("pair_weights must be finite, non-negative and include a positive value.")
    values /= np.max(values)
    values /= np.sum(values)
    values.setflags(write=False)
    return values


_OR_ALIGNMENT_CHUNK_SIZE = 256


def _align_measured_rotations(
    measured: np.ndarray,
    estimate: np.ndarray,
    parent_operators: np.ndarray,
    child_operators: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Align in bounded blocks; retain only one rotation and assignment per pair."""
    aligned = np.empty_like(measured)
    best = np.empty(len(measured), dtype=np.int64)
    for start in range(0, len(measured), _OR_ALIGNMENT_CHUNK_SIZE):
        stop = min(start + _OR_ALIGNMENT_CHUNK_SIZE, len(measured))
        candidates = np.einsum(
            "aij,njk,bkl->nabil", child_operators, measured[start:stop], parent_operators,
            optimize=True,
        ).reshape(stop - start, -1, 3, 3)
        scores = np.einsum("ncij,ij->nc", candidates, estimate, optimize=True)
        indices = np.argmax(scores, axis=1)
        aligned[start:stop] = candidates[np.arange(stop - start), indices]
        best[start:stop] = indices
    return aligned, best


def _symmetry_reduced_angle_between_deg(
    left: np.ndarray,
    right: np.ndarray,
    *,
    child_operators: np.ndarray,
    parent_operators: np.ndarray,
) -> float:
    candidates = np.einsum(
        "aij,jk,bkl->abil", child_operators, left, parent_operators, optimize=True
    )
    relative = np.einsum("abij,kj->abik", candidates, right, optimize=True)
    return float(np.min(_rotation_angles_deg_from_matrices(relative.reshape(-1, 3, 3))))


def _symmetry_operator_pair(
    relationship: OrientationRelationship,
) -> tuple[np.ndarray, np.ndarray]:
    """The (parent, child) proper-rotation operator arrays of a relationship.

    Phases without a symmetry specification contribute the identity, so every
    caller can use one code path.
    """

    identity = np.eye(3, dtype=np.float64)[None, :, :]
    parent_symmetry = relationship.parent_phase.symmetry
    child_symmetry = relationship.child_phase.symmetry
    return (
        parent_symmetry.operators if parent_symmetry is not None else identity,
        child_symmetry.operators if child_symmetry is not None else identity,
    )


def _measured_parent_to_child(
    parent_orientations: OrientationSet, child_orientations: OrientationSet
) -> np.ndarray:
    """Per-pair measured parent-to-child rotations ``V_i = C_i^T P_i``.

    The single definition of "the operative rotation of a measured pair" in
    the canonical crystal->specimen convention (``C = P V^T``). Every TX
    surface routes through this helper rather than re-deriving the transpose
    placement.
    """

    return np.asarray(
        np.einsum(
            "nji,njk->nik",
            child_orientations.as_matrices(),
            parent_orientations.as_matrices(),
            optimize=True,
        ),
        dtype=np.float64,
    )


def _fit_from_seed(
    measured: np.ndarray,
    seed: np.ndarray,
    *,
    parent_operators: np.ndarray,
    child_operators: np.ndarray,
    max_iterations: int,
    convergence_tol_deg: float,
    pair_weights: ArrayLike | None = None,
) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Symmetry-aware rotation averaging of measured parent-to-child rotations.

    Alternates (i) aligning every measurement to the symmetry-equivalent
    description ``S_c V S_p`` nearest the current estimate and (ii) replacing
    the estimate with the quaternion eigen-mean (Markley) of the aligned set.
    Shared by ``fit_orientation_relationship`` (seeded by a nominal OR) and
    ``characterize_orientation_relationship`` (seeded by the double-coset
    reduction of the data itself), so there is exactly one implementation of
    the averaging semantics.

    Returns ``(estimate, residuals_deg, iterations, converged)``.
    """

    if isinstance(max_iterations, (bool, np.bool_)) or not isinstance(
        max_iterations, (int, np.integer)
    ) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer.")
    if not np.isfinite(convergence_tol_deg) or convergence_tol_deg < 0.0:
        raise ValueError("convergence_tol_deg must be finite and non-negative.")
    weights = _normalized_pair_weights(pair_weights, len(measured))
    estimate = np.asarray(seed, dtype=np.float64)
    iterations = 0
    converged = False
    previous_best: np.ndarray | None = None
    while iterations < max_iterations and not converged:
        iterations += 1
        aligned, best = _align_measured_rotations(
            measured, estimate, parent_operators, child_operators
        )
        quaternions = matrices_to_quaternions(aligned)
        scatter = quaternions.T @ (weights[:, None] * quaternions)
        eigenvalues, eigenvectors = np.linalg.eigh(scatter)
        mean_quaternion = eigenvectors[:, int(np.argmax(eigenvalues))]
        updated = Rotation(quaternion=mean_quaternion).as_matrix()
        step_angle = _rotation_angles_deg_from_matrices((updated @ estimate.T)[None, :, :])[0]
        estimate = updated
        # Fixed point: alignment assignments stable (the mean is then a
        # deterministic function of them), or the step under the angular
        # tolerance. The assignment test is robust to the ~1e-6 deg
        # matrix->quaternion->matrix round-trip noise floor.
        converged = (
            previous_best is not None and bool(np.array_equal(best, previous_best))
        ) or step_angle <= convergence_tol_deg
        previous_best = best
    # Report distance to the final estimate even when the iteration budget was exhausted.
    aligned, _ = _align_measured_rotations(measured, estimate, parent_operators, child_operators)
    residuals = _rotation_angles_deg_from_matrices(
        np.einsum("nij,kj->nik", aligned, estimate, optimize=True)
    )
    return estimate, residuals, iterations, converged


def _double_coset_seed(
    measured: np.ndarray,
    *,
    parent_operators: np.ndarray,
    child_operators: np.ndarray,
) -> np.ndarray:
    """A starting estimate derived from the data alone, with no nominal OR.

    The first measurement is reduced to its minimum-angle (maximum-trace)
    representative within the double coset ``G_c V_0 G_p`` — the disorientation
    description of the relationship that pair shows. Measurements belonging to
    different variants of one relationship differ exactly by a parent symmetry
    operation, which the coset absorbs, so every other pair has an equivalent
    description close to this one and `_fit_from_seed` will find it.

    Only one measurement is reduced, deliberately. Averaging the reduced
    representatives of *all* measurements looks more robust and is not: the
    maximum-trace element is not unique when the relationship's rotation is
    itself symmetric, and different pairs then reduce to different tied
    representatives whose mean is a rotation none of them shows. Bain is the
    concrete failure — 45 deg about <100> with three variants averages to a
    meaningless 27 deg. Seeding from one pair and letting the alignment step
    resolve every other pair against it breaks the ties consistently.

    Any symmetry-equivalent description states the same relationship, so
    downstream comparisons must remain symmetry-reduced (they are).
    """

    candidates = np.einsum(
        "aij,jk,bkl->abil",
        child_operators,
        measured[0],
        parent_operators,
        optimize=True,
    ).reshape(-1, 3, 3)
    traces = np.trace(candidates, axis1=-2, axis2=-1)
    return np.ascontiguousarray(candidates[int(np.argmax(traces))])


def fit_orientation_relationship(
    parent_orientations: OrientationSet,
    child_orientations: OrientationSet,
    nominal: OrientationRelationship,
    *,
    max_iterations: int = 20,
    convergence_tol_deg: float = 1e-8,
    provenance: ProvenanceRecord | None = None,
    pair_weights: ArrayLike | None = None,
) -> OrientationRelationshipFitReport:
    """Fit the operative orientation relationship to measured pairs.

    Purpose: estimates the parent-to-child rotation that best explains
    measured parent/child orientation pairs — the step beyond
    ``or_deviation``: instead of only quantifying departure from a nominal
    relationship, it refines the relationship itself (e.g. starting from
    Kurdjumov-Sachs and recovering the operative Greninger-Troiano-like OR).

    Algorithm: each pair's measured crystal-to-crystal map ``C^T P`` is
    aligned to the current estimate through the parent and child symmetry
    groups (the equivalent description nearest the estimate), the aligned
    rotations are averaged with the quaternion eigen-mean (Markley), and the
    align/average steps iterate to convergence. This is the standard
    symmetry-aware rotation-averaging route used for parent/child OR
    refinement (MTEX ``calcParent2Child`` is the parity reference).

    Inputs: paired ``OrientationSet`` objects matching the nominal
    relationship's phases and sharing a specimen frame; the nominal
    relationship supplies the starting estimate, phases, and symmetry groups.

    Output: an ``OrientationRelationshipFitReport`` (see its ``describe()``).

    ``pair_weights`` supplies one finite non-negative scalar per pair (equal
    weights by default). At least one must be positive. Use independently
    justified reliability weights, or zero to exclude a suspect pair while
    retaining its residual. The weights are normalized and stored in the
    report; they are not inferred uncertainties or automatic outlier rejection.
    See ``docs/site/theory/orientation_relationship_determination.md`` and
    the weighted OR worked examples for the objective and analytic checks.
    """

    if len(parent_orientations) != len(child_orientations):
        raise ValueError(
            "parent_orientations and child_orientations must be paired (equal length)."
        )
    if len(parent_orientations) == 0:
        raise ValueError("fit_orientation_relationship requires at least one pair.")
    if not phases_semantically_match(parent_orientations.phase, nominal.parent_phase):
        raise ValueError("parent_orientations.phase must match the nominal parent phase.")
    if not phases_semantically_match(child_orientations.phase, nominal.child_phase):
        raise ValueError("child_orientations.phase must match the nominal child phase.")
    if parent_orientations.specimen_frame != child_orientations.specimen_frame:
        raise ValueError("Parent and child orientations must share a specimen frame.")
    parent_operators, child_operators = _symmetry_operator_pair(nominal)
    measured = _measured_parent_to_child(parent_orientations, child_orientations)
    estimate, residuals, iterations, converged = _fit_from_seed(
        measured,
        nominal.parent_to_child_rotation.as_matrix(),
        parent_operators=parent_operators,
        child_operators=child_operators,
        max_iterations=max_iterations,
        convergence_tol_deg=convergence_tol_deg,
        pair_weights=pair_weights,
    )
    fitted_rotation = Rotation.from_matrix(estimate).canonicalized()
    fitted = OrientationRelationship(
        name=f"{nominal.name}_fitted",
        parent_phase=nominal.parent_phase,
        child_phase=nominal.child_phase,
        parent_to_child_rotation=fitted_rotation,
        provenance=provenance or nominal.provenance,
    )
    deviation = _symmetry_reduced_angle_between_deg(
        estimate,
        nominal.parent_to_child_rotation.as_matrix(),
        child_operators=child_operators,
        parent_operators=parent_operators,
    )
    return OrientationRelationshipFitReport(
        relationship=fitted,
        nominal_name=nominal.name,
        residuals_deg=residuals,
        iterations=iterations,
        converged=converged,
        deviation_from_nominal_deg=deviation,
        provenance=provenance or nominal.provenance,
        pair_weights=_normalized_pair_weights(pair_weights, len(parent_orientations)),
    )
