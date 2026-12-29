"""Fundamental-region keys, disorientation kernels and robust orientation centres.

Vectorized quaternion routines behind :class:`~pytex.core.orientation.Orientation`
and :class:`~pytex.core.orientation.OrientationSet`. Private part of
:mod:`pytex.core.orientation`; import from there.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from pytex.core._angles import (
    rotation_angle_between_quaternions_rad,
    rotation_angle_from_quaternion_rad,
)
from pytex.core._arrays import (
    normalize_quaternion,
)
from pytex.core._orientation_euler import _safe_arccos
from pytex.core.provenance import ProvenanceRecord
from pytex.core.quaternions import (
    CANONICAL_HEMISPHERE_DECIMALS,
    canonical_quaternions,
    matrices_to_quaternions,
    quaternions_multiply,
    quaternions_to_matrices,
)

# Re-exported so that `from pytex.core.orientation import ...` keeps working
# for the quaternion primitives this module does not call itself.
from pytex.core.quaternions import (
    quaternions_from_axes_angles as quaternions_from_axes_angles,
)
from pytex.core.quaternions import (
    quaternions_to_axes_angles as quaternions_to_axes_angles,
)
from pytex.core.symmetry import SymmetrySpec

if TYPE_CHECKING:
    from pytex.core._orientation_model import Rotation
    from pytex.core._orientation_set import OrientationSet


def _batched_fundamental_representatives(
    quaternions: np.ndarray,
    *,
    crystal_operators: np.ndarray,
    specimen_operators: np.ndarray,
) -> np.ndarray:
    """Fundamental-region representative quaternion for each input orientation.

    For every orientation this builds the symmetry orbit ``specimen_op @ R @
    crystal_op`` and returns the orbit quaternion that is the lexicographically
    largest canonical quaternion -- exactly the representative selected by
    ``_canonical_quaternion_index`` / the minimum ``_fundamental_region_key`` in
    the per-orientation scalar path, but vectorised over the whole set.
    """

    quaternion_array = np.asarray(quaternions, dtype=np.float64)
    count = quaternion_array.shape[0]
    if count == 0:
        return np.empty((0, 4), dtype=np.float64)
    matrices = quaternions_to_matrices(quaternion_array)
    left_applied = np.einsum("aij,njk->naik", specimen_operators, matrices, optimize=True)
    orbit = np.einsum("naik,bkl->nabil", left_applied, crystal_operators, optimize=True)
    orbit = orbit.reshape(count, -1, 3, 3)
    orbit_count = orbit.shape[1]
    orbit_quaternions = matrices_to_quaternions(orbit.reshape(-1, 3, 3)).reshape(
        count, orbit_count, 4
    )
    # Canonicalise (canonical hemisphere, unit norm, rounded) only to choose the
    # representative.
    canonical = canonical_quaternions(orbit_quaternions.reshape(-1, 4)).reshape(
        count, orbit_count, 4
    )
    rounded = np.round(canonical, CANONICAL_HEMISPHERE_DECIMALS)
    # Per-row lexicographic argmax over the orbit by (w, x, y, z), narrowing ties.
    valid = np.ones((count, orbit_count), dtype=bool)
    for component in range(4):
        masked = np.where(valid, rounded[:, :, component], -np.inf)
        column_max = masked.max(axis=1, keepdims=True)
        valid &= rounded[:, :, component] >= column_max
    selected = np.argmax(valid, axis=1)
    return np.ascontiguousarray(orbit_quaternions[np.arange(count), selected])


def _canonicalize_quaternion(quaternion: ArrayLike) -> np.ndarray:
    """One quaternion in the canonical hemisphere (see ``canonical_quaternions``)."""

    return np.asarray(canonical_quaternions(normalize_quaternion(quaternion)[None, :])[0])


def _canonical_quaternion_index(quaternions: np.ndarray) -> int:
    candidates = np.asarray(quaternions, dtype=np.float64)
    canonical = np.stack([_canonicalize_quaternion(candidate) for candidate in candidates], axis=0)
    rounded = np.round(canonical, decimals=CANONICAL_HEMISPHERE_DECIMALS)
    return int(np.lexsort((rounded[:, 3], rounded[:, 2], rounded[:, 1], rounded[:, 0]))[-1])


def _exact_fundamental_region_key_from_quaternion(
    quaternion: ArrayLike,
) -> tuple[float, float, float, float]:
    canonical = np.round(
        _canonicalize_quaternion(quaternion), decimals=CANONICAL_HEMISPHERE_DECIMALS
    )
    return (
        -float(canonical[0]),
        -float(canonical[1]),
        -float(canonical[2]),
        -float(canonical[3]),
    )


def _fundamental_region_key(
    rotation: Rotation, symmetry: SymmetrySpec | None
) -> tuple[float, float, float, float]:
    del symmetry
    return _exact_fundamental_region_key_from_quaternion(rotation.quaternion)


def _grid_axis_values(
    start_deg: float,
    stop_deg: float,
    step_deg: float,
    *,
    periodic: bool,
) -> np.ndarray:
    if step_deg <= 0.0:
        raise ValueError("Euler-grid step sizes must be strictly positive.")
    if stop_deg <= start_deg:
        raise ValueError("Euler-grid stop values must be larger than the starts.")
    if periodic:
        values = np.arange(start_deg, stop_deg, step_deg, dtype=np.float64)
    else:
        values = np.arange(start_deg, stop_deg + 0.5 * step_deg, step_deg, dtype=np.float64)
    if values.size == 0:
        raise ValueError("Euler-grid generation produced no support orientations.")
    values = np.ascontiguousarray(values, dtype=np.float64)
    values.setflags(write=False)
    return values


def _require_grid_spacing(spacing_deg: float) -> float:
    spacing = float(spacing_deg)
    if not np.isfinite(spacing) or spacing <= 0.0 or spacing > 360.0:
        raise ValueError("spacing_deg must be finite and satisfy 0 < spacing_deg <= 360.")
    return spacing


def _orientation_grid_provenance(
    *,
    method: str,
    spacing_deg: float,
    note: str,
    provenance: ProvenanceRecord | None,
) -> ProvenanceRecord | None:
    if provenance is not None:
        return provenance
    return ProvenanceRecord(
        source_system="pytex.orientation_grid",
        metadata={
            "method": method,
            "spacing_deg": f"{float(spacing_deg):.12g}",
        },
        notes=(note,),
    )


def _canonicalize_quaternion_rows(quaternions: np.ndarray) -> np.ndarray:
    canonical = canonical_quaternions(np.asarray(quaternions, dtype=np.float64))
    canonical.setflags(write=False)
    return canonical


def _quaternion_left_matrices(quaternions: np.ndarray) -> np.ndarray:
    """Matrices ``L`` with ``L @ q = p * q`` for each ``p`` in ``quaternions``."""

    w, x, y, z = np.moveaxis(np.asarray(quaternions, dtype=np.float64), -1, 0)
    return np.stack(
        [
            np.stack([w, -x, -y, -z], axis=-1),
            np.stack([x, w, -z, y], axis=-1),
            np.stack([y, z, w, -x], axis=-1),
            np.stack([z, -y, x, w], axis=-1),
        ],
        axis=-2,
    )


def _quaternion_right_matrices(quaternions: np.ndarray) -> np.ndarray:
    """Matrices ``R`` with ``R @ q = q * p`` for each ``p`` in ``quaternions``."""

    w, x, y, z = np.moveaxis(np.asarray(quaternions, dtype=np.float64), -1, 0)
    return np.stack(
        [
            np.stack([w, -x, -y, -z], axis=-1),
            np.stack([x, w, z, -y], axis=-1),
            np.stack([y, -z, w, x], axis=-1),
            np.stack([z, y, -x, w], axis=-1),
        ],
        axis=-2,
    )


@lru_cache(maxsize=32)
def _disorientation_scalar_projection_cached(
    left_key: bytes,
    right_key: bytes,
    left_count: int,
    right_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """The symmetry-conjugation of a relative quaternion, as linear algebra.

    ``p * q * r^-1`` is *linear* in ``q``, so each operator pair is a 4x4 matrix
    and the whole symmetry reduction becomes one matrix product. Two things are
    returned, because the reduction needs them for different reasons:

    - ``projection``, the first row of each matrix. ``|projection @ q|`` is the
      absolute scalar part of every conjugated candidate, which is all that is
      needed to find *which* operator pair minimizes the angle.
    - ``actions``, the full 4x4 matrices. Once the winner is known, the answer
      wants its whole quaternion, not just the scalar part: an angle recovered
      from ``w`` alone cannot resolve better than about ``3e-08`` radians near
      the identity, and a disorientation between symmetry-equivalent
      orientations *is* the identity. See `pytex.core._angles`.
    """

    left_quaternions = matrices_to_quaternions(
        np.frombuffer(left_key, dtype=np.float64).reshape(left_count, 3, 3)
    )
    right_quaternions = matrices_to_quaternions(
        np.frombuffer(right_key, dtype=np.float64).reshape(right_count, 3, 3)
    )
    # q -> p * q; then q -> q * conj(r). Composing gives R(conj(r)) @ L(p),
    # whose first row is the linear functional for the scalar part.
    left_action = _quaternion_left_matrices(left_quaternions)
    conjugates = right_quaternions * np.array([1.0, -1.0, -1.0, -1.0])
    right_action = _quaternion_right_matrices(conjugates)
    combined = np.einsum("bij,ajk->abik", right_action, left_action, optimize=True)
    actions = combined.reshape(-1, 4, 4)
    projection = actions[:, 0, :]

    # Only |a . q| matters, so rows that agree up to an overall sign are
    # redundant. For same-phase cubic symmetry this collapses 24 x 24 operator
    # pairs to 24 distinct functionals, cutting the reduction's memory traffic
    # by the same factor without changing any result.
    leading = np.argmax(np.abs(projection) > 1e-12, axis=1)
    signs = np.sign(projection[np.arange(projection.shape[0]), leading])
    signs[signs == 0.0] = 1.0
    canonical = np.round(projection * signs[:, None], 12)
    _, unique_rows = np.unique(canonical, axis=0, return_index=True)
    kept = np.sort(unique_rows)
    return (
        np.ascontiguousarray(projection[kept]),
        np.ascontiguousarray(actions[kept]),
    )


def _disorientation_scalar_projection(
    left_operators: np.ndarray,
    right_operators: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    left = np.ascontiguousarray(np.asarray(left_operators, dtype=np.float64))
    right = np.ascontiguousarray(np.asarray(right_operators, dtype=np.float64))
    return _disorientation_scalar_projection_cached(
        left.tobytes(), right.tobytes(), left.shape[0], right.shape[0]
    )


def _reduced_pair_disorientation_angles_from_quaternions(
    relative_quaternions: np.ndarray,
    left_operators: np.ndarray,
    right_operators: np.ndarray,
    *,
    max_block_elements: int = 8_000_000,
) -> np.ndarray:
    """Symmetry-reduced disorientation angle of each relative quaternion.

    Equivalent to ``min over S_l, S_r of angle(S_l @ M @ S_r^T)``, but expressed
    as one dense matrix product per block instead of a chain of einsums over
    the operator groups: ``angle = 2 * arccos(max_k |a_k . q|)``.
    """

    quaternions = np.asarray(relative_quaternions, dtype=np.float64)
    total = quaternions.shape[0]
    if total == 0:
        return np.empty(0, dtype=np.float64)
    projection, actions = _disorientation_scalar_projection(left_operators, right_operators)
    per_row = max(projection.shape[0], 1)
    block = max(1, int(max_block_elements // per_row))
    angles = np.empty(total, dtype=np.float64)
    for start in range(0, total, block):
        stop = min(start + block, total)
        rows = quaternions[start:stop]
        scalars = np.abs(rows @ projection.T)
        winners = np.argmax(scalars, axis=1)
        # The winning operator pair is found from the scalar parts, but the
        # angle is taken from the winner's whole quaternion. Applying the 4x4
        # once per distinct winner keeps that to at most one small matmul per
        # operator pair and never materializes a per-row stack of matrices.
        conjugated = np.empty_like(rows)
        for index in np.unique(winners):
            selected = winners == index
            conjugated[selected] = rows[selected] @ actions[index].T
        angles[start:stop] = rotation_angle_from_quaternion_rad(conjugated)
    return angles


def _reduced_pair_disorientation_angles(
    relative_matrices: np.ndarray,
    left_operators: np.ndarray,
    right_operators: np.ndarray,
    *,
    max_block_elements: int = 8_000_000,
) -> np.ndarray:
    """Symmetry-reduced disorientation angle of each relative rotation.

    Returns ``min over S_l, S_r of angle(S_l @ M @ S_r^T)`` per matrix ``M``.
    Callers that already hold quaternions should use
    :func:`_reduced_pair_disorientation_angles_from_quaternions` and skip the
    matrix round trip entirely.
    """

    matrices = np.asarray(relative_matrices, dtype=np.float64)
    if matrices.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    return _reduced_pair_disorientation_angles_from_quaternions(
        matrices_to_quaternions(matrices),
        left_operators,
        right_operators,
        max_block_elements=max_block_elements,
    )


#: Below this angle two orientations are the same measurement, in radians.
#: A pair angle recovered from a quaternion dot product resolves to about
#: ``2e-8`` rad — ``arccos`` loses half its significant digits at the endpoint
#: — so anything under a microradian, a ten-thousandth of a degree, is
#: floating-point residue and not a separation. Used only to recognise a
#: degenerate cluster, never to compare physical angles.
_INDISTINGUISHABLE_ANGLE_RAD = 1e-6


@lru_cache(maxsize=32)
def _group_minimum_nonidentity_angle_cached(operators_key: bytes, count: int) -> float:
    """Smallest rotation angle among the group's non-identity operators, in radians.

    Purpose
    -------
    The certificate constant behind the single-branch medoid in
    :func:`_disorientation_medoid_index`. For the proper cubic group this is
    the 90-degree four-fold rotation; for hexagonal, the 60-degree six-fold;
    for a group with no non-identity operator there is nothing to beat the
    identity branch, so the answer is infinite.

    Returns
    -------
    float
        The angle in radians, or ``inf`` for the trivial group.
    """

    operators = np.frombuffer(operators_key, dtype=np.float64).reshape(count, 3, 3)
    traces = np.einsum("nii->n", operators)
    angles = _safe_arccos(0.5 * (traces - 1.0))
    non_identity = angles[angles > 1e-9]
    return float(non_identity.min()) if non_identity.size else float("inf")


@lru_cache(maxsize=64)
def _operator_quaternions_cached(operators_key: bytes, count: int) -> np.ndarray:
    quaternions = matrices_to_quaternions(
        np.frombuffer(operators_key, dtype=np.float64).reshape(count, 3, 3)
    )
    quaternions.setflags(write=False)
    return quaternions


def _operator_quaternions(operators: np.ndarray) -> np.ndarray:
    """Quaternions of a symmetry group's operator matrices, computed once per group.

    Grain statistics convert the same 24 (or 12, or 2) operators for every
    grain of a map; validating and converting them each time cost more than
    the grain arithmetic for small grains. The result is read-only.
    """

    array = np.ascontiguousarray(np.asarray(operators, dtype=np.float64))
    return _operator_quaternions_cached(array.tobytes(), array.shape[0])


def _group_minimum_nonidentity_angle(operators: np.ndarray) -> float:
    array = np.ascontiguousarray(np.asarray(operators, dtype=np.float64))
    return _group_minimum_nonidentity_angle_cached(array.tobytes(), array.shape[0])


def _align_quaternions_to_common_branch(
    quaternions: np.ndarray,
    symmetry_quaternions: np.ndarray,
) -> np.ndarray:
    """Re-express each orientation on the symmetry branch nearest the first one.

    Every ``q * s`` for ``s`` in the crystal group names the same orientation.
    Which of them is stored is an accident of how the measurement was reported,
    and it is that accident — not the crystallography — that forces a pairwise
    disorientation to search the group. Choosing, once per member, the branch
    closest to the set's first member removes the accident, after which the
    plain quaternion dot product carries the pair angle.
    """

    variants = quaternions_multiply(
        quaternions[:, None, :],
        symmetry_quaternions[None, :, :],
    )
    scores = np.abs(variants @ quaternions[0])
    best = np.argmax(scores, axis=1)
    aligned = variants[np.arange(variants.shape[0]), best]
    signs = np.where(aligned @ quaternions[0] < 0.0, -1.0, 1.0)
    return np.ascontiguousarray(aligned * signs[:, None])


_TRIMED_MIN_COUNT = 4096


"""Above this many members a certified set's medoid is found by trimed."""


def _trimed_single_branch_medoid_index(aligned: np.ndarray, *, tie_rtol: float) -> int:
    """The medoid of quaternions on a common branch, without every row sum.

    The single-branch pair angle ``d(i, j) = 2 arccos |q_i . q_j|`` is the
    rotation metric, so the triangle inequality bounds any member's total
    ``S_j`` from one evaluated row ``i``: ``S_j >= |S_i - n d(i, j)|``
    (Newling and Fleuret, *A Sub-Quadratic Exact Medoid Algorithm*, AISTATS
    2017). Members are visited in a fixed pseudo-random order; a member whose
    bound already exceeds the best total found so far, plus the tie tolerance,
    cannot be the minimum or tied with it and is skipped. Every member within
    the tie tolerance of the minimum is therefore evaluated, and the
    lowest-index rule of :func:`_disorientation_medoid_index` picks the same
    member the full row sums would.

    ``arccos`` near 1 is accurate only to about 1.5e-8 rad, so the triangle
    inequality holds to that tolerance; a margin of ``n * 1e-7`` rad on the
    bound covers it at a negligible cost in pruning.
    """

    count = aligned.shape[0]
    lower = np.zeros(count, dtype=np.float64)
    totals = np.full(count, np.inf, dtype=np.float64)
    margin = 1e-7 * count
    best = np.inf
    order = np.random.default_rng(0x5EED).permutation(count)
    for index in order.tolist():
        if lower[index] > best + tie_rtol * max(best, 1.0) + margin:
            continue
        row = np.abs(aligned @ aligned[index])
        np.minimum(row, 1.0, out=row)
        np.arccos(row, out=row)
        row *= 2.0
        total = float(row.sum())
        totals[index] = total
        best = min(best, total)
        row *= count
        np.subtract(row, total, out=row)
        np.abs(row, out=row)
        np.maximum(lower, row, out=lower)
    tied = totals <= best + tie_rtol * max(abs(best), 1.0)
    return int(np.flatnonzero(tied)[0])


def _single_branch_pair_angle_row_sums(
    aligned: np.ndarray,
    *,
    max_pairs_per_block: int,
) -> np.ndarray:
    """Row sums of the pairwise angle matrix for quaternions on a common branch.

    With the branch fixed the pair angle is ``2 * arccos |q_i . q_j|``, so a
    whole block of rows is one dense matrix product rather than a
    symmetry-reduced evaluation per pair. The matrix is symmetric, so only its
    upper triangle is evaluated and each pair is credited to both of its
    members; the blocking keeps an ``(n, n)`` array from ever existing.
    """

    count = aligned.shape[0]
    rows_per_block = max(1, int(max_pairs_per_block // count))
    totals = np.zeros(count, dtype=np.float64)
    for start in range(0, count, rows_per_block):
        stop = min(start + rows_per_block, count)
        block = aligned[start:stop] @ aligned[start:].T
        np.abs(block, out=block)
        np.minimum(block, 1.0, out=block)
        np.arccos(block, out=block)
        width = stop - start
        # The leading square is this block against itself: symmetric, and
        # already complete, so its row sums stand as they are.
        totals[start:stop] += block[:, :width].sum(axis=1)
        trailing = block[:, width:]
        if trailing.size:
            totals[start:stop] += trailing.sum(axis=1)
            totals[stop:] += trailing.sum(axis=0)
    totals *= 2.0
    return totals


def _common_branch_and_spread(
    quaternions: np.ndarray,
    operators: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Members on one symmetry branch, how far they spread, and the exactness bound.

    Returns the aligned quaternions, the largest angle from any member to the
    set's mean orientation in radians, and half the group's smallest
    non-identity rotation — the threshold under which a single branch already
    carries the true disorientation.
    """

    certificate_rad = 0.5 * _group_minimum_nonidentity_angle(operators)
    aligned = _align_quaternions_to_common_branch(
        quaternions,
        _operator_quaternions(operators),
    )
    mean = aligned.sum(axis=0)
    norm = float(np.linalg.norm(mean))
    if norm <= 0.0:
        return aligned, float("inf"), certificate_rad
    deviations = rotation_angle_between_quaternions_rad(aligned, mean / norm)
    return aligned, float(deviations.max()), certificate_rad


def _certified_single_branch_row_sums(
    quaternions: np.ndarray,
    operators: np.ndarray,
    *,
    max_pairs_per_block: int,
) -> np.ndarray | None:
    r"""Row sums of the disorientation matrix without searching the group.

    Purpose
    -------
    The fast path behind :func:`_disorientation_medoid_index`, and the reason a
    grain reference orientation is affordable on a full-size map. The
    disorientation is ``min over S_l, S_r in G of angle(S_l M S_r)``, and the
    rotation angle is a bi-invariant metric, so for every pair of operators

    .. math:: \angle(S_l M S_r) \ge \angle(S_l S_r) - \angle(M).

    ``S_l S_r`` runs over the group. Where it is the identity the conjugate has
    exactly ``angle(M)``, so those branches never improve on the one already
    held; where it is not, the angle is at least ``theta_min - angle(M)`` with
    ``theta_min`` the smallest non-identity rotation in the group — 90 degrees
    for cubic, 60 for hexagonal. An angle already below ``theta_min / 2``
    therefore *is* the disorientation, and the remaining functionals cannot
    lower it.

    The members are first brought onto the branch nearest their mean, which
    makes the certificate a single ``O(n)`` test: if every member lies within
    ``theta_min / 4`` of that mean, the triangle inequality puts every pair
    below the threshold.

    Returns
    -------
    np.ndarray or None
        The row sums, or ``None`` when the certificate does not hold and the
        caller must search the full group.
    """

    aligned, spread_rad, certificate_rad = _common_branch_and_spread(quaternions, operators)
    if 2.0 * spread_rad >= certificate_rad:
        return None
    return _single_branch_pair_angle_row_sums(
        aligned,
        max_pairs_per_block=max_pairs_per_block,
    )


def _exact_pair_angle_row_sums(
    quaternions: np.ndarray,
    operators: np.ndarray,
    *,
    max_pairs_per_block: int,
) -> np.ndarray:
    """Row sums of the pairwise disorientation matrix, searching the full group."""

    count = quaternions.shape[0]
    conjugates = quaternions * np.array([1.0, -1.0, -1.0, -1.0])
    rows_per_block = max(1, int(max_pairs_per_block // count))
    totals = np.zeros(count, dtype=np.float64)
    for start in range(0, count, rows_per_block):
        stop = min(start + rows_per_block, count)
        relative = quaternions_multiply(
            conjugates[start:stop, None, :], quaternions[None, :, :]
        ).reshape(-1, 4)
        angles = _reduced_pair_disorientation_angles_from_quaternions(
            relative, operators, operators
        ).reshape(stop - start, count)
        totals[start:stop] = angles.sum(axis=1)
    return totals


def _aligned_to_reference(
    variants: np.ndarray,
    reference: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Each member on its branch nearest ``reference``, and its angle to it in radians.

    ``variants`` holds every member times every group operator, shape
    ``(n, |G|, 4)``, so trying several references costs one product each.
    """

    dots = variants @ reference
    best = np.argmax(np.abs(dots), axis=1)
    rows = np.arange(variants.shape[0])
    aligned = variants[rows, best] * np.where(dots[rows, best] < 0.0, -1.0, 1.0)[:, None]
    return np.ascontiguousarray(aligned), rotation_angle_between_quaternions_rad(
        aligned, reference
    )


def _core_and_outlier_row_sums(
    quaternions: np.ndarray,
    aligned: np.ndarray,
    operators: np.ndarray,
    certificate_rad: float,
    *,
    max_pairs_per_block: int,
) -> np.ndarray:
    r"""Exact disorientation row sums for a set with a coherent core and outliers.

    Purpose
    -------
    A measured grain is usually one tight cluster plus a few points that are
    not: mis-indexed pixels, or a twin absorbed by small-grain cleanup. One
    such point defeats the whole-set certificate of
    :func:`_certified_single_branch_row_sums`, and searching the symmetry group
    for every one of the ``n^2`` pairs then costs a full group reduction per
    pair. This splits the work instead.

    Method
    ------
    Choose a centre ``r`` and put every member on its branch nearest ``r``.
    Members closer to ``r`` than half the certificate angle form the core.
    For two core members the triangle inequality bounds the single-branch
    angle by the sum of their distances to ``r``, which is below the
    certificate, so that angle *is* their disorientation (the argument of
    :func:`_certified_single_branch_row_sums`, applied pair by pair). Only
    rows touching an outlier are reduced over the group. The result is exact
    whatever centre is chosen; the centre only decides how much of the set is
    core, so it is chosen to make the core as large as possible.
    """

    variants = quaternions_multiply(
        quaternions[:, None, :],
        _operator_quaternions(operators)[None, :, :],
    )
    count = quaternions.shape[0]
    core_radius = 0.5 * certificate_rad
    sample = np.unique(np.linspace(0, count - 1, num=min(count, 9)).astype(np.int64))
    mean = aligned.sum(axis=0)
    centres = [aligned[index] for index in sample]
    if np.linalg.norm(mean) > 0.0:
        centres.insert(0, mean / np.linalg.norm(mean))
    best_aligned = aligned
    best_core = np.zeros(count, dtype=bool)
    for centre in centres:
        candidate, distances = _aligned_to_reference(variants, centre)
        core = distances < core_radius
        if core.sum() > best_core.sum():
            best_aligned, best_core = candidate, core
    if best_core.any():
        # Re-centre on the core's own mean; adopt it only if the core grows.
        core_mean = best_aligned[best_core].sum(axis=0)
        norm = float(np.linalg.norm(core_mean))
        if norm > 0.0:
            candidate, distances = _aligned_to_reference(variants, core_mean / norm)
            core = distances < core_radius
            if core.sum() > best_core.sum():
                best_aligned, best_core = candidate, core

    totals = np.zeros(count, dtype=np.float64)
    core_indices = np.flatnonzero(best_core)
    outlier_indices = np.flatnonzero(~best_core)
    if core_indices.size > 1:
        totals[core_indices] = _single_branch_pair_angle_row_sums(
            best_aligned[core_indices],
            max_pairs_per_block=max_pairs_per_block,
        )
    if outlier_indices.size:
        conjugates = quaternions * np.array([1.0, -1.0, -1.0, -1.0])
        rows_per_block = max(1, int(max_pairs_per_block // count))
        for start in range(0, outlier_indices.size, rows_per_block):
            rows = outlier_indices[start : start + rows_per_block]
            relative = quaternions_multiply(
                conjugates[rows, None, :], quaternions[None, :, :]
            ).reshape(-1, 4)
            angles = _reduced_pair_disorientation_angles_from_quaternions(
                relative, operators, operators
            ).reshape(rows.size, count)
            # Each outlier row is complete; its core columns are the outlier's
            # share of the core members' totals (the matrix is symmetric).
            totals[rows] = angles.sum(axis=1)
            totals[core_indices] += angles[:, core_indices].sum(axis=0)
    return totals


def _disorientation_medoid_index(
    orientations: OrientationSet,
    *,
    symmetry_aware: bool = True,
    max_pairs_per_block: int = 4_000_000,
    tie_rtol: float = 1e-9,
) -> int:
    """Index of the member with the least total disorientation to the others.

    Equivalent to summing the full pairwise matrix, but the row sums are
    accumulated in blocks so an n-member set never allocates an ``(n, n)``
    array.

    Grains routinely contain members whose total disorientation agrees to the
    last few bits — a symmetric cluster has no unique medoid. Choosing by bare
    ``argmin`` would then let the summation order, the BLAS build or the
    machine decide the grain reference orientation. Members within
    ``tie_rtol`` of the minimum are therefore treated as tied and the lowest
    index wins, which is reproducible everywhere. The tolerance sits many
    orders of magnitude below any physically meaningful separation.

    A cluster whose members are all one orientation is the limiting case: every
    total is zero, ``tie_rtol`` has nothing to be relative to, and the answer
    would be decided by arithmetic residue alone. Such a set is recognised up
    front and answered with the lowest index, by definition rather than by
    accident.
    """

    count = len(orientations)
    if count == 0:
        raise ValueError("A medoid requires at least one orientation.")
    if count <= 2:
        return 0
    quaternions = np.asarray(orientations.quaternions, dtype=np.float64)
    identity = np.eye(3, dtype=np.float64)[None, :, :]
    operators = (
        orientations.symmetry.operators
        if symmetry_aware and orientations.symmetry is not None
        else identity
    )
    aligned, spread_rad, certificate_rad = _common_branch_and_spread(quaternions, operators)
    if spread_rad <= _INDISTINGUISHABLE_ANGLE_RAD:
        # Every member is the same orientation to the last bit the arithmetic
        # holds, so every total is zero and no member is more central than
        # another. Answering from the floating-point residue would make the
        # grain reference orientation a property of the machine; the lowest
        # index is the reproducible choice, and it is as correct as any.
        return 0
    if 2.0 * spread_rad < certificate_rad and count > _TRIMED_MIN_COUNT:
        return _trimed_single_branch_medoid_index(aligned, tie_rtol=tie_rtol)
    if 2.0 * spread_rad < certificate_rad:
        totals = _single_branch_pair_angle_row_sums(
            aligned,
            max_pairs_per_block=max_pairs_per_block,
        )
    else:
        totals = _core_and_outlier_row_sums(
            quaternions,
            aligned,
            operators,
            certificate_rad,
            max_pairs_per_block=max_pairs_per_block,
        )
    minimum = float(totals.min())
    tied = totals <= minimum + tie_rtol * max(abs(minimum), 1.0)
    return int(np.flatnonzero(tied)[0])


def _deduplicate_orientation_set(orientations: OrientationSet) -> OrientationSet:
    keys = np.round(orientations.exact_fundamental_region_keys(), decimals=10)
    _, first_indices = np.unique(keys, axis=0, return_index=True)
    ordered = np.sort(first_indices)
    return orientations.subset(ordered)


def _deterministic_s3_quaternions(count: int) -> np.ndarray:
    if count <= 0:
        raise ValueError("count must be positive.")
    indices = np.arange(count, dtype=np.float64) + 0.5
    golden = (np.sqrt(5.0) - 1.0) / 2.0
    u1 = np.mod(indices * golden, 1.0)
    u2 = np.mod(indices * (np.sqrt(3.0) - 1.0), 1.0)
    u3 = np.mod(indices * (np.sqrt(2.0) - 1.0), 1.0)
    root_a = np.sqrt(1.0 - u1)
    root_b = np.sqrt(u1)
    quaternions = np.column_stack(
        [
            root_b * np.cos(2.0 * np.pi * u3),
            root_a * np.sin(2.0 * np.pi * u2),
            root_a * np.cos(2.0 * np.pi * u2),
            root_b * np.sin(2.0 * np.pi * u3),
        ]
    )
    return _canonicalize_quaternion_rows(quaternions)
