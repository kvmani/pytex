"""Validation, freezing and disorientation helpers shared by the crystal-map types.

Private part of :mod:`pytex.ebsd.models`; import from there.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from pytex.core._arrays import normalize_vector
from pytex.core._orientation_kernels import (
    _reduced_pair_disorientation_angles,
)
from pytex.core.frames import ReferenceFrame
from pytex.core.lattice import CrystalPlane, MillerIndex, Phase
from pytex.core.quaternions import quaternions_multiply
from pytex.core.symmetry import SymmetrySpec

if TYPE_CHECKING:
    pass


_BOUNDARY_ANGLE_ROUNDOFF_DEG = 1e-10


def _specimen_direction_vector(
    direction: str | ArrayLike,
    specimen_frame: ReferenceFrame,
) -> np.ndarray:
    if isinstance(direction, str):
        normalized = direction.strip().lower()
        axis_lookup = {label.lower(): index for index, label in enumerate(specimen_frame.axes)}
        axis_lookup.update({"x": 0, "y": 1, "z": 2})
        if normalized not in axis_lookup:
            raise ValueError(
                "Sample direction labels must be one of the specimen-frame axis labels or "
                "'x', 'y', 'z'."
            )
        vector = np.zeros(3, dtype=np.float64)
        vector[axis_lookup[normalized]] = 1.0
        return vector
    return normalize_vector(direction)


def _coerce_pole(
    pole: CrystalPlane | ArrayLike,
    *,
    phase: Phase | None,
) -> CrystalPlane:
    if isinstance(pole, CrystalPlane):
        return pole
    if phase is None:
        raise ValueError(
            "CrystalMap.pole_figure() requires OrientationSet.phase when poles are passed as "
            "raw Miller indices."
        )
    indices = np.asarray(pole, dtype=np.int64)
    if indices.shape != (3,):
        raise ValueError("Raw pole indices must have shape (3,).")
    return CrystalPlane(miller=MillerIndex(indices, phase=phase), phase=phase)


def _coerce_pole_sequence(
    poles: (
        CrystalPlane
        | ArrayLike
        | tuple[CrystalPlane | ArrayLike, ...]
        | list[CrystalPlane | ArrayLike]
    ),
    *,
    phase: Phase | None,
) -> tuple[CrystalPlane, ...]:
    if isinstance(poles, CrystalPlane):
        return (poles,)
    if isinstance(poles, np.ndarray) and poles.shape == (3,):
        return (_coerce_pole(poles, phase=phase),)
    if isinstance(poles, list | tuple):
        return tuple(_coerce_pole(pole, phase=phase) for pole in poles)
    return (_coerce_pole(poles, phase=phase),)


def _coerce_sample_direction_sequence(
    sample_directions: str | ArrayLike | tuple[str | ArrayLike, ...] | list[str | ArrayLike],
    specimen_frame: ReferenceFrame,
) -> tuple[np.ndarray, ...]:
    if isinstance(sample_directions, str):
        return (_specimen_direction_vector(sample_directions, specimen_frame),)
    if isinstance(sample_directions, np.ndarray) and sample_directions.shape == (3,):
        return (_specimen_direction_vector(sample_directions, specimen_frame),)
    if isinstance(sample_directions, list | tuple):
        if len(sample_directions) == 3 and not isinstance(sample_directions[0], str):
            candidate = np.asarray(sample_directions, dtype=np.float64)
            if candidate.shape == (3,):
                return (_specimen_direction_vector(candidate, specimen_frame),)
        return tuple(
            _specimen_direction_vector(direction, specimen_frame) for direction in sample_directions
        )
    return (_specimen_direction_vector(sample_directions, specimen_frame),)


def _canonical_phase_name(name: str) -> str:
    normalized = name.strip()
    if not normalized:
        raise ValueError("Phase names must be non-empty strings.")
    return normalized


def _readonly_int_array(
    array: ArrayLike,
    *,
    shape: tuple[int | None, ...],
    name: str,
) -> np.ndarray:
    values = np.asarray(array, dtype=np.int64)
    if values.ndim != len(shape):
        raise ValueError(f"{name} must have shape {shape}.")
    for axis, expected in enumerate(shape):
        if expected is not None and values.shape[axis] != expected:
            raise ValueError(f"{name} must have shape {shape}.")
    values = np.ascontiguousarray(values)
    values.setflags(write=False)
    return values


def _readonly_float_array(
    array: ArrayLike, *, shape: tuple[int | None, ...], name: str
) -> np.ndarray:
    values = np.asarray(array, dtype=np.float64)
    if values.ndim != len(shape):
        raise ValueError(f"{name} must have shape {shape}.")
    for axis, expected in enumerate(shape):
        if expected is not None and values.shape[axis] != expected:
            raise ValueError(f"{name} must have shape {shape}.")
    values = np.ascontiguousarray(values)
    values.setflags(write=False)
    return values


def _freeze_property_channels(
    properties: Mapping[str, ArrayLike] | None,
    *,
    point_count: int,
) -> MappingProxyType[str, np.ndarray]:
    if properties is None:
        return MappingProxyType({})
    frozen: dict[str, np.ndarray] = {}
    for name, values in dict(properties).items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("CrystalMap property channel names must be non-empty strings.")
        array = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
        if array.shape != (point_count,):
            raise ValueError(
                f"CrystalMap property channel '{name}' must have one value per map point "
                f"(expected shape ({point_count},), got {array.shape})."
            )
        array.setflags(write=False)
        frozen[name] = array
    return MappingProxyType(frozen)


def _rotation_angles_from_matrices(matrices: np.ndarray) -> np.ndarray:
    traces = np.trace(matrices, axis1=1, axis2=2)
    cos_theta = np.clip((traces - 1.0) * 0.5, -1.0, 1.0)
    return np.asarray(np.arccos(cos_theta), dtype=np.float64)


def _relative_rotation_matrices(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    # Crystal-frame relative rotation (left^T @ right): crystal symmetry then
    # reduces through fixed left/right operator products in
    # _disorientation_angles_from_relative_matrices.
    return np.asarray(
        np.einsum("nji,njk->nik", left, right, optimize=True),
        dtype=np.float64,
    )


def _disorientation_angles_from_relative_matrices(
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
    # Shares the core quaternion kernel: one dense product per memory-bounded
    # block, instead of expanding an (n, |S_l|, |S_r|, 3, 3) candidate array
    # that grows without limit in the number of pairs.
    return _reduced_pair_disorientation_angles(relative_matrices, left_ops, right_ops)


def _batched_branch_means(
    quaternions: np.ndarray,
    members: np.ndarray,
    groups: np.ndarray,
    group_count: int,
    starts: np.ndarray,
    operator_quaternions: np.ndarray,
    *,
    max_iterations: int = 10,
    max_block_elements: int = 4_000_000,
) -> np.ndarray:
    """:meth:`OrientationSet.mean_orientation` for many member sets at once.

    ``members[i]`` belongs to set ``groups[i]``; a point may belong to several
    sets. Each set runs the scalar method's iteration: start at ``starts[g]``,
    put every member on its symmetry branch nearest the current estimate, take
    the dominant eigenvector of the weighted outer-product accumulator, and stop
    on the same convergence test or after ``max_iterations``. Converged sets are
    frozen while the others continue, so each set follows exactly its own
    sequence of estimates. Members are processed in blocks, which bounds the
    ``(members, |G|, 4)`` branch array.

    Returns the final estimates, not yet canonicalized.
    """

    counts = np.bincount(groups, minlength=group_count).astype(np.float64)
    weights = 1.0 / counts[groups]
    reference = np.array(starts, dtype=np.float64, copy=True)
    active = counts > 0
    block = max(1, max_block_elements // (4 * operator_quaternions.shape[0]))
    upper = [(i, j) for i in range(4) for j in range(i, 4)]
    for _ in range(max_iterations):
        if not np.any(active):
            break
        live = active[groups]
        live_members, live_groups, live_weights = members[live], groups[live], weights[live]
        accumulator = np.zeros((group_count, 4, 4), dtype=np.float64)
        for start in range(0, live_members.size, block):
            stop = start + block
            candidates = quaternions_multiply(
                quaternions[live_members[start:stop]][:, None, :],
                operator_quaternions[None, :, :],
            )
            dots = np.einsum("bki,bi->bk", candidates, reference[live_groups[start:stop]])
            best = np.argmax(np.abs(dots), axis=1)
            rows = np.arange(best.size)
            signs = np.sign(dots[rows, best])
            signs[signs == 0.0] = 1.0
            selected = candidates[rows, best] * signs[:, None]
            block_groups = live_groups[start:stop]
            block_weights = live_weights[start:stop]
            for i, j in upper:
                total = np.bincount(
                    block_groups,
                    weights=block_weights * selected[:, i] * selected[:, j],
                    minlength=group_count,
                )
                accumulator[:, i, j] += total
                if i != j:
                    accumulator[:, j, i] += total
        indices = np.flatnonzero(active)
        eigenvalues, eigenvectors = np.linalg.eigh(accumulator[indices])
        dominant = np.argmax(eigenvalues, axis=1)
        updated = eigenvectors[np.arange(indices.size), :, dominant]
        previous = reference[indices]
        updated[np.einsum("gi,gi->g", updated, previous) < 0.0] *= -1.0
        converged = np.isclose(
            np.abs(np.einsum("gi,gi->g", updated, previous)), 1.0, rtol=0.0, atol=1e-12
        )
        reference[indices] = updated
        active[indices[converged]] = False
    return reference


def _symmetry_operators_or_identity(symmetry: SymmetrySpec | None) -> np.ndarray:
    if symmetry is None:
        return np.eye(3, dtype=np.float64)[None, :, :]
    return np.asarray(symmetry.operators, dtype=np.float64)


def _connected_grain_labels(
    point_count: int, joined_pairs: np.ndarray, *, source_labels: np.ndarray | None = None
) -> np.ndarray:
    """Label every observed point using the supplied undirected grain edges."""
    adjacency = csr_matrix(
        (
            np.ones(joined_pairs.shape[0], dtype=np.int8),
            (joined_pairs[:, 0], joined_pairs[:, 1]),
        ),
        shape=(point_count, point_count),
    )
    component_count, raw_labels = connected_components(
        adjacency, directed=False, return_labels=True
    )
    first_member = np.full(component_count, point_count, dtype=np.int64)
    np.minimum.at(first_member, raw_labels, np.arange(point_count, dtype=np.int64))
    # Smoothing retains the source label order and orders its fragments by
    # first member. Initial segmentation uses first member alone.
    if source_labels is None:
        ranking = np.argsort(first_member, kind="stable")
    else:
        ranking = np.lexsort((first_member, source_labels[first_member]))
    renumber = np.empty(component_count, dtype=np.int64)
    renumber[ranking] = np.arange(component_count, dtype=np.int64)
    return np.asarray(renumber[raw_labels], dtype=np.int64)
