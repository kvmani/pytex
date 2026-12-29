"""Coercion of plane and direction inputs into rotations, with their phase and symmetry.

Private part of :mod:`pytex.core.orientation`; import from there.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from pytex.core._arrays import (
    normalize_vectors,
)
from pytex.core.frames import ReferenceFrame
from pytex.core.lattice import CrystalDirection, CrystalPlane, Phase
from pytex.core.miller import (
    MillerDirection,
    MillerDirectionSet,
    MillerPlane,
    MillerPlaneSet,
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


def _resolve_phase_symmetry(
    *,
    phase: Phase | None,
    symmetry: SymmetrySpec | None,
    crystal_frame: ReferenceFrame,
) -> tuple[Phase | None, SymmetrySpec | None]:
    resolved_symmetry = symmetry
    if phase is not None:
        if phase.crystal_frame != crystal_frame:
            raise ValueError("phase.crystal_frame must match the target crystal_frame.")
        if resolved_symmetry is None:
            resolved_symmetry = phase.symmetry
    return phase, resolved_symmetry


def _coerce_direction_array(
    direction: ArrayLike,
    *,
    size: int,
    name: str,
) -> np.ndarray:
    array = np.asarray(direction, dtype=np.float64)
    if array.shape == (3,):
        array = array[None, :]
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{name} must have shape (3,) or (n, 3).")
    if array.shape[0] == 1 and size > 1:
        array = np.broadcast_to(array, (size, 3))
    elif array.shape[0] != size:
        raise ValueError(f"{name} must broadcast to the number of orientations.")
    return normalize_vectors(array)


def _project_directions_onto_planes(
    directions: np.ndarray,
    normals: np.ndarray,
    *,
    name: str,
) -> np.ndarray:
    projected = directions - np.sum(directions * normals, axis=1, keepdims=True) * normals
    norms = np.linalg.norm(projected, axis=1)
    if np.any(np.isclose(norms, 0.0)):
        raise ValueError(
            f"{name} must not be parallel to the corresponding plane normal after projection."
        )
    projected = projected / norms[:, None]
    projected = np.ascontiguousarray(projected, dtype=np.float64)
    projected.setflags(write=False)
    return projected


def _orthonormal_frames_from_normals_and_directions(
    normals: np.ndarray,
    directions: np.ndarray,
    *,
    name: str,
) -> np.ndarray:
    x_axis = _project_directions_onto_planes(directions, normals, name=name)
    y_axis = np.cross(normals, x_axis)
    y_norm = np.linalg.norm(y_axis, axis=1)
    if np.any(np.isclose(y_norm, 0.0)):
        raise ValueError(f"{name} does not define a non-degenerate right-handed basis.")
    y_axis = y_axis / y_norm[:, None]
    frames = np.stack([x_axis, y_axis, normals], axis=2)
    frames = np.ascontiguousarray(frames, dtype=np.float64)
    frames.setflags(write=False)
    return frames


def _plane_direction_rotation_matrices(
    *,
    crystal_normals: np.ndarray,
    crystal_directions: np.ndarray,
    specimen_normals: np.ndarray,
    specimen_directions: np.ndarray,
) -> np.ndarray:
    crystal_frames = _orthonormal_frames_from_normals_and_directions(
        crystal_normals,
        crystal_directions,
        name="Crystal directions",
    )
    specimen_frames = _orthonormal_frames_from_normals_and_directions(
        specimen_normals,
        specimen_directions,
        name="Specimen directions",
    )
    matrices = np.einsum("nij,nkj->nik", specimen_frames, crystal_frames, optimize=True)
    matrices = np.ascontiguousarray(matrices, dtype=np.float64)
    matrices.setflags(write=False)
    return matrices


def _phase_from_plane_direction_objects(
    planes: tuple[CrystalPlane, ...],
    directions: tuple[CrystalDirection, ...],
    *,
    phase: Phase | None,
) -> Phase:
    if len(planes) != len(directions):
        raise ValueError("Plane and direction sequences must have the same length.")
    if not planes:
        raise ValueError("At least one plane/direction pair is required.")
    resolved_phase = phase or planes[0].phase
    for plane in planes:
        if plane.phase != resolved_phase:
            raise ValueError("All CrystalPlane inputs must share the same phase.")
    for direction in directions:
        if direction.phase != resolved_phase:
            raise ValueError("All CrystalDirection inputs must share the same phase.")
    return resolved_phase


def _phase_from_miller_objects(
    planes: tuple[MillerPlane | MillerPlaneSet, ...],
    directions: tuple[MillerDirection | MillerDirectionSet, ...],
    *,
    phase: Phase | None,
) -> Phase:
    if len(planes) != len(directions):
        raise ValueError("Plane and direction sequences must have the same length.")
    if not planes:
        raise ValueError("At least one plane/direction pair is required.")
    resolved_phase = phase or planes[0].phase
    for plane in planes:
        if plane.phase != resolved_phase:
            raise ValueError("All Miller-plane inputs must share the same phase.")
    for direction in directions:
        if direction.phase != resolved_phase:
            raise ValueError("All Miller-direction inputs must share the same phase.")
    return resolved_phase


def _coerce_plane_direction_vectors(
    plane: CrystalPlane
    | list[CrystalPlane]
    | tuple[CrystalPlane, ...]
    | MillerPlane
    | MillerPlaneSet
    | ArrayLike,
    direction: CrystalDirection
    | list[CrystalDirection]
    | tuple[CrystalDirection, ...]
    | MillerDirection
    | MillerDirectionSet
    | ArrayLike,
    *,
    phase: Phase | None,
) -> tuple[np.ndarray, np.ndarray, Phase]:
    from_objects = _vectors_from_crystal_objects(plane, direction, phase=phase)
    if from_objects is None:
        from_objects = _vectors_from_miller_objects(plane, direction, phase=phase)
    if from_objects is not None:
        return from_objects

    if phase is None:
        raise ValueError(
            "phase is required when constructing orientations from raw plane and "
            "direction index arrays."
        )
    plane_indices, direction_indices = _paired_index_arrays(plane, direction)
    return (
        _normals_from_plane_indices(plane_indices, phase),
        _unit_vectors_from_direction_indices(direction_indices, phase),
        phase,
    )


def _vectors_from_crystal_objects(
    plane: object, direction: object, *, phase: Phase | None
) -> tuple[np.ndarray, np.ndarray, Phase] | None:
    """Normals, directions and phase of CrystalPlane / CrystalDirection inputs; else None.

    Accepts one plane with one direction, or a tuple of planes with a tuple of directions.
    """

    if isinstance(plane, CrystalPlane):
        if not isinstance(direction, CrystalDirection):
            raise ValueError(
                "A scalar CrystalPlane input requires a matching scalar CrystalDirection."
            )
        resolved_phase = _phase_from_plane_direction_objects((plane,), (direction,), phase=phase)
        return plane.normal[None, :], direction.unit_vector[None, :], resolved_phase
    if (
        isinstance(plane, tuple)
        and isinstance(direction, tuple)
        and all(isinstance(item, CrystalPlane) for item in plane)
        and all(isinstance(item, CrystalDirection) for item in direction)
    ):
        planes = plane
        directions = direction
        resolved_phase = _phase_from_plane_direction_objects(planes, directions, phase=phase)
        return (
            normalize_vectors(np.vstack([item.normal for item in planes])),
            normalize_vectors(np.vstack([item.unit_vector for item in directions])),
            resolved_phase,
        )
    return None


def _vectors_from_miller_objects(
    plane: object, direction: object, *, phase: Phase | None
) -> tuple[np.ndarray, np.ndarray, Phase] | None:
    """Normals, directions and phase of MillerPlane(Set) and MillerDirection(Set); else None."""

    if isinstance(plane, MillerPlane):
        if not isinstance(direction, MillerDirection):
            raise ValueError(
                "A scalar MillerPlane input requires a matching scalar MillerDirection."
            )
        resolved_phase = _phase_from_miller_objects((plane,), (direction,), phase=phase)
        return (
            plane.normal_cartesian[None, :],
            direction.unit_vector_cartesian[None, :],
            resolved_phase,
        )
    if isinstance(plane, MillerPlaneSet):
        if not isinstance(direction, MillerDirectionSet):
            raise ValueError("A MillerPlaneSet input requires a matching MillerDirectionSet.")
        if plane.indices.shape[0] != direction.indices.shape[0]:
            raise ValueError("MillerPlaneSet and MillerDirectionSet must have matching lengths.")
        resolved_phase = _phase_from_miller_objects((plane,), (direction,), phase=phase)
        return plane.normals_cartesian(), direction.unit_vectors_cartesian(), resolved_phase
    return None


def _paired_index_arrays(plane: object, direction: object) -> tuple[np.ndarray, np.ndarray]:
    """Raw plane and direction indices as two ``(n, 3)`` or ``(n, 4)`` arrays of one length.

    A single row on either side is broadcast against the other side's rows.
    """

    plane_indices = np.asarray(plane, dtype=np.float64)
    direction_indices = np.asarray(direction, dtype=np.float64)
    if plane_indices.ndim == 1:
        plane_indices = plane_indices[None, :]
    if direction_indices.ndim == 1:
        direction_indices = direction_indices[None, :]
    if plane_indices.ndim != 2 or direction_indices.ndim != 2:
        raise ValueError(
            "Raw plane and direction index arrays must have shape (3,), (4,), (n, 3), or (n, 4)."
        )
    if plane_indices.shape[1] not in {3, 4}:
        raise ValueError("plane index arrays must have 3 or 4 columns.")
    if direction_indices.shape[1] not in {3, 4}:
        raise ValueError("direction index arrays must have 3 or 4 columns.")
    if plane_indices.shape[0] == 1 and direction_indices.shape[0] > 1:
        plane_indices = np.broadcast_to(plane_indices, direction_indices.shape)
    elif direction_indices.shape[0] == 1 and plane_indices.shape[0] > 1:
        direction_indices = np.broadcast_to(direction_indices, plane_indices.shape)
    elif plane_indices.shape[0] != direction_indices.shape[0]:
        raise ValueError("Raw plane and direction index arrays must broadcast to the same length.")
    return plane_indices, direction_indices


def _normals_from_plane_indices(plane_indices: np.ndarray, phase: Phase) -> np.ndarray:
    """Unit plane normals in the crystal frame from (hkl) or (hkil) rows."""

    if plane_indices.shape[1] == 4:
        plane_rows = MillerPlaneSet.from_hkil(plane_indices.astype(np.int64), phase=phase)
        return plane_rows.normals_cartesian()
    reciprocal_basis = phase.lattice.reciprocal_basis().matrix
    return normalize_vectors(plane_indices @ reciprocal_basis.T)


def _unit_vectors_from_direction_indices(direction_indices: np.ndarray, phase: Phase) -> np.ndarray:
    """Unit directions in the crystal frame from [uvw] or [UVTW] rows."""

    if direction_indices.shape[1] == 4:
        direction_rows = MillerDirectionSet.from_UVTW(
            direction_indices.astype(np.int64),
            phase=phase,
        )
        return direction_rows.unit_vectors_cartesian()
    direct_basis = phase.lattice.direct_basis().matrix
    return normalize_vectors(direction_indices @ direct_basis.T)
