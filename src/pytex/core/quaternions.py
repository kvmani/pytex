"""Quaternion algebra: products, conversions to and from matrices, axis-angle and Rodrigues.

Unit quaternions are scalar-first ``(w, x, y, z)`` and multiply by the Hamilton
product, so ``quaternion_to_matrix(p * q)`` equals
``quaternion_to_matrix(p) @ quaternion_to_matrix(q)``; the matrices act
actively, ``v' = R v``. ``q`` and ``-q`` are the same rotation. These are the
array-level primitives behind :class:`pytex.core.orientation.Rotation` and the
orientation sets, which re-export them from :mod:`pytex.core.orientation` as
well. Moved out of ``orientation.py`` by the quality program (Q4.2).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from pytex.core._arrays import (
    as_float_array,
    is_rotation_matrix,
    normalize_quaternion,
    normalize_quaternions,
    normalize_vector,
    normalize_vectors,
)

__all__ = [
    "CANONICAL_HEMISPHERE_DECIMALS",
    "canonical_quaternions",
    "matrices_to_quaternions",
    "matrix_to_quaternion",
    "quaternion_conjugate",
    "quaternion_from_axis_angle",
    "quaternion_multiply",
    "quaternion_to_matrix",
    "quaternions_from_axes_angles",
    "quaternions_from_rodrigues",
    "quaternions_multiply",
    "quaternions_to_axes_angles",
    "quaternions_to_matrices",
    "quaternions_to_rodrigues",
]


def quaternion_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """The Hamilton product ``left * right`` of two ``(w, x, y, z)`` quaternions.

    The rotation of the product applies ``right`` first and then ``left``,
    matching the matrix product ``R_left @ R_right``. No normalization is done.
    """

    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return np.array(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ],
        dtype=np.float64,
    )


def quaternions_multiply(left: ArrayLike, right: ArrayLike) -> np.ndarray:
    """Row-wise Hamilton products of two broadcastable quaternion arrays.

    The batch form of :func:`quaternion_multiply`; the last axis holds
    ``(w, x, y, z)`` and the other axes broadcast by numpy rules.
    """

    left_array = np.asarray(left, dtype=np.float64)
    right_array = np.asarray(right, dtype=np.float64)
    lw, lx, ly, lz = np.moveaxis(left_array, -1, 0)
    rw, rx, ry, rz = np.moveaxis(right_array, -1, 0)
    return np.stack(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ],
        axis=-1,
    )


def quaternion_conjugate(quaternion: np.ndarray) -> np.ndarray:
    """The conjugate ``(w, -x, -y, -z)``: the inverse rotation of a unit quaternion."""
    w, x, y, z = quaternion
    return np.array([w, -x, -y, -z], dtype=np.float64)


def quaternion_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    """The active rotation matrix of a quaternion, normalized first.

    ``v' = R v`` rotates a vector within one fixed frame; the entries are the
    standard quadratic forms of a scalar-first unit quaternion with the
    Hamilton product (so ``quaternion_to_matrix(p * q)`` equals
    ``quaternion_to_matrix(p) @ quaternion_to_matrix(q)``).
    """

    w, x, y, z = normalize_quaternion(quaternion)
    return as_float_array(
        [
            [1 - 2 * (y**2 + z**2), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x**2 + z**2), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x**2 + y**2)],
        ],
        shape=(3, 3),
    )


def quaternions_to_matrices(quaternions: ArrayLike) -> np.ndarray:
    """Active rotation matrices ``(n, 3, 3)`` for ``(n, 4)`` quaternions.

    The batch form of :func:`quaternion_to_matrix`; each row is normalized
    first.
    """

    quaternion_array = normalize_quaternions(quaternions)
    w = quaternion_array[:, 0]
    x = quaternion_array[:, 1]
    y = quaternion_array[:, 2]
    z = quaternion_array[:, 3]
    matrices = np.stack(
        [
            np.stack(
                [
                    1.0 - 2.0 * (y * y + z * z),
                    2.0 * (x * y - z * w),
                    2.0 * (x * z + y * w),
                ],
                axis=1,
            ),
            np.stack(
                [
                    2.0 * (x * y + z * w),
                    1.0 - 2.0 * (x * x + z * z),
                    2.0 * (y * z - x * w),
                ],
                axis=1,
            ),
            np.stack(
                [
                    2.0 * (x * z - y * w),
                    2.0 * (y * z + x * w),
                    1.0 - 2.0 * (x * x + y * y),
                ],
                axis=1,
            ),
        ],
        axis=1,
    )
    matrices = np.ascontiguousarray(matrices, dtype=np.float64)
    matrices.setflags(write=False)
    return matrices


def matrix_to_quaternion(matrix: ArrayLike) -> np.ndarray:
    """The unit quaternion of a proper rotation matrix.

    Uses the numerically stable branch on the largest of the trace and the
    diagonal entries, so half-turns (trace ``-1``) convert as accurately as small
    rotations. The sign of the result is whatever the branch gives; canonicalize
    it when the representative matters.

    Raises
    ------
    ValueError
        When ``matrix`` is not a proper rotation (see :func:`is_rotation_matrix`).
    """

    array = np.asarray(matrix, dtype=np.float64)
    if not is_rotation_matrix(array):
        raise ValueError("Matrix must be a proper rotation matrix.")
    trace = float(np.trace(array))
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (array[2, 1] - array[1, 2]) * s
        y = (array[0, 2] - array[2, 0]) * s
        z = (array[1, 0] - array[0, 1]) * s
    else:
        diagonal = np.diag(array)
        index = int(np.argmax(diagonal))
        if index == 0:
            s = 2.0 * np.sqrt(1.0 + array[0, 0] - array[1, 1] - array[2, 2])
            w = (array[2, 1] - array[1, 2]) / s
            x = 0.25 * s
            y = (array[0, 1] + array[1, 0]) / s
            z = (array[0, 2] + array[2, 0]) / s
        elif index == 1:
            s = 2.0 * np.sqrt(1.0 + array[1, 1] - array[0, 0] - array[2, 2])
            w = (array[0, 2] - array[2, 0]) / s
            x = (array[0, 1] + array[1, 0]) / s
            y = 0.25 * s
            z = (array[1, 2] + array[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + array[2, 2] - array[0, 0] - array[1, 1])
            w = (array[1, 0] - array[0, 1]) / s
            x = (array[0, 2] + array[2, 0]) / s
            y = (array[1, 2] + array[2, 1]) / s
            z = 0.25 * s
    return normalize_quaternion([w, x, y, z])


def matrices_to_quaternions(matrices: ArrayLike) -> np.ndarray:
    """Unit quaternions ``(n, 4)`` for ``(3, 3)`` or ``(n, 3, 3)`` rotation matrices.

    The batch form of :func:`matrix_to_quaternion`. Every matrix is checked to
    be a finite proper rotation before any is converted, and the whole batch is
    refused with ``ValueError`` if one fails.
    """

    matrix_array = np.asarray(matrices, dtype=np.float64)
    if matrix_array.shape == (3, 3):
        matrix_array = matrix_array[None, :, :]
    if matrix_array.ndim != 3 or matrix_array.shape[1:] != (3, 3):
        raise ValueError("Rotation matrices must have shape (3, 3) or (n, 3, 3).")
    if not np.all(np.isfinite(matrix_array)):
        raise ValueError("All matrices must be finite proper rotation matrices.")
    # Vectorised proper-rotation validation: orthonormal (M^T M = I) and det = 1.
    gram = np.einsum("nji,njk->nik", matrix_array, matrix_array, optimize=True)
    determinants = np.linalg.det(matrix_array)
    if not (
        np.allclose(gram, np.eye(3, dtype=np.float64)[None, :, :], atol=1e-8, rtol=0.0)
        and np.allclose(determinants, 1.0, atol=1e-8, rtol=0.0)
    ):
        raise ValueError("All matrices must be proper rotation matrices.")
    quaternions = np.empty((matrix_array.shape[0], 4), dtype=np.float64)
    trace = np.trace(matrix_array, axis1=1, axis2=2)
    positive_trace = trace > 0.0
    if np.any(positive_trace):
        s = np.sqrt(trace[positive_trace] + 1.0) * 2.0
        quaternions[positive_trace, 0] = 0.25 * s
        quaternions[positive_trace, 1] = (
            matrix_array[positive_trace, 2, 1] - matrix_array[positive_trace, 1, 2]
        ) / s
        quaternions[positive_trace, 2] = (
            matrix_array[positive_trace, 0, 2] - matrix_array[positive_trace, 2, 0]
        ) / s
        quaternions[positive_trace, 3] = (
            matrix_array[positive_trace, 1, 0] - matrix_array[positive_trace, 0, 1]
        ) / s
    non_positive = ~positive_trace
    if np.any(non_positive):
        diagonal = np.stack(
            [
                matrix_array[non_positive, 0, 0],
                matrix_array[non_positive, 1, 1],
                matrix_array[non_positive, 2, 2],
            ],
            axis=1,
        )
        dominant = np.argmax(diagonal, axis=1)
        dominant_x = non_positive.copy()
        dominant_x[non_positive] = dominant == 0
        dominant_y = non_positive.copy()
        dominant_y[non_positive] = dominant == 1
        dominant_z = non_positive.copy()
        dominant_z[non_positive] = dominant == 2
        if np.any(dominant_x):
            s = (
                np.sqrt(
                    1.0
                    + matrix_array[dominant_x, 0, 0]
                    - matrix_array[dominant_x, 1, 1]
                    - matrix_array[dominant_x, 2, 2]
                )
                * 2.0
            )
            quaternions[dominant_x, 0] = (
                matrix_array[dominant_x, 2, 1] - matrix_array[dominant_x, 1, 2]
            ) / s
            quaternions[dominant_x, 1] = 0.25 * s
            quaternions[dominant_x, 2] = (
                matrix_array[dominant_x, 0, 1] + matrix_array[dominant_x, 1, 0]
            ) / s
            quaternions[dominant_x, 3] = (
                matrix_array[dominant_x, 0, 2] + matrix_array[dominant_x, 2, 0]
            ) / s
        if np.any(dominant_y):
            s = (
                np.sqrt(
                    1.0
                    + matrix_array[dominant_y, 1, 1]
                    - matrix_array[dominant_y, 0, 0]
                    - matrix_array[dominant_y, 2, 2]
                )
                * 2.0
            )
            quaternions[dominant_y, 0] = (
                matrix_array[dominant_y, 0, 2] - matrix_array[dominant_y, 2, 0]
            ) / s
            quaternions[dominant_y, 1] = (
                matrix_array[dominant_y, 0, 1] + matrix_array[dominant_y, 1, 0]
            ) / s
            quaternions[dominant_y, 2] = 0.25 * s
            quaternions[dominant_y, 3] = (
                matrix_array[dominant_y, 1, 2] + matrix_array[dominant_y, 2, 1]
            ) / s
        if np.any(dominant_z):
            s = (
                np.sqrt(
                    1.0
                    + matrix_array[dominant_z, 2, 2]
                    - matrix_array[dominant_z, 0, 0]
                    - matrix_array[dominant_z, 1, 1]
                )
                * 2.0
            )
            quaternions[dominant_z, 0] = (
                matrix_array[dominant_z, 1, 0] - matrix_array[dominant_z, 0, 1]
            ) / s
            quaternions[dominant_z, 1] = (
                matrix_array[dominant_z, 0, 2] + matrix_array[dominant_z, 2, 0]
            ) / s
            quaternions[dominant_z, 2] = (
                matrix_array[dominant_z, 1, 2] + matrix_array[dominant_z, 2, 1]
            ) / s
            quaternions[dominant_z, 3] = 0.25 * s
    quaternions = normalize_quaternions(quaternions)
    quaternions.setflags(write=False)
    return quaternions


def quaternion_from_axis_angle(axis: ArrayLike, angle_rad: float) -> np.ndarray:
    """The unit quaternion for a right-handed turn of ``angle_rad`` about ``axis``.

    ``q = (cos(w/2), sin(w/2) n)`` with ``n`` the normalized axis. A zero axis
    raises ``ValueError``.
    """

    unit_axis = normalize_vector(axis)
    half = angle_rad / 2.0
    sin_half = np.sin(half)
    return normalize_quaternion([np.cos(half), *(unit_axis * sin_half)])


def _broadcast_rotation_inputs(
    vectors: ArrayLike,
    scalars: ArrayLike,
    *,
    vector_name: str,
    scalar_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    vector_array = np.asarray(vectors, dtype=np.float64)
    if vector_array.shape == (3,):
        vector_array = vector_array[None, :]
    if vector_array.ndim != 2 or vector_array.shape[1] != 3:
        raise ValueError(f"{vector_name} must have shape (3,) or (n, 3).")
    scalar_array = np.asarray(scalars, dtype=np.float64)
    if scalar_array.ndim == 0:
        scalar_array = scalar_array.reshape(1)
    if scalar_array.ndim != 1:
        raise ValueError(f"{scalar_name} must be a scalar or a 1D array.")
    vector_count = int(vector_array.shape[0])
    scalar_count = int(scalar_array.shape[0])
    if vector_count == 1 and scalar_count > 1:
        vector_array = np.broadcast_to(vector_array, (scalar_count, 3))
    elif scalar_count == 1 and vector_count > 1:
        scalar_array = np.broadcast_to(scalar_array, (vector_count,))
    elif vector_count != scalar_count:
        raise ValueError(
            f"{vector_name} and {scalar_name} must broadcast to the same leading length."
        )
    return np.ascontiguousarray(vector_array), np.ascontiguousarray(scalar_array)


CANONICAL_HEMISPHERE_DECIMALS = 12
"""Decimals at which :func:`canonical_quaternions` decides a component is zero.

The same resolution as the fundamental-region keys, which round the canonical
quaternion to 12 decimals: a sign is never decided by a difference the keys
cannot see.
"""


def canonical_quaternions(quaternions: ArrayLike) -> np.ndarray:
    """The canonical-hemisphere representative of each unit quaternion.

    What it does
        ``q`` and ``-q`` are the same rotation. Row by row, this returns the one
        whose first component that is not zero to
        :data:`~pytex.core.quaternions.CANONICAL_HEMISPHERE_DECIMALS` decimals
        is positive. For every rotation but a half turn that is the ``w > 0``
        member. A half turn has
        ``w = 0``, so the sign of its computed ``w`` is rounding noise
        (``+1e-17`` in one description, ``-1e-16`` in another). The tie is
        resolved on ``x``, then ``y``, then ``z``, judged at the same resolution,
        so two descriptions of one half turn get one sign. Judged exactly, they
        could get opposite signs and be reduced to different representatives.

    When to use it
        Before *reporting*, *comparing* or *keying* quaternions componentwise,
        and before choosing a fundamental-region representative. Composition and
        rotation algebra do not need it and are unaffected by it.

    Parameters
    ----------
    quaternions : ArrayLike
        ``(n, 4)`` quaternions in ``(w, x, y, z)`` order; they are normalised.

    Returns
    -------
    np.ndarray
        ``(n, 4)`` unit quaternions with the canonical sign chosen row by row.
        ``w >= 0`` holds except within ``5e-13`` of zero, where the tie rule
        decides.
    """

    values = normalize_quaternions(quaternions)
    if values.size == 0:
        return np.ascontiguousarray(values)
    significant = np.round(values, CANONICAL_HEMISPHERE_DECIMALS) != 0.0
    # A unit quaternion has a component of magnitude at least 1/2, so every row
    # has a significant component and its sign is +1 or -1.
    leading = values[np.arange(values.shape[0]), np.argmax(significant, axis=1)]
    return np.ascontiguousarray(np.where(leading[:, None] < 0.0, -values, values))


def quaternions_to_axes_angles(quaternions: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Rotation axes ``(n, 3)`` and angles ``(n,)`` in radians, ``0 <= w <= pi``.

    Each quaternion is first put in the canonical hemisphere
    (:func:`~pytex.core.quaternions.canonical_quaternions`), so the angle lies
    in ``[0, pi]`` and a half turn has one axis whatever the sign of its
    rounding noise. The angle comes
    from ``atan2(|v|, |w|)``, which is exact at the identity (where
    ``2 arccos(w)`` is not). An identity rotation has no axis; ``[0, 0, 1]`` is
    returned for it. Both arrays are read-only.
    """

    canonical = canonical_quaternions(quaternions)
    # The angle comes from the vector part against the scalar, not from the
    # scalar alone: an identity quaternion must give exactly zero rather than
    # the 3e-08 rad that `2 arccos(w)` floors out at. See pytex.core._angles.
    # |w| because a half turn may keep a scalar part of -5e-13 or less.
    sin_half = np.linalg.norm(canonical[:, 1:], axis=1)
    angles = 2.0 * np.arctan2(sin_half, np.abs(canonical[:, 0]))
    axes = np.zeros((canonical.shape[0], 3), dtype=np.float64)
    axes[:, 2] = 1.0
    non_identity = sin_half > 1e-12
    if np.any(non_identity):
        axes[non_identity] = canonical[non_identity, 1:] / sin_half[non_identity, None]
        axes[non_identity] = normalize_vectors(axes[non_identity])
    axes = np.ascontiguousarray(axes)
    angles = np.ascontiguousarray(angles)
    axes.setflags(write=False)
    angles.setflags(write=False)
    return axes, angles


def quaternions_from_axes_angles(axes: ArrayLike, angles_rad: ArrayLike) -> np.ndarray:
    """Unit quaternions for axes and angles in radians, broadcast together.

    The batch inverse of :func:`quaternions_to_axes_angles`. A single axis with
    many angles, many axes with one angle, or one of each pair are all accepted.

    Raises
    ------
    ValueError
        For a zero axis, a non-finite angle, or shapes that do not broadcast.
    """

    axis_array, angle_array = _broadcast_rotation_inputs(
        axes,
        angles_rad,
        vector_name="axes",
        scalar_name="angles_rad",
    )
    if np.any(~np.isfinite(angle_array)):
        raise ValueError("angles_rad must contain only finite values.")
    unit_axes = normalize_vectors(axis_array)
    half_angles = angle_array / 2.0
    sin_half = np.sin(half_angles)
    quaternions = np.column_stack(
        [
            np.cos(half_angles),
            unit_axes[:, 0] * sin_half,
            unit_axes[:, 1] * sin_half,
            unit_axes[:, 2] * sin_half,
        ]
    )
    quaternions = normalize_quaternions(quaternions)
    quaternions.setflags(write=False)
    return quaternions


def quaternions_to_rodrigues(quaternions: ArrayLike, *, frank: bool = False) -> np.ndarray:
    """Rodrigues vectors for unit quaternions.

    With ``frank=False`` the Rodrigues vector ``r = tan(w/2) n``, shape
    ``(n, 3)``. With ``frank=True`` the Rodrigues-Frank 4-vector
    ``(n_x, n_y, n_z, tan(w/2))``, shape ``(n, 4)``, whose last entry is
    ``inf`` for a half-turn, the point at infinity of Rodrigues space. Frank
    (1988), Metall. Trans. A 19, 403.
    """

    axes, angles = quaternions_to_axes_angles(quaternions)
    tan_half = np.tan(angles / 2.0)
    if not frank:
        rodrigues = axes * tan_half[:, None]
    else:
        # tan(omega / 2) = |v| / w for the canonical (w >= 0) quaternion. Only a
        # half-turn, to within 1e-12 rad of omega (w <= 5e-13, which also
        # catches one built from floating-point pi), is the projective point at
        # infinity. The test is absolute: np.isclose's default relative
        # tolerance had collapsed everything within 0.0018 degrees of 180.
        canonical = canonical_quaternions(quaternions)
        sin_half = np.linalg.norm(canonical[:, 1:], axis=1)
        frank_scale = np.full(canonical.shape[0], np.inf, dtype=np.float64)
        np.divide(sin_half, canonical[:, 0], out=frank_scale, where=canonical[:, 0] > 5e-13)
        rodrigues = np.column_stack([axes, frank_scale])
    rodrigues = np.ascontiguousarray(rodrigues, dtype=np.float64)
    rodrigues.setflags(write=False)
    return rodrigues


def quaternions_from_rodrigues(rodrigues: ArrayLike, *, frank: bool = False) -> np.ndarray:
    """Unit quaternions from Rodrigues or Rodrigues-Frank vectors.

    The inverse of :func:`quaternions_to_rodrigues` with the same ``frank``
    flag. A single vector or an ``(n, 3)`` (``(n, 4)`` with ``frank``) array is
    accepted; an infinite Frank scale gives a half-turn.

    Raises
    ------
    ValueError
        When the shape does not match the chosen convention.
    """

    rodrigues_array = np.asarray(rodrigues, dtype=np.float64)
    if rodrigues_array.shape == (4 if frank else 3,):
        rodrigues_array = rodrigues_array[None, :]
    expected_dim = 4 if frank else 3
    if rodrigues_array.ndim != 2 or rodrigues_array.shape[1] != expected_dim:
        raise ValueError(
            "Rodrigues input must have shape "
            + f"({expected_dim},) or (n, {expected_dim}) for the selected convention."
        )
    if frank:
        axes = normalize_vectors(rodrigues_array[:, :3])
        scale = rodrigues_array[:, 3]
        angles = 2.0 * np.arctan(scale)
        infinite = np.isinf(scale)
        if np.any(infinite):
            angles = np.array(angles, copy=True)
            angles[infinite] = np.sign(scale[infinite]) * np.pi
        return quaternions_from_axes_angles(axes, angles)
    scale = np.linalg.norm(rodrigues_array, axis=1)
    axes = np.zeros_like(rodrigues_array)
    axes[:, 2] = 1.0
    non_identity = scale > 1e-12
    if np.any(non_identity):
        axes[non_identity] = rodrigues_array[non_identity] / scale[non_identity, None]
        axes[non_identity] = normalize_vectors(axes[non_identity])
    angles = 2.0 * np.arctan(scale)
    return quaternions_from_axes_angles(axes, angles)
