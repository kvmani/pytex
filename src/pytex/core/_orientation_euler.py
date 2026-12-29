"""Euler-angle conventions and named specimen directions.

Private part of :mod:`pytex.core.orientation`; import from there.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from pytex.core._arrays import (
    as_float_array,
    normalize_vector,
)
from pytex.core.batches import normalize_euler_convention_name
from pytex.core.quaternions import (
    quaternion_from_axis_angle,
)

# Re-exported so that `from pytex.core.orientation import ...` keeps working
# for the quaternion primitives this module does not call itself.
from pytex.core.quaternions import (
    quaternions_from_axes_angles as quaternions_from_axes_angles,
)
from pytex.core.quaternions import (
    quaternions_to_axes_angles as quaternions_to_axes_angles,
)

_EULER_CONVENTION_ALIASES = {
    "bunge": "bunge",
    "bunge_zxz": "bunge",
    "zxz": "bunge",
    "matthies": "matthies",
    "matthies_zyz": "matthies",
    "abg": "abg",
    "abg_zyz": "abg",
    "zyz": "abg",
}


_SPECIMEN_DIRECTION_ALIASES = {
    "rd": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "x": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "td": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "nd": np.array([0.0, 0.0, 1.0], dtype=np.float64),
    "z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
}


def _normalize_euler_convention(convention: str) -> str:
    return normalize_euler_convention_name(convention)


def specimen_direction_vector(direction: str | ArrayLike) -> np.ndarray:
    """Return a normalized specimen direction from a named alias or vector."""

    if isinstance(direction, str):
        normalized = direction.strip().lower()
        if normalized not in _SPECIMEN_DIRECTION_ALIASES:
            raise ValueError("Specimen direction must be one of RD, TD, ND, x, y, z, or a vector.")
        return as_float_array(_SPECIMEN_DIRECTION_ALIASES[normalized], shape=(3,))
    return normalize_vector(direction)


def _axis_angle_quaternion_for_axis(axis_name: str, angle_rad: float) -> np.ndarray:
    axis_map = {
        "x": [1.0, 0.0, 0.0],
        "y": [0.0, 1.0, 0.0],
        "z": [0.0, 0.0, 1.0],
    }
    return quaternion_from_axis_angle(axis_map[axis_name], angle_rad)


def _euler_axes_for_convention(convention: str) -> tuple[str, str, str]:
    normalized = _normalize_euler_convention(convention)
    if normalized == "bunge":
        return ("z", "x", "z")
    return ("z", "y", "z")


_EULER_DEGENERATE_SIN = 1e-8


"""Below this ``|sin Phi|`` the outer Euler angles are taken as one combined angle.

There only ``phi1 + phi2`` (at ``Phi = 0``) or ``phi1 - phi2`` (at ``Phi = pi``)
is determined; splitting it from matrix entries of size ``sin Phi`` would amplify
their rounding error by ``1 / sin Phi``. The threshold is ``sqrt(eps)``-sized, so
either branch is accurate to about 1e-8 rad.
"""


def _matrix_to_repeated_axis_euler(
    matrix: np.ndarray,
    *,
    convention: str,
) -> tuple[float, float, float]:
    angles = _matrices_to_repeated_axis_euler(
        np.asarray(matrix, dtype=np.float64)[None, :, :], convention=convention
    )[0]
    return (float(angles[0]), float(angles[1]), float(angles[2]))


def _safe_arccos(value: ArrayLike) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    return np.arccos(np.clip(array, -1.0, 1.0))


def _matrices_to_repeated_axis_euler(
    matrices: np.ndarray,
    *,
    convention: str,
) -> np.ndarray:
    """Euler angles ``(first, Phi, third)`` of each matrix, shape ``(n, 3)``.

    ``Phi`` comes from ``atan2(sin Phi, cos Phi)`` with ``sin Phi`` the length of
    the third column's in-plane part, which stays accurate near ``0`` and ``pi``
    where ``arccos`` of the ``(3, 3)`` entry loses half the digits. When
    ``sin Phi`` is below :data:`_EULER_DEGENERATE_SIN` the rotation is a single
    turn about ``z`` combined with ``Phi = 0`` or ``pi``; ``Phi`` is then
    reported as exactly ``0`` or ``pi``, the third angle as ``0``, and the
    combined angle as the first, read from the entries that carry it in that
    convention (they differ between ``Phi = 0`` and ``Phi = pi``).
    """

    normalized = _normalize_euler_convention(convention)
    matrices = np.asarray(matrices, dtype=np.float64)
    sin_phi = np.hypot(matrices[:, 0, 2], matrices[:, 1, 2])
    phi = np.arctan2(sin_phi, matrices[:, 2, 2])
    degenerate = sin_phi < _EULER_DEGENERATE_SIN
    near_zero = degenerate & (matrices[:, 2, 2] > 0.0)
    near_pi = degenerate & ~near_zero
    regular = ~degenerate
    phi[near_zero] = 0.0
    phi[near_pi] = np.pi
    first = np.empty(matrices.shape[0], dtype=np.float64)
    third = np.zeros(matrices.shape[0], dtype=np.float64)
    first[near_zero] = np.arctan2(matrices[near_zero, 1, 0], matrices[near_zero, 0, 0])
    if normalized == "bunge":
        # Bunge zxz at Phi = pi: g = [[c, s, 0], [s, -c, 0], [0, 0, -1]] for phi1.
        first[near_pi] = np.arctan2(matrices[near_pi, 0, 1], matrices[near_pi, 0, 0])
        first[regular] = np.arctan2(matrices[regular, 0, 2], -matrices[regular, 1, 2])
        third[regular] = np.arctan2(matrices[regular, 2, 0], matrices[regular, 2, 1])
    else:
        # zyz at Phi = pi: g = [[-c, -s, 0], [-s, c, 0], [0, 0, -1]] for the first angle.
        first[near_pi] = np.arctan2(-matrices[near_pi, 0, 1], -matrices[near_pi, 0, 0])
        first[regular] = np.arctan2(matrices[regular, 1, 2], matrices[regular, 0, 2])
        third[regular] = np.arctan2(matrices[regular, 2, 1], -matrices[regular, 2, 0])
    return np.column_stack([first, phi, third])
