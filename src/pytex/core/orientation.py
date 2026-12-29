"""Rotations, orientations, misorientations and orientation sets.

Quaternions are scalar-first ``(w, x, y, z)`` with the Hamilton product, and
rotations act actively. An :class:`Orientation` maps crystal coordinates to
specimen coordinates and carries the frames, symmetry and phase that make it
interpretable; a :class:`Misorientation` is reduced to the disorientation on
request.

The implementation lives in private part modules (``_orientation_euler``,
``_orientation_kernels``, ``_orientation_inputs``, ``_orientation_model``,
``_orientation_set``); this module is the stable import path and declares the
public surface in ``__all__``.
"""

from __future__ import annotations

from pytex.core._orientation_euler import specimen_direction_vector
from pytex.core._orientation_model import Misorientation, Orientation, Rotation
from pytex.core._orientation_set import OrientationSet

# The quaternion primitives moved to `pytex.core.quaternions`; they stay importable
# from here, as they were before, without joining this module's `__all__`.
from pytex.core.quaternions import (
    CANONICAL_HEMISPHERE_DECIMALS as CANONICAL_HEMISPHERE_DECIMALS,
)
from pytex.core.quaternions import (
    canonical_quaternions as canonical_quaternions,
)
from pytex.core.quaternions import (
    matrices_to_quaternions as matrices_to_quaternions,
)
from pytex.core.quaternions import (
    matrix_to_quaternion as matrix_to_quaternion,
)
from pytex.core.quaternions import (
    quaternion_conjugate as quaternion_conjugate,
)
from pytex.core.quaternions import (
    quaternion_from_axis_angle as quaternion_from_axis_angle,
)
from pytex.core.quaternions import (
    quaternion_multiply as quaternion_multiply,
)
from pytex.core.quaternions import (
    quaternion_to_matrix as quaternion_to_matrix,
)
from pytex.core.quaternions import (
    quaternions_from_axes_angles as quaternions_from_axes_angles,
)
from pytex.core.quaternions import (
    quaternions_from_rodrigues as quaternions_from_rodrigues,
)
from pytex.core.quaternions import (
    quaternions_multiply as quaternions_multiply,
)
from pytex.core.quaternions import (
    quaternions_to_axes_angles as quaternions_to_axes_angles,
)
from pytex.core.quaternions import (
    quaternions_to_matrices as quaternions_to_matrices,
)
from pytex.core.quaternions import (
    quaternions_to_rodrigues as quaternions_to_rodrigues,
)

__all__ = [
    "Misorientation",
    "Orientation",
    "OrientationSet",
    "Rotation",
    "specimen_direction_vector",
]
