from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def _validate_shape(array: np.ndarray, shape: tuple[int | None, ...]) -> None:
    if array.ndim != len(shape):
        raise ValueError(f"Expected {len(shape)} dimensions, received {array.ndim}.")
    for actual, expected in zip(array.shape, shape, strict=True):
        if expected is not None and actual != expected:
            raise ValueError(f"Expected shape {shape}, received {array.shape}.")


def freeze_array(array: np.ndarray) -> np.ndarray:
    """Mark ``array`` read-only in place and return it.

    Stored arrays of the canonical data model are immutable, so a value object
    cannot be changed behind the back of something that validated it.
    """

    array.setflags(write=False)
    return array


def as_float_array(
    values: ArrayLike,
    *,
    shape: tuple[int | None, ...] | None = None,
) -> FloatArray:
    """A contiguous, read-only ``float64`` copy of ``values``.

    Parameters
    ----------
    values : ArrayLike
        Anything numpy can convert.
    shape : tuple of int or None, optional
        Required shape; ``None`` in a position accepts any length there.

    Returns
    -------
    numpy.ndarray
        The converted array, frozen with :func:`freeze_array`.

    Raises
    ------
    ValueError
        When the number of dimensions or a fixed length differs from ``shape``.
    """

    array = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    if shape is not None:
        _validate_shape(array, shape)
    return freeze_array(array)


def as_int_array(
    values: ArrayLike,
    *,
    shape: tuple[int | None, ...] | None = None,
) -> IntArray:
    """A contiguous, read-only ``int64`` copy of ``values``.

    The integer counterpart of :func:`as_float_array`, with the same ``shape``
    check; used for phase IDs, indices and Miller indices.
    """

    array = np.ascontiguousarray(np.asarray(values, dtype=np.int64))
    if shape is not None:
        _validate_shape(array, shape)
    return freeze_array(array)


def grain_adjacency(values: ArrayLike, grain_count: int) -> IntArray:
    """Validate child-grain index pairs before converting them to integer indices."""
    pairs = np.asarray(values)
    if pairs.ndim == 1 and pairs.size % 2 == 0:
        pairs = pairs.reshape(-1, 2)
    _validate_shape(pairs, (None, 2))
    if pairs.size:
        if pairs.dtype.kind not in "iuf" or (
            pairs.dtype.kind == "f"
            and (not np.all(np.isfinite(pairs)) or np.any(pairs != np.floor(pairs)))
        ):
            raise ValueError("adjacency indices must be integers.")
        if pairs.min() < 0 or pairs.max() >= grain_count:
            raise ValueError("adjacency indices must reference child_orientations entries.")
        if np.any(pairs[:, 0] == pairs[:, 1]):
            raise ValueError("adjacency must not contain self-edges.")
    return as_int_array(pairs.copy())


def as_str_tuple(values: Iterable[str]) -> tuple[str, ...]:
    """``values`` as a tuple of strings, so a stored sequence is immutable."""
    return tuple(str(value) for value in values)


def normalize_vector(vector: ArrayLike) -> FloatArray:
    """The unit vector along a nonzero 3-vector.

    Raises
    ------
    ValueError
        When ``vector`` is not of shape ``(3,)`` or its norm is zero to numpy's
        default tolerance.
    """

    array = as_float_array(vector, shape=(3,))
    norm = float(np.linalg.norm(array))
    if np.isclose(norm, 0.0):
        raise ValueError("Cannot normalize a zero vector.")
    return as_float_array(array / norm, shape=(3,))


def normalize_vectors(vectors: ArrayLike) -> FloatArray:
    """Every row of an ``(n, 3)`` array scaled to unit length.

    The batch form of :func:`normalize_vector`; raises ``ValueError`` when any
    row is a zero vector. Use :func:`unit_vectors` instead where a value that is
    already unit must come back bit-for-bit unchanged.
    """

    array = as_float_array(vectors, shape=(None, 3))
    norms = np.linalg.norm(array, axis=1)
    if np.any(np.isclose(norms, 0.0)):
        raise ValueError("Cannot normalize a vector set containing a zero vector.")
    return as_float_array(array / norms[:, None], shape=(None, 3))


def unit_vectors(vectors: ArrayLike) -> FloatArray:
    """Directions as unit vectors, unchanged when they are unit already.

    :func:`normalize_vectors` is not idempotent in the last bit: dividing a
    vector whose computed norm is ``1 - 2**-53`` by that norm moves it. Where a
    stored direction must survive being rebuilt from its own serialized values
    (a contract round trip), rows that are unit to within a few ulps are kept
    as given and only the others are divided by their norm.
    """

    array = as_float_array(vectors, shape=(None, 3))
    norms = np.linalg.norm(array, axis=1)
    if np.all(np.abs(norms - 1.0) <= 8.0 * np.finfo(np.float64).eps):
        return array
    return normalize_vectors(array)


def normalize_quaternion(quaternion: ArrayLike) -> FloatArray:
    """The unit quaternion along a nonzero ``(w, x, y, z)`` 4-vector.

    The sign is kept: ``q`` and ``-q`` are the same rotation, and choosing one is
    the caller's decision. Raises ``ValueError`` for a zero quaternion.
    """

    array = as_float_array(quaternion, shape=(4,))
    norm = float(np.linalg.norm(array))
    if np.isclose(norm, 0.0):
        raise ValueError("Cannot normalize a zero quaternion.")
    return as_float_array(array / norm, shape=(4,))


def normalize_quaternions(quaternions: ArrayLike) -> FloatArray:
    """Every row of an ``(n, 4)`` quaternion array scaled to unit norm.

    The batch form of :func:`normalize_quaternion`; raises ``ValueError`` when any
    row is zero.
    """

    array = as_float_array(quaternions, shape=(None, 4))
    norms = np.linalg.norm(array, axis=1)
    if np.any(np.isclose(norms, 0.0)):
        raise ValueError("Cannot normalize a quaternion set containing a zero quaternion.")
    return as_float_array(array / norms[:, None], shape=(None, 4))


def is_rotation_matrix(matrix: ArrayLike, *, atol: float = 1e-8) -> bool:
    """Whether ``matrix`` is a finite proper rotation: ``R^T R = I`` and ``det R = +1``.

    Both conditions are tested to the absolute tolerance ``atol``. A reflection
    or rotoinversion (``det R = -1``) is not a rotation here; improper symmetry
    operations are kept separately as point-group operators.
    """

    array = np.asarray(matrix, dtype=np.float64)
    if array.shape != (3, 3) or not np.all(np.isfinite(array)):
        return False
    identity = np.eye(3)
    return np.allclose(array.T @ array, identity, atol=atol, rtol=0.0) and np.isclose(
        np.linalg.det(array), 1.0, atol=atol, rtol=0.0
    )


def normalized_orientation_weights(count: int, weights: ArrayLike | None) -> np.ndarray:
    """Scale nonnegative orientation weights to unit total without overflow."""
    if count == 0:
        raise ValueError("At least one orientation is required.")
    if weights is None:
        return np.full(count, 1.0 / count, dtype=np.float64)
    values = np.asarray(weights, dtype=np.float64)
    if values.shape != (count,):
        raise ValueError("weights must provide one value per orientation.")
    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("weights must be finite and non-negative.")
    maximum = float(values.max())
    if maximum == 0.0:
        raise ValueError("weights must not sum to zero.")
    scaled = values / maximum
    return scaled / float(scaled.sum())
