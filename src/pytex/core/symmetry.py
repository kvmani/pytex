"""Crystal and specimen symmetry: :class:`SymmetrySpec` and its fundamental sector.

A symmetry stores its proper rotations, the full point group and an
explicit setting, so groups such as ``-4m2`` and ``-42m`` keep their
orientation; the fundamental sector turns with the setting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache

import numpy as np
from numpy.typing import ArrayLike

from pytex.core._arrays import (
    as_float_array,
    is_rotation_matrix,
    normalize_vector,
    normalize_vectors,
)
from pytex.core.batches import VectorSet
from pytex.core.conventions import FrameDomain
from pytex.core.frames import ReferenceFrame
from pytex.core.point_groups import (
    PointGroup,
    base_point_group_operators,
    laue_class_symbol_for,
    normalize_point_group_symbol,
    point_group_setting,
    point_group_setting_symbols,
    proper_subgroup_symbol_for,
)
from pytex.core.provenance import ProvenanceRecord

_SPECIMEN_SYMMETRY_POINT_GROUPS = {
    "triclinic": "1",
    "monoclinic": "2",
    "orthorhombic": "222",
    "orthotropic": "222",
}

#: Names accepted for the axial (fibre, cylindrical) specimen symmetry.
_AXIAL_SPECIMEN_SYMMETRY_NAMES = frozenset({"axial", "fibre", "fiber", "cylindrical"})

#: The Curie group of an axially symmetric specimen: every rotation about the
#: fibre axis plus the two-fold axes perpendicular to it, with mirrors.
_AXIAL_POINT_GROUP = "∞/mm"

#: Angular step of the finite operator list that stands in for the continuous
#: axial group where an operator array is unavoidable. Pole-figure averaging
#: does not use it: :func:`pytex.texture.impose_sample_symmetry` integrates the
#: continuous group exactly.
_AXIAL_OPERATOR_STEP_DEG = 5.0


def _axial_specimen_operators(step_deg: float = _AXIAL_OPERATOR_STEP_DEG) -> np.ndarray:
    """Proper operators of the dihedral group D_n that samples the axial group.

    ``n = 360 / step_deg`` rotations about the specimen third axis, and ``n``
    two-fold axes in the specimen plane spaced ``step_deg / 2`` apart. Together
    they are a closed group, so every orbit computed from them is consistent.
    """

    count = round(360.0 / step_deg)
    angles = np.deg2rad(np.arange(count) * step_deg)
    cosine = np.cos(angles)
    sine = np.sin(angles)
    rotations = np.zeros((count, 3, 3), dtype=np.float64)
    rotations[:, 0, 0] = cosine
    rotations[:, 0, 1] = -sine
    rotations[:, 1, 0] = sine
    rotations[:, 1, 1] = cosine
    rotations[:, 2, 2] = 1.0
    axes = np.column_stack([np.cos(angles / 2.0), np.sin(angles / 2.0), np.zeros(count)])
    two_folds = 2.0 * np.einsum("ni,nj->nij", axes, axes) - np.eye(3)[None, :, :]
    operators = np.ascontiguousarray(np.concatenate([rotations, two_folds], axis=0))
    operators.setflags(write=False)
    return operators


def _rotation_matrix_from_axis_angle(axis: ArrayLike, angle_deg: float) -> np.ndarray:
    unit_axis = normalize_vector(axis)
    angle_rad = np.deg2rad(angle_deg)
    x, y, z = unit_axis
    c = float(np.cos(angle_rad))
    s = float(np.sin(angle_rad))
    one_minus_c = 1.0 - c
    matrix = np.array(
        [
            [c + x * x * one_minus_c, x * y * one_minus_c - z * s, x * z * one_minus_c + y * s],
            [y * x * one_minus_c + z * s, c + y * y * one_minus_c, y * z * one_minus_c - x * s],
            [z * x * one_minus_c - y * s, z * y * one_minus_c + x * s, c + z * z * one_minus_c],
        ],
        dtype=np.float64,
    )
    return as_float_array(matrix, shape=(3, 3))


def _matrix_key(matrix: np.ndarray) -> tuple[float, ...]:
    rounded = np.round(matrix, decimals=8)
    return tuple(float(value) for value in rounded.ravel())


def _unique_rotation_matrices(matrices: list[np.ndarray]) -> np.ndarray:
    unique: dict[tuple[float, ...], np.ndarray] = {}
    for matrix in matrices:
        if not is_rotation_matrix(matrix):
            raise ValueError("Generated symmetry operator is not a proper rotation matrix.")
        unique[_matrix_key(matrix)] = as_float_array(matrix, shape=(3, 3))
    operators = np.stack(list(unique.values()), axis=0)
    operators = np.ascontiguousarray(operators)
    operators.setflags(write=False)
    return operators


def _group_from_generators(generators: list[np.ndarray]) -> np.ndarray:
    identity = np.eye(3, dtype=np.float64)
    known = {_matrix_key(identity): identity}
    frontier = [identity]
    all_generators = [as_float_array(generator, shape=(3, 3)) for generator in generators]
    while frontier:
        current = frontier.pop()
        for generator in all_generators:
            for candidate in (current @ generator, generator @ current):
                key = _matrix_key(candidate)
                if key not in known:
                    known[key] = candidate
                    frontier.append(candidate)
    return _unique_rotation_matrices(list(known.values()))


def _point_group_generators() -> dict[str, list[np.ndarray]]:
    return {
        "1": [],
        "2": [_rotation_matrix_from_axis_angle([0.0, 0.0, 1.0], 180.0)],
        "222": [
            _rotation_matrix_from_axis_angle([1.0, 0.0, 0.0], 180.0),
            _rotation_matrix_from_axis_angle([0.0, 1.0, 0.0], 180.0),
        ],
        "4": [_rotation_matrix_from_axis_angle([0.0, 0.0, 1.0], 90.0)],
        "422": [
            _rotation_matrix_from_axis_angle([0.0, 0.0, 1.0], 90.0),
            _rotation_matrix_from_axis_angle([1.0, 0.0, 0.0], 180.0),
        ],
        "3": [_rotation_matrix_from_axis_angle([0.0, 0.0, 1.0], 120.0)],
        "32": [
            _rotation_matrix_from_axis_angle([0.0, 0.0, 1.0], 120.0),
            _rotation_matrix_from_axis_angle([1.0, 0.0, 0.0], 180.0),
        ],
        "6": [_rotation_matrix_from_axis_angle([0.0, 0.0, 1.0], 60.0)],
        "622": [
            _rotation_matrix_from_axis_angle([0.0, 0.0, 1.0], 60.0),
            _rotation_matrix_from_axis_angle([1.0, 0.0, 0.0], 180.0),
        ],
        "23": [
            _rotation_matrix_from_axis_angle([1.0, 0.0, 0.0], 180.0),
            _rotation_matrix_from_axis_angle([1.0, 1.0, 1.0], 120.0),
        ],
        "432": [
            _rotation_matrix_from_axis_angle([0.0, 0.0, 1.0], 90.0),
            _rotation_matrix_from_axis_angle([1.0, 1.0, 1.0], 120.0),
        ],
    }


_SECTOR_TOLERANCE = 1e-8


def _normalized_proper_point_group(point_group: str) -> str:
    return proper_subgroup_symbol_for(normalize_point_group_symbol(point_group))


def _sector_array(rows: list[list[float]]) -> np.ndarray:
    if not rows:
        return as_float_array(np.zeros((0, 3), dtype=np.float64), shape=(None, 3))
    return normalize_vectors(np.array(rows, dtype=np.float64))


@cache
def _sector_geometry_table() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    # Exact Laue-reduced (antipodal, upper hemisphere) sector polygons per
    # proper rotation group. Vertices are ordered loops; edge i is the great
    # circle arc from vertex i to vertex i+1 with the given inward normal.
    # Sector area is 4*pi / (2 * group order).
    half = 0.5
    root3_half = np.sqrt(3.0) / 2.0
    z_axis = [0.0, 0.0, 1.0]
    x_axis = [1.0, 0.0, 0.0]
    y_axis = [0.0, 1.0, 0.0]
    y_normal = [0.0, 1.0, 0.0]
    octant_vertices = _sector_array([z_axis, x_axis, [0.0, 1.0, 0.0]])
    octant_normals = _sector_array([y_normal, z_axis, x_axis])
    return {
        "1": (_sector_array([]), _sector_array([z_axis])),
        "2": (
            _sector_array([x_axis, [-1.0, 0.0, 0.0]]),
            _sector_array([z_axis, y_normal]),
        ),
        "222": (octant_vertices, octant_normals),
        "4": (octant_vertices, octant_normals),
        "422": (
            _sector_array([z_axis, x_axis, [1.0, 1.0, 0.0]]),
            _sector_array([y_normal, z_axis, [1.0, -1.0, 0.0]]),
        ),
        "3": (
            _sector_array([z_axis, x_axis, [-half, root3_half, 0.0]]),
            _sector_array([y_normal, z_axis, [root3_half, half, 0.0]]),
        ),
        # For D3 the antipodal-composed two-fold axes at azimuths 0/120/240
        # induce mirror lines at azimuths 30/90/150, so the fundamental wedge
        # is [30, 90] degrees rather than a wedge anchored at azimuth 0.
        "32": (
            _sector_array([z_axis, [root3_half, half, 0.0], y_axis]),
            _sector_array([[-half, root3_half, 0.0], z_axis, x_axis]),
        ),
        "6": (
            _sector_array([z_axis, x_axis, [half, root3_half, 0.0]]),
            _sector_array([y_normal, z_axis, [root3_half, -half, 0.0]]),
        ),
        "622": (
            _sector_array([z_axis, x_axis, [root3_half, half, 0.0]]),
            _sector_array([y_normal, z_axis, [half, -root3_half, 0.0]]),
        ),
        "23": (
            _sector_array([z_axis, x_axis, [1.0, 1.0, 1.0]]),
            _sector_array([y_normal, [0.0, -1.0, 1.0], [1.0, -1.0, 0.0]]),
        ),
        "432": (
            _sector_array([z_axis, [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]]),
            _sector_array([y_normal, [-1.0, 0.0, 1.0], [1.0, -1.0, 0.0]]),
        ),
    }


def _sector_vertices_for_group(proper_group: str) -> np.ndarray:
    return _sector_geometry_table()[proper_group][0]


def _sector_edge_normals_for_group(proper_group: str) -> np.ndarray:
    return _sector_geometry_table()[proper_group][1]


def _turned(operators: np.ndarray, setting: np.ndarray) -> np.ndarray:
    """``Q S Q^T`` for every operator ``S``: the group carried into setting ``Q``."""

    turned = np.einsum("ij,njk,lk->nil", setting, np.asarray(operators), setting)
    return np.ascontiguousarray(turned)


def _same_operator_set(first: np.ndarray, second: np.ndarray, tolerance: float) -> bool:
    if first.shape != second.shape:
        return False
    close = np.all(
        np.abs(first[:, None, :, :] - second[None, :, :, :]) <= tolerance, axis=(2, 3)
    )
    return bool(np.all(np.any(close, axis=0)) and np.all(np.any(close, axis=1)))


def _operation_axis(operation: np.ndarray) -> tuple[float, float, np.ndarray | None]:
    """Determinant, rotation angle and signed axis of an orthogonal operation.

    The rotation part is ``det * operation``; its axis is signed by the sense
    of rotation for angles below 180 degrees and has an arbitrary sign at
    180 degrees, where the caller tries both. The identity has no axis.
    """

    determinant = float(np.sign(np.linalg.det(operation)))
    rotation = determinant * operation
    cosine = float(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0))
    angle = float(np.arccos(cosine))
    if angle < 1e-6:
        return determinant, 0.0, None
    skew = np.array(
        [
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ]
    )
    if np.linalg.norm(skew) > 1e-6:
        return determinant, angle, skew / np.linalg.norm(skew)
    symmetric = rotation + np.eye(3)
    column = symmetric[:, int(np.argmax(np.linalg.norm(symmetric, axis=0)))]
    return determinant, angle, column / np.linalg.norm(column)


def _frame_from_axes(first: np.ndarray, second: np.ndarray | None) -> np.ndarray:
    """A right-handed orthonormal frame whose first column is ``first``."""

    if second is None:
        helper = np.eye(3)[int(np.argmin(np.abs(first)))]
        second = helper - (helper @ first) * first
    else:
        second = second - (second @ first) * first
    second = second / np.linalg.norm(second)
    return np.column_stack([first, second, np.cross(first, second)])


_DescribedOperation = tuple[float, float, np.ndarray | None]


def _principal_axes(
    described: list[_DescribedOperation], with_axes: list[int]
) -> tuple[int, int | None]:
    """The principal operation (smallest non-zero angle) and the first one on another axis.

    ``None`` for the second when every axis is parallel to the principal one.
    """

    first = min(with_axes, key=lambda index: described[index][1])
    first_axis = described[first][2]
    assert first_axis is not None
    for index in with_axes:
        axis = described[index][2]
        assert axis is not None
        if abs(float(axis @ first_axis)) < 1.0 - 1e-6:
            return first, index
    return first, None


def _matching_axes(
    observed_described: list[_DescribedOperation], entry: _DescribedOperation
) -> list[np.ndarray]:
    """The axes of observed operations of ``entry``'s kind; a two-fold's axis in both senses."""

    found = []
    for determinant, angle, axis in observed_described:
        if axis is None or determinant != entry[0] or abs(angle - entry[1]) > 1e-4:
            continue
        found.append(axis)
        if abs(angle - np.pi) < 1e-4:
            found.append(-axis)
    return found


def _proper_setting(
    first_image: np.ndarray, second_image: np.ndarray | None, reference_frame: np.ndarray
) -> np.ndarray | None:
    """The rotation carrying the reference axis frame onto the image one; ``None`` if improper."""

    frame = _frame_from_axes(first_image, second_image)
    setting = frame @ reference_frame.T
    # Re-orthonormalize so the rotation is exact to rounding.
    left, _, right = np.linalg.svd(setting)
    proper: np.ndarray = left @ right
    if np.linalg.det(proper) < 0.0:
        return None
    return proper


def _setting_rotation_between(
    reference: np.ndarray, observed: np.ndarray, tolerance: float
) -> np.ndarray | None:
    """A proper rotation ``Q`` with ``Q reference Q^T`` equal to ``observed``.

    Two operations of the reference group with non-parallel axes fix the
    orientation completely, so every pair of observed operations of the same
    kind (determinant and angle) and the same inter-axis angle is a candidate
    image; ``Q`` is the rotation carrying the one pair of axis frames onto the
    other, and the first candidate that maps the whole group is returned. A
    group with a single axis direction (cyclic, possibly with inversion or a
    mirror normal to the axis) commutes with rotations about that axis, so any
    rotation carrying the axis onto its image serves.
    """

    described = [_operation_axis(operation) for operation in reference]
    with_axes = [index for index, entry in enumerate(described) if entry[2] is not None]
    if not with_axes:
        return np.eye(3) if _same_operator_set(reference, observed, tolerance) else None
    first, second = _principal_axes(described, with_axes)
    first_axis = described[first][2]
    assert first_axis is not None
    observed_described = [_operation_axis(operation) for operation in observed]
    second_axis = None if second is None else described[second][2]
    reference_frame = _frame_from_axes(first_axis, second_axis)
    for first_image in _matching_axes(observed_described, described[first]):
        second_images: list[np.ndarray | None] = (
            [None]
            if second is None
            else list(_matching_axes(observed_described, described[second]))
        )
        for second_image in second_images:
            if second_image is not None:
                assert second_axis is not None
                if abs(float(second_image @ first_image) - float(second_axis @ first_axis)) > 1e-4:
                    continue
            setting = _proper_setting(first_image, second_image, reference_frame)
            if setting is None:
                continue
            if _same_operator_set(_turned(reference, setting), observed, tolerance):
                return np.asarray(setting, dtype=np.float64)
    return None


def _setting_symbol_for(symbol: str, setting: np.ndarray) -> str | None:
    """The setting symbol of ``symbol``'s group whose operators setting ``Q`` gives.

    ``None`` when no symbol names that orientation of the group.
    """

    canonical = normalize_point_group_symbol(symbol)
    reference = base_point_group_operators(canonical)
    target = _turned(reference, setting)
    for candidate in point_group_setting_symbols(canonical):
        if _same_operator_set(_turned(reference, point_group_setting(candidate)[1]), target, 1e-8):
            return candidate
    return None


@cache
def _operators_for_proper_point_group(proper_group: str) -> np.ndarray:
    operators = _group_from_generators(_point_group_generators()[proper_group])
    operators.setflags(write=False)
    return operators


def _full_point_group_operators(point_group: str, proper: np.ndarray) -> np.ndarray:
    """Every operation of ``point_group``, proper and improper, as 3x3 matrices.

    ``proper`` is the stored rotation group. A centrosymmetric group adds the
    inversion of each rotation. A non-centrosymmetric group with improper
    operations (the ten groups ``m``, ``mm2``, ``4mm``, ``-4``, ``-42m``, ``3m``,
    ``-6``, ``6mm``, ``-6m2``, ``-43m``) has as improper operations exactly
    ``-R`` for the rotations ``R`` of its Laue class that it does not contain
    itself: its Laue class is the group with inversion added, whose rotation
    group is ``proper`` together with those ``R``. Those rotations are taken
    from the standard setting of the Laue class, and the stored operators must
    then lie in it, which is checked rather than assumed. A symmetry in another
    setting is turned back to the canonical one by the caller first.
    """

    try:
        symbol = normalize_point_group_symbol(point_group)
        laue = laue_class_symbol_for(symbol)
    except (KeyError, ValueError):
        return proper
    if symbol == laue:
        full = np.concatenate([proper, -proper], axis=0)
        full.setflags(write=False)
        return full
    laue_rotations = _operators_for_proper_point_group(_normalized_proper_point_group(laue))
    if laue_rotations.shape[0] == proper.shape[0]:
        return proper
    matches = np.all(
        np.isclose(laue_rotations[:, None, :, :], proper[None, :, :, :], atol=1e-8),
        axis=(2, 3),
    )
    if not np.all(np.any(matches, axis=0)):
        raise ValueError(
            f"The stored operators of point group {point_group} are not in the standard "
            "setting of its Laue class, so its mirror operations cannot be placed. Build "
            "the symmetry with SymmetrySpec.from_point_group."
        )
    extra = laue_rotations[~np.any(matches, axis=1)]
    full = np.concatenate([proper, -extra], axis=0)
    full.setflags(write=False)
    return full


def _canonical_vector_index(vectors: np.ndarray) -> int:
    rounded = np.round(vectors, decimals=12)
    return int(np.lexsort((rounded[:, 1], rounded[:, 0], rounded[:, 2]))[-1])


# Orbit block held in memory while reducing: rows x operators x 3 doubles. 8192
# rows against the largest antipodal orbit (48 members for m-3m) is roughly
# 9 MB, which keeps a million-point EBSD map inside cache-friendly chunks
# instead of materializing a gigabyte-scale orbit array in one allocation.
_SECTOR_REDUCTION_CHUNK = 8192


def _reduce_normalized_vectors_to_sector(
    normalized: np.ndarray,
    operators: np.ndarray,
    edge_normals: np.ndarray,
    *,
    antipodal: bool,
) -> np.ndarray:
    """Fundamental-sector representatives for a block of unit vectors.

    The vectorized core of
    :meth:`SymmetrySpec.reduce_vectors_to_fundamental_sector`. For every input
    direction the full symmetry orbit is formed at once, tested against the
    sector bounding planes in one matrix product, and the representative chosen
    by a single ``lexsort`` whose key ordering reproduces the scalar rule
    exactly: prefer members inside the sector, and among equals take the
    largest ``(z, x, y)`` after rounding to 12 decimals. When no orbit member
    passes the sector test — possible on a sector boundary within tolerance —
    the ordering falls through to the canonical representative, which is the
    same fallback the scalar routine takes.

    Parameters
    ----------
    normalized : np.ndarray
        ``(n, 3)`` unit vectors.
    operators : np.ndarray
        ``(order, 3, 3)`` proper rotations of the group.
    edge_normals : np.ndarray
        ``(k, 3)`` inward normals of the sector bounding planes.
    antipodal : bool
        Include the negated orbit, treating a direction and its reverse as
        equivalent.

    Returns
    -------
    np.ndarray
        ``(n, 3)`` unit representatives, one per input row.
    """

    count = normalized.shape[0]
    if count == 0:
        return np.zeros((0, 3), dtype=np.float64)

    reduced = np.empty((count, 3), dtype=np.float64)
    for start in range(0, count, _SECTOR_REDUCTION_CHUNK):
        block = normalized[start : start + _SECTOR_REDUCTION_CHUNK]
        # (rows, members, 3): every operator applied to every direction, as one
        # dense product against the operators stacked into a (3 * order, 3)
        # matrix. The inputs are already unit and the operators are rotations,
        # so the orbit is unit too and needs no renormalization — doing it here
        # would run a square root over `order` times more rows than the caller
        # already normalized, to recover the last bit of a value that is
        # correct to within it.
        orbit = (block @ operators.reshape(-1, 3).T).reshape(block.shape[0], -1, 3)
        if antipodal:
            orbit = np.concatenate([orbit, -orbit], axis=1)

        rows, members = orbit.shape[0], orbit.shape[1]
        inside = np.all(orbit @ edge_normals.T >= -_SECTOR_TOLERANCE, axis=-1)

        # A direction in general position has exactly one orbit member in the
        # sector, and that member needs no ordering to identify. Only rows on a
        # sector boundary (several members admitted within tolerance) or just
        # outside it (none admitted) need the full lexicographic rule, so the
        # sort runs over those rows alone.
        chosen = np.argmax(inside, axis=1)
        ambiguous = np.flatnonzero(inside.sum(axis=1) != 1)
        if ambiguous.size:
            subset = orbit[ambiguous]
            flat = np.round(subset, decimals=12).reshape(-1, 3)
            row_index = np.repeat(np.arange(ambiguous.size), members)
            # Last lexsort key is the primary one: group by row, then put the
            # in-sector members after the outside ones, then order by (z, x, y).
            # The final entry of each row group is the representative — falling
            # through to the canonical member when the sector admitted none.
            order = np.lexsort(
                (
                    flat[:, 1],
                    flat[:, 0],
                    flat[:, 2],
                    inside[ambiguous].ravel(),
                    row_index,
                ),
            )
            chosen[ambiguous] = order.reshape(ambiguous.size, members)[:, -1] % members

        reduced[start : start + rows] = orbit[np.arange(rows), chosen]
    # The representatives are unit already, to within the rounding of one
    # rotation. They are renormalized here anyway, because callers and JSON
    # contracts round-trip them and a norm off by an ulp survives that trip
    # visibly — but on the n chosen rows, not on the 2 * order * n rows of the
    # orbit they were chosen from.
    return normalize_vectors(reduced)


def _require_symmetry_operators(spec: SymmetrySpec) -> None:
    """Validate the declared proper subgroup without reordering the supplied rotations."""
    if not len(spec.operators):
        raise ValueError("Symmetry operators must include at least one rotation.")
    try:
        proper_group = _normalized_proper_point_group(spec.point_group)
    except ValueError:
        # Custom sets and sampled continuous specimen symmetries have no tabulated order.
        return
    expected = _operators_for_proper_point_group(proper_group)
    if spec.setting_rotation is not None:
        expected = _turned(expected, spec.setting_rotation)
    if not _same_operator_set(spec.operators, expected, 1e-8):
        raise ValueError(
            f"Symmetry operators must match the {len(expected)} proper rotations of "
            f"{spec.point_group} in the declared setting. Use SymmetrySpec.from_point_group "
            "to construct the complete set."
        )


@dataclass(frozen=True, slots=True, eq=False)
class SymmetrySpec:
    """A crystal or specimen symmetry group, as explicit rotation operators.

    Purpose
    -------
    The symmetry authority of the library. Every symmetry-aware operation —
    orientation reduction, disorientation, pole-figure families, inverse
    pole figures, variant enumeration — consumes this one type, so no
    subsystem defines its own symmetry model.

    The stored operators are the *proper rotations* of the group: an
    orientation is a rotation, so improper operators cannot map one
    orientation onto another. Use :meth:`to_point_group` when mirrors,
    inversion, and rotoinversions are needed as well.

    Attributes
    ----------
    name : str
    point_group : str
        Hermann-Mauguin symbol. May name a centrosymmetric or Laue group;
        the operators stored are those of the corresponding proper group.
    operators : np.ndarray
        ``(order, 3, 3)`` rotation matrices. At least one is required. For a
        recognized crystallographic symbol these must be all the proper
        rotations in the stated setting, in any order. Use :meth:`from_point_group`
        to obtain the complete set from a symbol.
    specimen_symmetry : str, optional
        Name of an associated statistical specimen symmetry.
    reference_frame : ReferenceFrame, optional
        The frame the operators act in. Strongly recommended: without it,
        vectors handed to this specification cannot be frame-checked.
    provenance : ProvenanceRecord, optional
    setting_rotation : np.ndarray, optional
        The proper rotation ``Q`` that carries the canonical setting of the
        point group onto the one this symmetry is in: the operators are
        ``Q S Q^T`` for the canonical operators ``S``, and every
        setting-dependent geometry (fundamental sector, mirror operations)
        turns with them. ``None`` is the canonical setting. A monoclinic
        phase with ``b`` unique, a ``P-4m2`` or a ``P312`` structure need it;
        :meth:`from_point_group` sets it from a setting symbol such as
        ``"12/m1"`` and :meth:`from_point_group_operations` from the operations
        of a structure.
    """

    name: str
    point_group: str
    operators: np.ndarray = field(default_factory=lambda: np.eye(3)[None, :, :])
    specimen_symmetry: str | None = None
    reference_frame: ReferenceFrame | None = None
    provenance: ProvenanceRecord | None = None
    setting_rotation: np.ndarray | None = None

    def __eq__(self, other: object) -> bool:
        # The generated dataclass __eq__ would compare the operator ndarray with
        # `==` and raise on distinct-but-equal instances; equality here is the
        # symmetry identity (provenance excluded).
        if not isinstance(other, SymmetrySpec):
            return NotImplemented
        return (
            self.name == other.name
            and self.point_group == other.point_group
            and self.specimen_symmetry == other.specimen_symmetry
            and self.reference_frame == other.reference_frame
            and bool(np.array_equal(self.operators, other.operators))
            and bool(np.allclose(self.setting, other.setting, atol=1e-12))
        )

    def __hash__(self) -> int:
        return hash((self.name, self.point_group, self.specimen_symmetry))

    def __post_init__(self) -> None:
        operators = as_float_array(self.operators, shape=(None, 3, 3))
        for operator in operators:
            if not is_rotation_matrix(operator):
                raise ValueError("All symmetry operators must be proper rotation matrices.")
        if self.reference_frame is not None and self.reference_frame.domain not in {
            FrameDomain.CRYSTAL,
            FrameDomain.SPECIMEN,
        }:
            raise ValueError(
                "SymmetrySpec.reference_frame must belong to the crystal or specimen domain."
            )
        object.__setattr__(self, "operators", operators)
        if self.setting_rotation is not None:
            setting = as_float_array(self.setting_rotation, shape=(3, 3))
            if not is_rotation_matrix(setting):
                raise ValueError("SymmetrySpec.setting_rotation must be a proper rotation matrix.")
            if np.allclose(setting, np.eye(3), atol=1e-12):
                object.__setattr__(self, "setting_rotation", None)
            else:
                object.__setattr__(self, "setting_rotation", setting)
        _require_symmetry_operators(self)

    @property
    def setting(self) -> np.ndarray:
        """The setting rotation ``Q``, the identity for the canonical setting."""

        if self.setting_rotation is None:
            return np.eye(3, dtype=np.float64)
        return np.asarray(self.setting_rotation, dtype=np.float64)

    @property
    def order(self) -> int:
        """Number of symmetry operators in the group.

        24 for cubic ``432``, 12 for hexagonal ``622``, 1 for triclinic. This is
        the factor by which the orientation fundamental region shrinks, and the
        multiplier on the cost of every symmetry-aware reduction.
        """

        return int(self.operators.shape[0])

    @property
    def proper_point_group(self) -> str:
        """The rotation (proper) point group corresponding to this symmetry.

        Diffraction and orientation work is governed by the rotation subgroup:
        an orientation is a rotation, so improper operators cannot map one
        orientation onto another. This normalizes any Hermann-Mauguin symbol —
        including centrosymmetric and Laue symbols — to the proper group whose
        operators are actually stored.
        """

        return _normalized_proper_point_group(self.point_group)

    @property
    def laue_group_symbol(self) -> str:
        """Hermann-Mauguin symbol of the Laue class of this point group.

        The Laue class is the point group with inversion added. It is what a
        diffraction experiment can determine, because Friedel's law makes
        ``+g`` and ``-g`` equal in intensity under kinematic scattering.
        """

        return laue_class_symbol_for(self.point_group)

    @property
    def is_laue(self) -> bool:
        """Whether this symmetry is already a Laue (centrosymmetric) group."""

        return normalize_point_group_symbol(self.point_group) == self.laue_group_symbol

    def to_point_group(self) -> PointGroup:
        """The full :class:`~pytex.core.point_groups.PointGroup` for this symmetry.

        ``SymmetrySpec`` carries the proper operators used for orientation
        algebra; the ``PointGroup`` additionally carries improper operators,
        mirror normals, Schoenflies naming, and crystal-system membership.
        """

        group = PointGroup.from_symbol(normalize_point_group_symbol(self.point_group))
        base = base_point_group_operators(self.point_group)
        return PointGroup(
            hermann_mauguin=group.hermann_mauguin,
            schoenflies=group.schoenflies,
            crystal_system=group.crystal_system,
            operators=base if self.setting_rotation is None else _turned(base, self.setting),
        )

    def laue_symmetry(self) -> SymmetrySpec:
        """The Laue-class symmetry corresponding to this one.

        Use it when a calculation must respect only what diffraction can
        distinguish — pole figures and inverse pole figures being the standard
        cases. The Laue class keeps the orientation of this symmetry's
        elements. When a named setting of the Laue group has the same
        operators, that setting and its conventional fundamental sector are
        used: the Laue class of ``-4m2`` is ``4/mmm`` itself, with the
        001-100-110 triangle.
        """

        laue = self.laue_group_symbol
        if self.setting_rotation is not None:
            named = _setting_symbol_for(laue, self.setting)
            if named is None:
                return SymmetrySpec.from_point_group(
                    laue,
                    reference_frame=self.reference_frame,
                    specimen_symmetry=self.specimen_symmetry,
                    provenance=self.provenance,
                    setting_rotation=self.setting @ point_group_setting(laue)[1].T,
                )
            laue = named
        return SymmetrySpec.from_point_group(
            laue,
            reference_frame=self.reference_frame,
            specimen_symmetry=self.specimen_symmetry,
            provenance=self.provenance,
        )

    @classmethod
    def identity(
        cls,
        *,
        name: str = "identity",
        point_group: str = "1",
        reference_frame: ReferenceFrame | None = None,
    ) -> SymmetrySpec:
        """The trivial symmetry: one operator, point group ``1``.

        The correct explicit choice for a triclinic phase and for "no specimen
        symmetry assumed", which is preferable to leaving symmetry unset.
        """

        return cls(
            name=name,
            point_group=point_group,
            operators=np.eye(3)[None, :, :],
            reference_frame=reference_frame,
        )

    @classmethod
    def from_point_group(
        cls,
        point_group: str,
        *,
        reference_frame: ReferenceFrame | None = None,
        specimen_symmetry: str | None = None,
        provenance: ProvenanceRecord | None = None,
        setting_rotation: ArrayLike | None = None,
    ) -> SymmetrySpec:
        """Build a symmetry specification from a Hermann-Mauguin symbol.

        Purpose
        -------
        The standard constructor: it expands the symbol into the explicit
        rotation-operator array that every symmetry-aware calculation consumes.

        Parameters
        ----------
        point_group : str
            Hermann-Mauguin symbol, for example ``"m-3m"``, ``"432"``,
            ``"6/mmm"``. The stored operators are those of the corresponding
            proper group. A setting symbol places the symmetry elements:
            ``"12/m1"`` puts the monoclinic two-fold along ``b`` (the bare
            ``"2/m"`` keeps it along ``c``), and ``"-4m2"``, ``"312"``,
            ``"31m"``, ``"-31m"`` and ``"-62m"`` turn the secondary elements
            about the principal axis (see
            :func:`~pytex.core.point_groups.point_group_setting`).
        reference_frame : ReferenceFrame, optional
            The frame the operators act in. Strongly recommended: without it,
            the specification cannot verify that vectors handed to it live in
            the right frame.
        specimen_symmetry : str, optional
            Name of an associated statistical specimen symmetry.
        provenance : ProvenanceRecord, optional
        setting_rotation : array_like, optional
            A further proper rotation applied after the symbol's own setting,
            for a setting no symbol names (a rhombohedral cell on rhombohedral
            axes, for example). :meth:`from_point_group_operations` finds it
            from a structure's operations.

        Returns
        -------
        SymmetrySpec
        """

        proper_group = _normalized_proper_point_group(point_group)
        operators = _operators_for_proper_point_group(proper_group)
        setting = point_group_setting(point_group)[1]
        if setting_rotation is not None:
            extra = as_float_array(setting_rotation, shape=(3, 3))
            if not is_rotation_matrix(extra):
                raise ValueError("setting_rotation must be a proper rotation matrix.")
            setting = extra @ setting
        is_canonical = bool(np.allclose(setting, np.eye(3), atol=1e-12))
        return cls(
            name=proper_group,
            point_group=point_group,
            operators=operators if is_canonical else _turned(operators, setting),
            specimen_symmetry=specimen_symmetry,
            reference_frame=reference_frame,
            provenance=provenance,
            setting_rotation=None if is_canonical else setting,
        )

    @classmethod
    def from_point_group_operations(
        cls,
        point_group: str,
        operations: ArrayLike,
        *,
        reference_frame: ReferenceFrame | None = None,
        specimen_symmetry: str | None = None,
        provenance: ProvenanceRecord | None = None,
        tolerance: float = 1e-5,
    ) -> SymmetrySpec:
        """The symmetry of a structure, in the setting its own operations show.

        Purpose
        -------
        A point-group symbol does not say how the symmetry elements sit
        relative to the crystal axes: ``P2_1/c`` has its two-fold along ``b``,
        ``P-4m2`` its two-folds along ``<110>``, ``P312`` along ``<1-10>``.
        Building the symmetry from the symbol alone would put them in the
        canonical setting, where they are not symmetries of the structure at
        all. This finds the proper rotation that carries the canonical group
        onto the operations actually present, names the setting where a
        symbol exists for it, and checks the result.

        Parameters
        ----------
        point_group : str
            The symbol of the group the operations form, for example what
            spglib reports.
        operations : array_like
            ``(order, 3, 3)`` point-group operations, proper and improper, in
            the crystal Cartesian frame of ``reference_frame``.
        reference_frame, specimen_symmetry, provenance
            As for :meth:`from_point_group`.
        tolerance : float
            Element-wise tolerance for matching operations.

        Returns
        -------
        SymmetrySpec
            Whose :attr:`point_group_operators` equal ``operations``.

        Raises
        ------
        ValueError
            When the operations are not the named group in any orientation.
        """

        observed = as_float_array(operations, shape=(None, 3, 3))
        canonical = normalize_point_group_symbol(point_group)
        reference = base_point_group_operators(canonical)
        if observed.shape[0] != reference.shape[0]:
            raise ValueError(
                f"{observed.shape[0]} operations cannot form point group {point_group}, "
                f"which has {reference.shape[0]}."
            )
        for symbol in point_group_setting_symbols(canonical):
            named = point_group_setting(symbol)[1]
            if _same_operator_set(_turned(reference, named), observed, tolerance):
                return cls.from_point_group(
                    symbol,
                    reference_frame=reference_frame,
                    specimen_symmetry=specimen_symmetry,
                    provenance=provenance,
                )
        setting = _setting_rotation_between(reference, observed, tolerance)
        if setting is None:
            raise ValueError(
                f"The operations given do not form point group {point_group} in any "
                "orientation of the crystal Cartesian frame."
            )
        # The setting was measured from the base orientation of the generators;
        # from_point_group applies the canonical symbol's own setting (the 90
        # degree turn of -6m2) first, so that is taken off here.
        return cls.from_point_group(
            canonical,
            reference_frame=reference_frame,
            specimen_symmetry=specimen_symmetry,
            provenance=provenance,
            setting_rotation=setting @ point_group_setting(canonical)[1].T,
        )

    @classmethod
    def specimen(
        cls,
        name: str = "triclinic",
        *,
        reference_frame: ReferenceFrame | None = None,
        provenance: ProvenanceRecord | None = None,
    ) -> SymmetrySpec:
        """Build a statistical specimen (sample) symmetry by name.

        Purpose
        -------
        Specimen symmetry expresses an assumption about the *process*, not about
        the crystal: rolling is usually taken to impose orthorhombic sample
        symmetry, axisymmetric drawing to impose a fibre symmetry. Imposing it
        averages the ODF over those operations, which sharpens statistics when
        the assumption holds and fabricates symmetry when it does not.

        Parameters
        ----------
        name : str
            Specimen symmetry name; ``"triclinic"`` (no assumption) by default.
            An unsupported name raises and lists the supported ones.
        reference_frame : ReferenceFrame, optional
            Must be a specimen-domain frame.
        provenance : ProvenanceRecord, optional
        """

        normalized = name.strip().lower()
        if reference_frame is not None and reference_frame.domain != FrameDomain.SPECIMEN:
            raise ValueError(
                "SymmetrySpec.specimen reference_frame must belong to the specimen domain."
            )
        if normalized in _AXIAL_SPECIMEN_SYMMETRY_NAMES:
            return cls(
                name="specimen-axial",
                point_group=_AXIAL_POINT_GROUP,
                operators=_axial_specimen_operators(),
                specimen_symmetry="axial",
                reference_frame=reference_frame,
                provenance=provenance,
            )
        point_group = _SPECIMEN_SYMMETRY_POINT_GROUPS.get(normalized)
        if point_group is None:
            supported = ", ".join(
                sorted({*_SPECIMEN_SYMMETRY_POINT_GROUPS, *_AXIAL_SPECIMEN_SYMMETRY_NAMES})
            )
            raise ValueError(
                f"Unsupported specimen symmetry '{name}'. Supported names: {supported}."
            )
        spec = cls.from_point_group(
            point_group,
            reference_frame=reference_frame,
            specimen_symmetry=normalized,
            provenance=provenance,
        )
        return cls(
            name=f"specimen-{normalized}",
            point_group=spec.point_group,
            operators=spec.operators,
            specimen_symmetry=normalized,
            reference_frame=reference_frame,
            provenance=provenance,
        )

    def apply_to_vectors(self, vectors: ArrayLike | VectorSet) -> np.ndarray:
        """Apply every symmetry operator to the given vectors.

        Parameters
        ----------
        vectors : ArrayLike or VectorSet
            Any array ending in dimension 3. A ``VectorSet`` must carry this
            specification's reference frame, which is checked.

        Returns
        -------
        np.ndarray
            Shape ``(order, ...)``: the operator axis is prepended, so the
            result is the full orbit rather than a reduced representative.
            Read-only.
        """

        if isinstance(vectors, VectorSet):
            if self.reference_frame is not None and vectors.reference_frame != self.reference_frame:
                raise ValueError(
                    "VectorSet.reference_frame must match SymmetrySpec.reference_frame."
                )
            array = vectors.values
        else:
            array = np.asarray(vectors, dtype=np.float64)
        if array.shape[-1] != 3:
            raise ValueError("Input vectors must end with dimension 3.")
        transformed = np.einsum("oij,...j->o...i", self.operators, array, optimize=True)
        transformed = np.ascontiguousarray(transformed)
        transformed.setflags(write=False)
        return transformed

    def apply_to_rotation_matrices(self, matrices: ArrayLike, *, side: str = "right") -> np.ndarray:
        """Apply every symmetry operator to a stack of rotation matrices.

        Purpose
        -------
        Orientations and misorientations transform by symmetry on a *side*:
        crystal symmetry acts on the right of a crystal-to-specimen orientation,
        specimen symmetry on the left. Getting the side wrong silently produces
        a different, wrong orbit, so the side is an explicit argument here.

        Parameters
        ----------
        matrices : ArrayLike
            Any array with trailing shape ``(3, 3)``.
        side : str
            ``"right"`` (default) for crystal symmetry, ``"left"`` for specimen
            symmetry.

        Returns
        -------
        np.ndarray
            Shape ``(order, ..., 3, 3)``, read-only.
        """

        rotations = np.asarray(matrices, dtype=np.float64)
        if rotations.shape[-2:] != (3, 3):
            raise ValueError("Input rotation matrices must have trailing shape (3, 3).")
        if side == "right":
            transformed = np.einsum("...ij,ojk->o...ik", rotations, self.operators, optimize=True)
        elif side == "left":
            transformed = np.einsum("oij,...jk->o...ik", self.operators, rotations, optimize=True)
        else:
            raise ValueError("side must be either 'left' or 'right'.")
        transformed = np.ascontiguousarray(transformed)
        transformed.setflags(write=False)
        return transformed

    def equivalent_vectors(self, vector: ArrayLike, *, antipodal: bool = False) -> np.ndarray:
        """The distinct symmetry-equivalent unit vectors of one direction.

        Duplicates produced by operators that fix the direction are removed, so
        the returned count is the true multiplicity of the direction — 6 for
        cubic ``<100>``, 8 for ``<111>``.

        Parameters
        ----------
        vector : ArrayLike
            A single direction; normalized internally.
        antipodal : bool
            Also include the negated vectors, giving the family without a sense.

        Returns
        -------
        np.ndarray
            ``(m, 3)`` unit vectors, read-only.
        """

        candidates = self.apply_to_vectors(vector)
        candidates = normalize_vectors(candidates)
        if antipodal:
            combined = np.concatenate([candidates, -candidates], axis=0)
            candidates = normalize_vectors(combined)
        unique_vectors: dict[tuple[float, ...], np.ndarray] = {}
        for candidate in candidates:
            key = tuple(np.round(candidate, decimals=8))
            unique_vectors[key] = candidate
        array = np.stack(list(unique_vectors.values()), axis=0)
        array = np.ascontiguousarray(array)
        array.setflags(write=False)
        return array

    @property
    def point_group_operators(self) -> np.ndarray:
        """Every operation of the point group, proper and improper.

        ``operators`` holds the rotations only, which is what orientation
        algebra needs: a crystal is turned, never reflected. A *family* of
        planes or directions is a different question -- which lattice
        directions are physically equivalent in the crystal -- and a mirror
        relates equivalent directions as surely as a rotation does. These are
        the operators that answer it: ``(order, 3, 3)`` matrices, with
        determinant ``-1`` for the improper ones, in this specification's
        frame. For a symbol outside the 32 crystallographic point groups (a
        discretized axial specimen symmetry, say) the rotations are returned.
        """

        if self.setting_rotation is None:
            return _full_point_group_operators(self.point_group, np.asarray(self.operators))
        setting = self.setting
        canonical = _turned(np.asarray(self.operators), setting.T)
        full = _turned(_full_point_group_operators(self.point_group, canonical), setting)
        full.setflags(write=False)
        return full

    def family_vectors(self, vector: ArrayLike, *, antipodal: bool = False) -> np.ndarray:
        """The crystallographic family of one direction: its point-group orbit.

        The members of ``{hkl}`` or ``<uvw>``. Unlike :meth:`equivalent_vectors`,
        which is the orbit under the rotations alone, this applies the whole
        point group, mirrors included, as International Tables and MTEX's
        ``symmetrise`` do. The two differ only for point groups with improper
        operations: a centrosymmetric group adds ``-v`` to every family, and a
        polar or non-centrosymmetric group with mirrors (``4mm``, ``6mm``,
        ``-43m`` and seven others) adds the mirror images, which is why ``{120}``
        in ``-43m`` has twice as many members as under its rotations ``23``.
        Use this for pole-figure families and diffraction multiplicities; use
        :meth:`equivalent_vectors` where the orbit must stay within a proper
        rotation group.

        Parameters
        ----------
        vector : ArrayLike
            A single direction; normalized internally.
        antipodal : bool
            Also include the negated vectors (Friedel's law for a reflection,
            or a plane normal that has no sense).

        Returns
        -------
        np.ndarray
            ``(m, 3)`` distinct unit vectors, read-only.
        """

        operators = self.point_group_operators
        unit = normalize_vector(np.asarray(vector, dtype=np.float64).reshape(3))
        candidates = np.einsum("oij,j->oi", operators, unit)
        if antipodal:
            candidates = np.concatenate([candidates, -candidates], axis=0)
        candidates = normalize_vectors(candidates)
        unique_vectors: dict[tuple[float, ...], np.ndarray] = {}
        for candidate in candidates:
            key = tuple(np.round(candidate, decimals=8) + 0.0)
            unique_vectors.setdefault(key, candidate)
        array = np.ascontiguousarray(np.stack(list(unique_vectors.values()), axis=0))
        array.setflags(write=False)
        return array

    def canonicalize_vector(self, vector: ArrayLike, *, antipodal: bool = False) -> np.ndarray:
        """The canonical representative of one direction's symmetry orbit.

        Deterministic: symmetry-equivalent directions always yield the same
        vector, so directions can be compared and grouped. This is a
        *representative*, chosen by a fixed ordering rule, and is not
        necessarily the one inside the fundamental sector — for that use
        :meth:`reduce_vector_to_fundamental_sector`.
        """

        candidates = self.equivalent_vectors(vector, antipodal=antipodal)
        return as_float_array(candidates[_canonical_vector_index(candidates)], shape=(3,))

    def canonicalize_vectors(
        self,
        vectors: ArrayLike | VectorSet,
        *,
        antipodal: bool = False,
    ) -> np.ndarray | VectorSet:
        """Canonical representatives for many directions at once.

        The batch form of :meth:`canonicalize_vector`. A ``VectorSet`` in gives
        a ``VectorSet`` out with its frame and provenance preserved.
        """

        reference_frame = None
        provenance = None
        if isinstance(vectors, VectorSet):
            if self.reference_frame is not None and vectors.reference_frame != self.reference_frame:
                raise ValueError(
                    "VectorSet.reference_frame must match SymmetrySpec.reference_frame."
                )
            normalized = normalize_vectors(vectors.values)
            reference_frame = vectors.reference_frame
            provenance = vectors.provenance
        else:
            normalized = normalize_vectors(vectors)
        canonicalized = [
            self.canonicalize_vector(vector, antipodal=antipodal) for vector in normalized
        ]
        array = np.stack(canonicalized, axis=0)
        array = np.ascontiguousarray(array)
        array.setflags(write=False)
        if reference_frame is not None:
            return VectorSet(
                values=array,
                reference_frame=reference_frame,
                provenance=provenance,
            )
        return array

    def fundamental_sector(self, *, antipodal: bool = True) -> FundamentalSector:
        """The fundamental sector of this symmetry on the unit sphere.

        Purpose
        -------
        The spherical region containing exactly one representative of every
        direction orbit — the standard stereographic triangle for cubic
        symmetry, and the domain an inverse pole figure is plotted in.

        Parameters
        ----------
        antipodal : bool
            Treat a direction and its reverse as equivalent (default), which
            halves the sector and matches how IPFs are conventionally drawn.

        Returns
        -------
        FundamentalSector
            Carrying the sector vertices and bounding-plane normals.
        """

        return FundamentalSector(
            point_group=self.point_group,
            proper_point_group=self.proper_point_group,
            antipodal=antipodal,
            vertices=self._sector_vertices(),
            edge_normals=self._sector_edge_normals(),
        )

    def vector_in_fundamental_sector(self, vector: ArrayLike, *, antipodal: bool = True) -> bool:
        """Whether a direction already lies in the fundamental sector.

        With ``antipodal=True`` (default) the direction is first folded onto the
        upper hemisphere, matching the convention of
        :meth:`fundamental_sector`.
        """

        candidate = normalize_vector(vector)
        normals = self._sector_edge_normals()
        inside = bool(np.all(normals @ candidate >= -_SECTOR_TOLERANCE))
        # The sector lies in the upper hemisphere of the canonical setting. A
        # direction and its reverse are tested alike, with the same tolerance
        # the reduction uses, rather than folded by the exact sign of the
        # component along the pole: a direction on the equator would otherwise
        # be refused although the reduction returned it.
        if antipodal and not inside:
            inside = bool(np.all(normals @ -candidate >= -_SECTOR_TOLERANCE))
        return inside

    def _sector_vertices(self) -> np.ndarray:
        vertices = np.asarray(_sector_vertices_for_group(self.proper_point_group))
        if self.setting_rotation is None or vertices.shape[0] == 0:
            return np.asarray(vertices, dtype=np.float64)
        return np.asarray(vertices @ self.setting.T, dtype=np.float64)

    def _sector_edge_normals(self) -> np.ndarray:
        normals = np.asarray(_sector_edge_normals_for_group(self.proper_point_group))
        if self.setting_rotation is None:
            return np.asarray(normals, dtype=np.float64)
        return np.asarray(normals @ self.setting.T, dtype=np.float64)

    def reduce_vector_to_fundamental_sector(
        self,
        vector: ArrayLike,
        *,
        antipodal: bool = True,
    ) -> np.ndarray:
        """The representative of a direction inside the fundamental sector.

        Purpose
        -------
        The reduction behind inverse pole figures and IPF colouring: fold a
        direction into the standard triangle so that symmetry-equivalent
        directions land on the same point.

        Parameters
        ----------
        vector : ArrayLike
            A single direction; normalized internally.
        antipodal : bool
            Treat a direction and its reverse as equivalent (default).

        Returns
        -------
        np.ndarray
            The unit representative. When no orbit member satisfies the sector
            test exactly — possible for a direction lying on a sector boundary
            within numerical tolerance — the canonical representative is
            returned instead, so the function always yields a usable direction.
        """

        normalized = normalize_vector(vector).reshape(1, 3)
        reduced = _reduce_normalized_vectors_to_sector(
            normalized,
            self.operators,
            self._sector_edge_normals(),
            antipodal=antipodal,
        )
        return as_float_array(reduced[0], shape=(3,))

    def reduce_vectors_to_fundamental_sector(
        self,
        vectors: ArrayLike | VectorSet,
        *,
        antipodal: bool = True,
    ) -> np.ndarray | VectorSet:
        """Fundamental-sector representatives for many directions at once.

        The batch form of :meth:`reduce_vector_to_fundamental_sector`, and the
        call behind every inverse pole figure computed from a full EBSD map. A
        ``VectorSet`` in gives a ``VectorSet`` out with frame and provenance
        preserved.
        """

        reference_frame = None
        provenance = None
        if isinstance(vectors, VectorSet):
            if self.reference_frame is not None and vectors.reference_frame != self.reference_frame:
                raise ValueError(
                    "VectorSet.reference_frame must match SymmetrySpec.reference_frame."
                )
            normalized = normalize_vectors(vectors.values)
            reference_frame = vectors.reference_frame
            provenance = vectors.provenance
        else:
            normalized = normalize_vectors(vectors)
        reduced = _reduce_normalized_vectors_to_sector(
            np.asarray(normalized, dtype=np.float64).reshape(-1, 3),
            self.operators,
            self._sector_edge_normals(),
            antipodal=antipodal,
        )
        array = np.ascontiguousarray(reduced)
        array.setflags(write=False)
        if reference_frame is not None:
            return VectorSet(
                values=array,
                reference_frame=reference_frame,
                provenance=provenance,
            )
        return array


@dataclass(frozen=True, slots=True)
class FundamentalSector:
    """The spherical region holding one representative of each direction orbit.

    Purpose
    -------
    The standard stereographic triangle, generalized to any point group. It
    is the domain an inverse pole figure is drawn in and the region IPF
    colouring maps over.

    Attributes
    ----------
    point_group, proper_point_group : str
        The group and its rotation subgroup.
    antipodal : bool
        Whether ``+v`` and ``-v`` are treated as equivalent, which halves the
        sector.
    vertices : np.ndarray
        Corner directions of the sector.
    edge_normals : np.ndarray
        Inward normals of the bounding planes, used by :meth:`contains`. An
        empty set means triclinic symmetry, where the whole sphere is the
        sector.
    """

    point_group: str
    proper_point_group: str
    antipodal: bool
    vertices: np.ndarray
    edge_normals: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))

    def __post_init__(self) -> None:
        vertices = as_float_array(self.vertices, shape=(None, 3))
        if vertices.shape[0] > 0:
            vertices = normalize_vectors(vertices)
        edge_normals = as_float_array(self.edge_normals, shape=(None, 3))
        if edge_normals.shape[0] > 0:
            edge_normals = normalize_vectors(edge_normals)
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "edge_normals", edge_normals)

    def contains(self, vectors: ArrayLike, *, atol: float = _SECTOR_TOLERANCE) -> np.ndarray:
        """Whether each vector lies inside the sector.

        Tests every vector against the sector's bounding-plane normals with a
        tolerance, so directions on a boundary are accepted rather than
        rejected by floating-point noise. Accepts a single ``(3,)`` vector or an
        ``(n, 3)`` array and returns a scalar or ``(n,)`` boolean accordingly. A
        sector with no bounding planes — triclinic symmetry — contains
        everything.
        """

        array = np.asarray(vectors, dtype=np.float64)
        squeeze = array.ndim == 1
        rows = np.atleast_2d(array)
        if rows.shape[-1] != 3:
            raise ValueError("Input vectors must end with dimension 3.")
        if self.edge_normals.shape[0] == 0:
            mask = np.ones(rows.shape[0], dtype=bool)
        else:
            mask = np.all(rows @ self.edge_normals.T >= -atol, axis=1)
        if squeeze:
            return np.asarray(mask[0])
        mask = np.ascontiguousarray(mask)
        mask.setflags(write=False)
        return mask

    def center(self) -> np.ndarray:
        """A representative interior direction of the sector.

        The normalized vertex centroid for a genuine polygonal sector, falling
        back to the centroid of the boundary trace for degenerate sectors and to
        ``[0, 0, 1]`` when there are no vertices at all. Used to place labels
        and to seed searches inside the sector.
        """

        if self.vertices.shape[0] == 0:
            return as_float_array([0.0, 0.0, 1.0], shape=(3,))
        if self.vertices.shape[0] >= 3:
            return normalize_vector(self.vertices.sum(axis=0))
        trace = self.boundary_trace()
        return normalize_vector(trace.sum(axis=0))

    def boundary_trace(self, *, samples_per_edge: int = 64) -> np.ndarray:
        """A polyline tracing the sector boundary on the unit sphere.

        Purpose
        -------
        The outline drawn around a standard stereographic triangle. Sampling
        along great-circle edges rather than joining vertices with straight
        lines is what makes the drawn boundary follow the actual spherical
        geometry.

        Parameters
        ----------
        samples_per_edge : int
            Points per edge; at least two. Higher values give a smoother curve.

        Returns
        -------
        np.ndarray
            ``(m, 3)`` unit vectors along the boundary. For triclinic symmetry,
            where there is no bounded sector, the equator is returned.
        """

        if samples_per_edge < 2:
            raise ValueError("boundary_trace requires at least two samples per edge.")
        if self.vertices.shape[0] == 0:
            angles = np.linspace(0.0, 2.0 * np.pi, 4 * samples_per_edge)
            trace = np.column_stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)])
            return as_float_array(np.ascontiguousarray(trace), shape=(None, 3))
        if self.edge_normals.shape[0] != self.vertices.shape[0]:
            raise ValueError(
                "boundary_trace requires one edge normal per vertex of the sector loop."
            )
        segments: list[np.ndarray] = []
        vertex_count = self.vertices.shape[0]
        for index in range(vertex_count):
            start = self.vertices[index]
            end = self.vertices[(index + 1) % vertex_count]
            normal = self.edge_normals[index]
            tangent = np.cross(normal, start)
            tangent_norm = float(np.linalg.norm(tangent))
            if np.isclose(tangent_norm, 0.0):
                raise ValueError("Sector edge normal must be perpendicular to its starting vertex.")
            tangent = tangent / tangent_norm
            sweep = float(np.mod(np.arctan2(float(tangent @ end), float(start @ end)), 2.0 * np.pi))
            angles = np.linspace(0.0, sweep, samples_per_edge, endpoint=False)
            segments.append(np.outer(np.cos(angles), start) + np.outer(np.sin(angles), tangent))
        segments.append(self.vertices[:1])
        trace = np.concatenate(segments, axis=0)
        return as_float_array(np.ascontiguousarray(trace), shape=(None, 3))
