"""Zone-axis, stage and rotation geometry shared by the TEM operations.

Private part of :mod:`pytex.app.services.tem`, which imports it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from pytex.app.services.calculator import (
    direction_label,
    family_label,
    plane_label,
)
from pytex.core.sphere import project_directions


def _primitive_directions(max_index: int) -> np.ndarray:
    """Every ``[uvw]`` up to ``max_index``, reduced and deduplicated by sense.

    A stereogram plots directions, not integer triples: ``[112]`` and ``[224]``
    are the same pole, and ``[uvw]`` and ``[u v w]`` reversed project to the
    same point once the hemisphere is folded. Reducing by the greatest common
    divisor and keeping one of each antipodal pair leaves exactly one entry per
    plotted pole, each carrying the lowest indices that name it.
    """

    values = np.arange(-max_index, max_index + 1, dtype=np.int64)
    grid = np.stack(np.meshgrid(values, values, values, indexing="ij"), axis=-1)
    uvw = grid.reshape(-1, 3)
    uvw = uvw[np.any(uvw != 0, axis=1)]
    divisor = np.gcd(np.gcd(np.abs(uvw[:, 0]), np.abs(uvw[:, 1])), np.abs(uvw[:, 2]))
    uvw = uvw // divisor[:, None]
    # One of each antipodal pair: keep the member whose first non-zero index is
    # positive, which is the form a stereogram is conventionally labelled with.
    leading = uvw[np.arange(uvw.shape[0]), np.argmax(uvw != 0, axis=1)]
    uvw = np.where(leading[:, None] < 0, -uvw, uvw)
    return np.unique(uvw, axis=0)


def _stage_angles_for_holder(holder: np.ndarray) -> tuple[float, float]:
    """The stage reading that brings a holder-frame direction onto the beam.

    The principal branch of :func:`pytex.tem.navigation.solve_tilts_for_direction`,
    inlined for a single direction so the stereogram can label thousands of poles
    without constructing a solution object for each. Pinned against that function
    in ``tests/unit/test_app_tem_stereogram.py``.
    """

    x, y, z = (float(value) for value in holder)
    rho = math.hypot(x, z)
    if rho < 1e-9:
        return (90.0 if y > 0.0 else -90.0, 0.0)
    return (math.degrees(math.atan2(y, rho)), math.degrees(math.atan2(-x, z)))


def _slerp_points(start: np.ndarray, end: np.ndarray, count: int) -> np.ndarray:
    """Great-circle interpolation between two unit vectors, endpoints included."""

    dot = float(np.clip(np.dot(start, end), -1.0, 1.0))
    omega = math.acos(dot)
    fractions = np.linspace(0.0, 1.0, count)
    if omega < 1e-9:
        return np.tile(start, (count, 1))
    sin_omega = math.sin(omega)
    first = np.sin((1.0 - fractions) * omega) / sin_omega
    second = np.sin(fractions * omega) / sin_omega
    return np.asarray(first[:, None] * start[None, :] + second[:, None] * end[None, :])


def _beam_direction(alpha_deg: Any, beta_deg: Any) -> np.ndarray:
    """The ideal-stage beam direction in holder coordinates."""

    from pytex.tem.stage import beam_direction_holder

    return np.asarray(beam_direction_holder(alpha_deg, beta_deg), dtype=np.float64)


def _waypoint_geometry(
    direction: Any,
    direct: np.ndarray,
    crystal_to_holder: np.ndarray,
    envelope: Any,
    position: Any,
) -> dict[str, Any]:
    """Projected position and stage reading for one routing waypoint."""

    cartesian = np.asarray(direction.coordinates, dtype=np.float64) @ direct.T
    cartesian = cartesian / (np.linalg.norm(cartesian) or 1.0)
    holder = crystal_to_holder @ cartesian
    if float(holder[2]) < 0.0:
        holder = -holder
    projected = project_directions(holder, method="stereographic")[0]
    alpha_deg, beta_deg = _stage_angles_for_holder(holder)
    return {
        "x": float(projected[0]),
        "y": float(projected[1]),
        "alpha_deg": alpha_deg,
        "beta_deg": beta_deg,
        "delta_alpha_deg": alpha_deg - position.alpha_deg,
        "delta_beta_deg": beta_deg - position.beta_deg,
        "reachable": bool(envelope.contains(alpha_deg, beta_deg)),
    }


def _member_label(solution: Any, requested: Sequence[int], spec: Any) -> tuple[str, list[int]]:
    """How to name the orbit member a tilt solution places on the beam.

    ``TiltSolution.orbit_member_indices`` is ``None`` whenever the member does
    not rationalize to a low-index triple within the navigation module's bound,
    which happens routinely for a high-index hexagonal family: the member is a
    perfectly good lattice direction, it simply has no tidy integer form at that
    bound. Reading it as an integer array in that case raised, so asking the
    planner for a target such as [4 3̄ 1] in zirconium returned a 500 rather than
    a plan — and the plan itself was fine; only its label was missing.

    Falling back to the *family* form is the honest answer. The move is to some
    member of that family; every number in the row — the tilts, the travel, the
    margin — belongs to the member the planner chose, and only the name of that
    member is unavailable.
    """

    indices = getattr(solution, "orbit_member_indices", None)
    if indices is not None:
        member = [int(value) for value in np.asarray(indices, dtype=int).reshape(-1)]
        return direction_label(tuple(member), spec=spec), member
    requested_indices = [int(value) for value in requested]
    return (
        family_label(tuple(requested_indices), spec=spec, family="direction"),
        requested_indices,
    )


def _picking_scale(request: Mapping[str, Any]) -> float:
    """Picking units per inverse angstrom, for the calibration in ``request``.

    The inverse of what :meth:`PatternCalibration.to_reciprocal_angstrom` does.
    Kept as one function because a calculated pattern drawn at a different scale
    from the measured one it is superimposed on would look like a disagreement
    the crystallography never had.
    """

    units = str(request["units"])
    if units == "reciprocal_angstrom":
        return 1.0
    if units == "px_scale":
        scale = float(request.get("reciprocal_per_px_angstrom") or 0.0)
        return 1.0 / scale if scale > 0.0 else 0.0
    camera_constant = float(request.get("camera_constant_mm_angstrom") or 0.0)
    if camera_constant <= 0.0:
        return 0.0
    if units == "px":
        pixel_size = float(request.get("pixel_size_mm") or 0.0)
        if pixel_size <= 0.0:
            return 0.0
        return camera_constant / pixel_size
    return camera_constant


def _calculated_overlay(
    spec: Any,
    solution: Any,
    *,
    request: Mapping[str, Any],
    centre: tuple[float, float],
    limit: int = 240,
) -> list[dict[str, Any]]:
    """Where this solution says every reflection of its zone should appear.

    Purpose
    -------
    Accepting an indexing is a judgement, and the honest way to make it is to
    look: draw the pattern the candidate *predicts* on top of the pattern that
    was *measured* and see whether the two coincide. A residual column can hide a
    systematic error that this makes obvious at a glance — a calculated pattern
    uniformly too large is a camera constant, one rotated is a roll, one with
    extra rows is the wrong phase.

    Every reflection of the zone is returned, not only the ones a spot was picked
    for. The unmatched predictions are the informative part: they are where a
    user should look for the spots they have not picked yet, and their absence
    from the plate is evidence against the candidate.

    Notes
    -----
    Positions come from the solution's own orientation, through the same
    projection the indexer used, and are converted to picking coordinates by the
    inverse of the supplied calibration — so the overlay is in the coordinates
    the user clicks in and needs no separate scale.
    """

    from pytex.diffraction.solving import _allowed_reflections

    scale = _picking_scale(request)
    if scale <= 0.0:
        return []
    phase = spec.to_phase()
    hkl, g_crystal = _allowed_reflections(phase, int(request["max_index"]))
    rotation = np.asarray(solution.orientation.as_matrix(), dtype=float)
    projected = g_crystal @ rotation.T
    in_plane = np.linalg.norm(projected[:, :2], axis=1)
    # The zone tolerance is relative to the pattern's own reach, so a plate
    # recorded at a long camera length does not admit reflections a short one
    # would reject.
    reach = float(in_plane.max()) if in_plane.size else 0.0
    on_zone = np.abs(projected[:, 2]) <= max(1e-3 * reach, 1e-9)
    visible = on_zone & (in_plane > 0.0)
    order = np.argsort(np.where(visible, in_plane, np.inf))[: int(limit)]
    overlay: list[dict[str, Any]] = []
    for index in order:
        if not bool(visible[index]):
            continue
        indices = tuple(int(value) for value in hkl[index])
        magnitude = float(in_plane[index])
        overlay.append(
            {
                "hkl": list(indices),
                "label": plane_label(indices, spec=spec),
                "x": float(centre[0] + projected[index, 0] * scale),
                "y": float(centre[1] + projected[index, 1] * scale),
                "g": magnitude,
                "d": 1.0 / magnitude,
            }
        )
    return overlay


def _symmetry_angle_deg(phase: Any, first: Any, second: Any) -> float:
    """Smallest angle between two lattice directions, over the symmetry orbit.

    Purpose
    -------
    Comparing an indexed zone axis with an expected one is not a comparison of
    index triples. A bcc [110] pattern is indistinguishable from a [101] one —
    the crystal symmetry maps one onto the other — so the honest question is how
    far apart the two directions are once every symmetry-equivalent version of
    the first has been tried. That is what this returns.

    Parameters
    ----------
    phase : Phase
    first, second : array_like
        Direction indices in the phase's three-index basis.

    Returns
    -------
    float
        Degrees, in ``[0, 90]``. Zero when the two are the same direction up to
        symmetry and sense.
    """

    direct = np.asarray(phase.lattice.direct_basis().matrix, dtype=float)
    operators = np.asarray(phase.symmetry.operators, dtype=float)
    left = direct @ np.asarray(first, dtype=float)
    left = left / float(np.linalg.norm(left))
    right = direct @ np.asarray(second, dtype=float)
    right = right / float(np.linalg.norm(right))
    cosines = np.abs(np.einsum("nij,j->ni", operators, left) @ right)
    return float(math.degrees(math.acos(float(np.clip(cosines.max(), -1.0, 1.0)))))


def _orientation_with_axis_on_beam(
    phase: Any, axis: Any, position: Any, *, roll_deg: float = 0.0
) -> Any:
    """Place the crystal with ``axis`` along the beam, rolled by ``roll_deg``.

    Purpose
    -------
    Tilt planning needs a crystal-to-holder orientation, and one indexed pattern
    supplies less than that. It fixes which axis is along the beam and leaves the
    rotation *about* the beam undetermined, because every roll produces the same
    spot positions. The caller supplies the roll — from a second pattern, from a
    Kikuchi pattern, or as an assumption — and this places the crystal
    accordingly.

    What depends on the roll, and what does not, is worth being precise about.
    Which symmetry-equivalent member of a target family is nearest, and how far
    the crystal must turn to reach it, depend only on angles between crystal
    directions and are therefore roll-independent. How that turn divides between
    the holder's alpha and beta is not, and neither, consequently, is whether the
    holder can make the move.

    Parameters
    ----------
    phase : Phase
    axis : ZoneAxis
        The axis to place along the beam.
    position : StagePosition
        Where the stage reads, which fixes the beam direction in the holder.
    roll_deg : float
        Rotation about the beam, positive anticlockwise looking along it.

    Returns
    -------
    Orientation
        Crystal-to-holder, in the holder frame the navigation code expects.
    """

    from pytex.core.orientation import Orientation
    from pytex.tem.reconstruction import HOLDER_FRAME
    from pytex.tem.stage import beam_direction_holder

    forward = np.asarray(axis.unit_vector, dtype=float)
    forward = forward / (np.linalg.norm(forward) or 1.0)
    beam = np.asarray(
        beam_direction_holder(position.alpha_deg, position.beta_deg), dtype=float
    ).reshape(3)
    beam = beam / (np.linalg.norm(beam) or 1.0)
    matrix = _rotation_between(forward, beam)
    if roll_deg:
        matrix = _rotation_about(beam, math.radians(roll_deg)) @ matrix
    return Orientation.from_matrix(
        matrix,
        crystal_frame=phase.crystal_frame,
        specimen_frame=HOLDER_FRAME,
        symmetry=phase.symmetry,
        phase=phase,
    )


def _rotation_about(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rodrigues rotation of ``angle_rad`` about a unit ``axis``."""

    unit = np.asarray(axis, dtype=float)
    unit = unit / (np.linalg.norm(unit) or 1.0)
    cross_matrix = np.array(
        [
            [0.0, -unit[2], unit[1]],
            [unit[2], 0.0, -unit[0]],
            [-unit[1], unit[0], 0.0],
        ]
    )
    rotation = (
        np.eye(3)
        + math.sin(angle_rad) * cross_matrix
        + (1.0 - math.cos(angle_rad)) * (cross_matrix @ cross_matrix)
    )
    return np.asarray(rotation, dtype=float)


def _rotation_between(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The minimal rotation carrying one unit vector onto another.

    Rodrigues' formula on the cross product, with the antiparallel case handled
    separately because there the axis is undetermined and any perpendicular will
    do.
    """

    axis = np.cross(source, target)
    norm = float(np.linalg.norm(axis))
    cosine = float(np.clip(np.dot(source, target), -1.0, 1.0))
    if norm < 1e-12:
        if cosine > 0.0:
            return np.eye(3)
        # Antiparallel: a half turn about any perpendicular axis.
        perpendicular = np.cross(source, np.array([1.0, 0.0, 0.0]))
        if float(np.linalg.norm(perpendicular)) < 1e-9:
            perpendicular = np.cross(source, np.array([0.0, 1.0, 0.0]))
        perpendicular = perpendicular / float(np.linalg.norm(perpendicular))
        return 2.0 * np.outer(perpendicular, perpendicular) - np.eye(3)
    axis = axis / norm
    angle = math.atan2(norm, cosine)
    cross_matrix = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    rotation = (
        np.eye(3)
        + math.sin(angle) * cross_matrix
        + (1.0 - math.cos(angle)) * (cross_matrix @ cross_matrix)
    )
    return np.asarray(rotation, dtype=float)
