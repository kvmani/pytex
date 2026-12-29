"""Conversions between PyTex phases, planes and directions and orix ``Phase`` and ``Miller``."""

from __future__ import annotations

from typing import Any

import numpy as np

from pytex.core import (
    MillerDirection,
    MillerDirectionSet,
    MillerPlane,
    MillerPlaneSet,
    Phase,
    direction_uvtw_to_uvw_array,
    plane_hkil_to_hkl_array,
)


def _orix_types() -> tuple[Any, Any]:
    """The orix types this adapter converts to and from.

    Required, not optional; imported at call time only to keep orix's stack off
    the `pytex.adapters` import path. See `pytex.adapters.orix`.
    """

    from orix.crystal_map import Phase as OrixPhase
    from orix.vector import Miller as OrixMiller

    return OrixPhase, OrixMiller


def _shape_rows(values: Any, *, columns: int, name: str) -> tuple[np.ndarray, bool]:
    array = np.asarray(values)
    if array.size == 0:
        raise ValueError(f"{name} must expose {columns}-index coordinates.")
    if array.ndim == 1:
        if array.shape[0] != columns:
            raise ValueError(f"{name} must expose shape ({columns},) or (n, {columns}).")
        return np.ascontiguousarray(array[None, :]), True
    if array.ndim != 2 or array.shape[1] != columns:
        raise ValueError(f"{name} must expose shape ({columns},) or (n, {columns}).")
    return np.ascontiguousarray(array), int(array.shape[0]) == 1


def _rounded_int_rows(values: Any, *, columns: int, name: str) -> tuple[np.ndarray, bool]:
    rows, scalar = _shape_rows(values, columns=columns, name=name)
    rounded = np.rint(rows).astype(np.int64)
    if not np.allclose(rows, rounded, atol=1e-8, rtol=0.0):
        raise ValueError(f"{name} must expose integer Miller indices.")
    return rounded, scalar


def to_orix_phase(pytex_phase: Phase) -> Any:
    """Export the symmetry and six cell parameters used for Miller geometry."""

    from diffpy.structure import Lattice, Structure
    from orix.quaternion.symmetry import get_point_group

    from pytex.adapters.orix import _ORIX_OPERATOR_TOLERANCE, _orix_operations, to_orix_symmetry
    from pytex.core.symmetry import _same_operator_set

    orix_phase_cls, _ = _orix_types()
    cell = pytex_phase.lattice
    lattice = Lattice(cell.a, cell.b, cell.c, cell.alpha_deg, cell.beta_deg, cell.gamma_deg)
    point_group = to_orix_symmetry(pytex_phase.symmetry)
    # orix derives the point group of a Phase from its space-group number, in
    # the canonical setting of that number (P2_1/c gives c-unique 2/m). The
    # space group is handed over only when that is the phase's own group;
    # otherwise orix would silently put the symmetry elements on other axes.
    space_group = pytex_phase.space_group_number
    if space_group is not None and not _same_operator_set(
        _orix_operations(get_point_group(int(space_group), proper=False)),
        _orix_operations(point_group),
        _ORIX_OPERATOR_TOLERANCE,
    ):
        space_group = None
    return orix_phase_cls(
        name=pytex_phase.name,
        structure=Structure(lattice=lattice),
        point_group=point_group,
        space_group=space_group,
    )


def to_orix_miller_plane(planes: MillerPlane | MillerPlaneSet) -> Any:
    """Convert PyTex Miller planes to an orix ``Miller`` object.

    Accepts a single plane or a plane set.
    """

    _, orix_miller_cls = _orix_types()
    if isinstance(planes, MillerPlane):
        return orix_miller_cls(hkl=planes.indices, phase=to_orix_phase(planes.phase))
    return orix_miller_cls(hkl=planes.indices, phase=to_orix_phase(planes.phase))


def to_orix_miller_direction(directions: MillerDirection | MillerDirectionSet) -> Any:
    """Convert PyTex Miller directions to an orix ``Miller`` object.

    Accepts a single direction or a direction set.
    """

    _, orix_miller_cls = _orix_types()
    if isinstance(directions, MillerDirection):
        return orix_miller_cls(uvw=directions.indices, phase=to_orix_phase(directions.phase))
    return orix_miller_cls(uvw=directions.indices, phase=to_orix_phase(directions.phase))


def from_orix_miller(
    miller: Any,
    *,
    phase: Phase,
) -> MillerPlane | MillerPlaneSet | MillerDirection | MillerDirectionSet:
    """Convert an orix ``Miller`` object to the matching PyTex index type.

    Returns a plane or direction type according to the orix object's own
    coordinate kind, so reciprocal-basis and direct-basis data do not get
    crossed.
    """

    preferred = getattr(miller, "coordinate_format", None)
    attribute_order: tuple[tuple[str, str], ...]
    if isinstance(preferred, str) and preferred in {"hkl", "hkil", "uvw", "UVTW"}:
        kind = "plane" if preferred in {"hkl", "hkil"} else "direction"
        attribute_order = ((preferred, kind),)
    else:
        attribute_order = (
            ("hkl", "plane"),
            ("hkil", "plane"),
            ("uvw", "direction"),
            ("UVTW", "direction"),
        )
    for attribute, kind in attribute_order:
        raw = getattr(miller, attribute, None)
        if raw is None:
            continue
        columns = 4 if attribute in {"hkil", "UVTW"} else 3
        rows, scalar = _rounded_int_rows(raw, columns=columns, name=f"orix Miller.{attribute}")
        if kind == "plane":
            indices = plane_hkil_to_hkl_array(rows) if attribute == "hkil" else rows
            if scalar:
                return MillerPlane(indices=indices[0], phase=phase)
            return MillerPlaneSet(indices=indices, phase=phase)
        indices = direction_uvtw_to_uvw_array(rows) if attribute == "UVTW" else rows
        if scalar:
            return MillerDirection(indices=indices[0], phase=phase)
        return MillerDirectionSet(indices=indices, phase=phase)
    raise ValueError("Expected an orix Miller object exposing hkl, hkil, uvw, or UVTW data.")


__all__ = [
    "from_orix_miller",
    "to_orix_miller_direction",
    "to_orix_miller_phase",
    "to_orix_miller_plane",
    "to_orix_phase",
]


to_orix_miller_phase = to_orix_phase
