"""Contracts for symmetry, lattices, phases, and Miller and Miller-Bravais indices.

Private part of :mod:`pytex.contracts`, which re-exports its public names.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pytex._contract_frames import (
    _as_float_list,
    _as_int_list,
    _base_payload,
    _deserialize_provenance,
    _deserialize_reference_frame,
    _require_schema,
    _serialize_provenance,
    _serialize_reference_frame,
)
from pytex.core import (
    AtomicSite,
    Basis,
    BasisKind,
    CrystalDirection,
    CrystalPlane,
    Lattice,
    MillerBravaisDirection,
    MillerBravaisPlane,
    MillerDirection,
    MillerDirectionSet,
    MillerIndex,
    MillerPlane,
    MillerPlaneSet,
    Phase,
    ReciprocalLatticeVector,
    SpaceGroupSpec,
    SymmetrySpec,
    UnitCell,
    ZoneAxis,
)


def _serialize_symmetry(symmetry: SymmetrySpec) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.symmetry_spec"),
        "name": symmetry.name,
        "point_group": symmetry.point_group,
        "specimen_symmetry": symmetry.specimen_symmetry,
        "reference_frame": None
        if symmetry.reference_frame is None
        else _serialize_reference_frame(symmetry.reference_frame),
        "operators": _as_float_list(symmetry.operators),
        "setting_rotation": None
        if symmetry.setting_rotation is None
        else _as_float_list(symmetry.setting_rotation),
        "provenance": _serialize_provenance(symmetry.provenance),
    }


def _deserialize_symmetry(payload: dict[str, Any]) -> SymmetrySpec:
    _require_schema(payload, "pytex.core.symmetry_spec")
    point_group = payload["point_group"]
    operators = np.asarray(payload["operators"], dtype=np.float64)
    setting = payload.get("setting_rotation")
    if "setting_rotation" not in payload:
        # A legacy named setting is recoverable if its stored rotations agree.
        # A general setting cannot be inferred from the proper subgroup alone.
        try:
            named = SymmetrySpec.from_point_group(point_group)
        except ValueError:
            pass  # Discretized specimen symmetries need no crystallographic setting.
        else:
            if (
                named.setting_rotation is not None
                and operators.shape == named.operators.shape
                and np.allclose(operators, named.operators, rtol=0.0, atol=1e-8)
            ):
                setting = named.setting_rotation
    return SymmetrySpec(
        name=payload["name"],
        point_group=point_group,
        operators=operators,
        specimen_symmetry=payload.get("specimen_symmetry"),
        reference_frame=None
        if payload.get("reference_frame") is None
        else _deserialize_reference_frame(payload["reference_frame"]),
        provenance=_deserialize_provenance(payload.get("provenance")),
        setting_rotation=None if setting is None else np.asarray(setting, dtype=np.float64),
    )


def _serialize_space_group(space_group: SpaceGroupSpec) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.space_group_spec"),
        "symbol": space_group.symbol,
        "number": space_group.number,
        "reference_frame": _serialize_reference_frame(space_group.reference_frame),
        "setting": space_group.setting,
        "crystal_system": space_group.crystal_system,
        "provenance": _serialize_provenance(space_group.provenance),
    }


def _deserialize_space_group(payload: dict[str, Any]) -> SpaceGroupSpec:
    _require_schema(payload, "pytex.core.space_group_spec")
    return SpaceGroupSpec(
        symbol=payload["symbol"],
        number=int(payload["number"]),
        reference_frame=_deserialize_reference_frame(payload["reference_frame"]),
        setting=payload.get("setting"),
        crystal_system=payload.get("crystal_system"),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_basis(basis: Basis) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.basis"),
        "frame": _serialize_reference_frame(basis.frame),
        "kind": basis.kind.value,
        "matrix": _as_float_list(basis.matrix),
        "unit": basis.unit,
    }


def _deserialize_basis(payload: dict[str, Any]) -> Basis:
    _require_schema(payload, "pytex.core.basis")
    return Basis(
        frame=_deserialize_reference_frame(payload["frame"]),
        kind=BasisKind(payload["kind"]),
        matrix=np.asarray(payload["matrix"], dtype=np.float64),
        unit=payload.get("unit", "angstrom"),
    )


def _serialize_lattice(lattice: Lattice) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.lattice"),
        "a": lattice.a,
        "b": lattice.b,
        "c": lattice.c,
        "alpha_deg": lattice.alpha_deg,
        "beta_deg": lattice.beta_deg,
        "gamma_deg": lattice.gamma_deg,
        "crystal_frame": _serialize_reference_frame(lattice.crystal_frame),
        "provenance": _serialize_provenance(lattice.provenance),
    }


def _deserialize_lattice(payload: dict[str, Any]) -> Lattice:
    _require_schema(payload, "pytex.core.lattice")
    return Lattice(
        a=float(payload["a"]),
        b=float(payload["b"]),
        c=float(payload["c"]),
        alpha_deg=float(payload["alpha_deg"]),
        beta_deg=float(payload["beta_deg"]),
        gamma_deg=float(payload["gamma_deg"]),
        crystal_frame=_deserialize_reference_frame(payload["crystal_frame"]),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_atomic_site(site: AtomicSite) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.atomic_site"),
        "label": site.label,
        "species": site.species,
        "fractional_coordinates": _as_float_list(site.fractional_coordinates),
        "occupancy": site.occupancy,
        "b_iso": site.b_iso,
    }


def _deserialize_atomic_site(payload: dict[str, Any]) -> AtomicSite:
    _require_schema(payload, "pytex.core.atomic_site")
    return AtomicSite(
        label=payload["label"],
        species=payload["species"],
        fractional_coordinates=np.asarray(payload["fractional_coordinates"], dtype=np.float64),
        occupancy=float(payload.get("occupancy", 1.0)),
        b_iso=payload.get("b_iso"),
    )


def _serialize_unit_cell(cell: UnitCell) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.unit_cell"),
        "lattice": _serialize_lattice(cell.lattice),
        "sites": [_serialize_atomic_site(site) for site in cell.sites],
        "provenance": _serialize_provenance(cell.provenance),
    }


def _deserialize_unit_cell(payload: dict[str, Any]) -> UnitCell:
    _require_schema(payload, "pytex.core.unit_cell")
    return UnitCell(
        lattice=_deserialize_lattice(payload["lattice"]),
        sites=tuple(
            _deserialize_atomic_site(site_payload) for site_payload in payload.get("sites", [])
        ),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_phase(phase: Phase) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.phase"),
        "name": phase.name,
        "lattice": _serialize_lattice(phase.lattice),
        "symmetry": _serialize_symmetry(phase.symmetry),
        "crystal_frame": _serialize_reference_frame(phase.crystal_frame),
        "unit_cell": None if phase.unit_cell is None else _serialize_unit_cell(phase.unit_cell),
        "space_group": None
        if phase.space_group is None
        else _serialize_space_group(phase.space_group),
        "space_group_symbol": phase.space_group_symbol,
        "space_group_number": phase.space_group_number,
        "chemical_formula": phase.chemical_formula,
        "aliases": list(phase.aliases),
        "provenance": _serialize_provenance(phase.provenance),
    }


def _deserialize_phase(payload: dict[str, Any]) -> Phase:
    _require_schema(payload, "pytex.core.phase")
    return Phase(
        name=payload["name"],
        lattice=_deserialize_lattice(payload["lattice"]),
        symmetry=_deserialize_symmetry(payload["symmetry"]),
        crystal_frame=_deserialize_reference_frame(payload["crystal_frame"]),
        unit_cell=None
        if payload.get("unit_cell") is None
        else _deserialize_unit_cell(payload["unit_cell"]),
        space_group=None
        if payload.get("space_group") is None
        else _deserialize_space_group(payload["space_group"]),
        space_group_symbol=payload.get("space_group_symbol"),
        space_group_number=payload.get("space_group_number"),
        chemical_formula=payload.get("chemical_formula"),
        aliases=tuple(payload.get("aliases", [])),
        provenance=_deserialize_provenance(payload.get("provenance")),
    )


def _serialize_miller_index(index: MillerIndex) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.miller_index"),
        "indices": _as_int_list(index.indices),
        "phase": _serialize_phase(index.phase),
        "basis_kind": index.basis_kind.value,
    }


def _deserialize_miller_index(payload: dict[str, Any]) -> MillerIndex:
    _require_schema(payload, "pytex.core.miller_index")
    return MillerIndex(
        indices=np.asarray(payload["indices"], dtype=np.int64),
        phase=_deserialize_phase(payload["phase"]),
        basis_kind=BasisKind(payload.get("basis_kind", "reciprocal")),
    )


def _serialize_crystal_direction(direction: CrystalDirection) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.crystal_direction"),
        "coordinates": _as_float_list(direction.coordinates),
        "phase": _serialize_phase(direction.phase),
    }


def _deserialize_crystal_direction(payload: dict[str, Any]) -> CrystalDirection:
    _require_schema(payload, "pytex.core.crystal_direction")
    return CrystalDirection(
        coordinates=np.asarray(payload["coordinates"], dtype=np.float64),
        phase=_deserialize_phase(payload["phase"]),
    )


def _serialize_crystal_plane(plane: CrystalPlane) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.crystal_plane"),
        "miller": _serialize_miller_index(plane.miller),
        "phase": _serialize_phase(plane.phase),
    }


def _deserialize_crystal_plane(payload: dict[str, Any]) -> CrystalPlane:
    _require_schema(payload, "pytex.core.crystal_plane")
    miller = _deserialize_miller_index(payload["miller"])
    phase = miller.phase
    if payload.get("phase") is not None:
        phase_payload = payload["phase"]
        if phase_payload != payload["miller"]["phase"]:
            phase = _deserialize_phase(phase_payload)
    return CrystalPlane(miller=miller, phase=phase)


def _serialize_reciprocal_vector(vector: ReciprocalLatticeVector) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.reciprocal_lattice_vector"),
        "coordinates": _as_float_list(vector.coordinates),
        "phase": _serialize_phase(vector.phase),
    }


def _deserialize_reciprocal_vector(payload: dict[str, Any]) -> ReciprocalLatticeVector:
    _require_schema(payload, "pytex.core.reciprocal_lattice_vector")
    return ReciprocalLatticeVector(
        coordinates=np.asarray(payload["coordinates"], dtype=np.float64),
        phase=_deserialize_phase(payload["phase"]),
    )


def _serialize_zone_axis(axis: ZoneAxis) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.zone_axis"),
        "indices": _as_int_list(axis.indices),
        "phase": _serialize_phase(axis.phase),
    }


def _deserialize_zone_axis(payload: dict[str, Any]) -> ZoneAxis:
    _require_schema(payload, "pytex.core.zone_axis")
    return ZoneAxis(
        indices=np.asarray(payload["indices"], dtype=np.int64),
        phase=_deserialize_phase(payload["phase"]),
    )


def _serialize_miller_plane(plane: MillerPlane) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.miller_plane"),
        "indices": _as_int_list(plane.indices),
        "phase": _serialize_phase(plane.phase),
    }


def _deserialize_miller_plane(payload: dict[str, Any]) -> MillerPlane:
    _require_schema(payload, "pytex.core.miller_plane")
    return MillerPlane(
        indices=np.asarray(payload["indices"], dtype=np.int64),
        phase=_deserialize_phase(payload["phase"]),
    )


def _serialize_miller_direction(direction: MillerDirection) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.miller_direction"),
        "indices": _as_int_list(direction.indices),
        "phase": _serialize_phase(direction.phase),
    }


def _deserialize_miller_direction(payload: dict[str, Any]) -> MillerDirection:
    _require_schema(payload, "pytex.core.miller_direction")
    return MillerDirection(
        indices=np.asarray(payload["indices"], dtype=np.int64),
        phase=_deserialize_phase(payload["phase"]),
    )


def _serialize_miller_bravais_plane(plane: MillerBravaisPlane) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.miller_bravais_plane"),
        "indices": _as_int_list(plane.indices),
        "phase": _serialize_phase(plane.phase),
    }


def _deserialize_miller_bravais_plane(payload: dict[str, Any]) -> MillerBravaisPlane:
    _require_schema(payload, "pytex.core.miller_bravais_plane")
    return MillerBravaisPlane(
        indices=np.asarray(payload["indices"], dtype=np.int64),
        phase=_deserialize_phase(payload["phase"]),
    )


def _serialize_miller_bravais_direction(direction: MillerBravaisDirection) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.miller_bravais_direction"),
        "indices": _as_int_list(direction.indices),
        "phase": _serialize_phase(direction.phase),
    }


def _deserialize_miller_bravais_direction(payload: dict[str, Any]) -> MillerBravaisDirection:
    _require_schema(payload, "pytex.core.miller_bravais_direction")
    return MillerBravaisDirection(
        indices=np.asarray(payload["indices"], dtype=np.int64),
        phase=_deserialize_phase(payload["phase"]),
    )


def _serialize_miller_plane_set(planes: MillerPlaneSet) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.miller_plane_set"),
        "indices": _as_int_list(planes.indices),
        "phase": _serialize_phase(planes.phase),
    }


def _deserialize_miller_plane_set(payload: dict[str, Any]) -> MillerPlaneSet:
    _require_schema(payload, "pytex.core.miller_plane_set")
    return MillerPlaneSet(
        indices=np.asarray(payload["indices"], dtype=np.int64),
        phase=_deserialize_phase(payload["phase"]),
    )


def _serialize_miller_direction_set(directions: MillerDirectionSet) -> dict[str, Any]:
    return {
        **_base_payload("pytex.core.miller_direction_set"),
        "indices": _as_int_list(directions.indices),
        "phase": _serialize_phase(directions.phase),
    }


def _deserialize_miller_direction_set(payload: dict[str, Any]) -> MillerDirectionSet:
    _require_schema(payload, "pytex.core.miller_direction_set")
    return MillerDirectionSet(
        indices=np.asarray(payload["indices"], dtype=np.int64),
        phase=_deserialize_phase(payload["phase"]),
    )
