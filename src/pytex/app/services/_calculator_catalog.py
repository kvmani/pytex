"""The phase catalogue and a phase's summary.

Registers ``calc.catalog`` and ``calc.phase_summary``.
Private part of :mod:`pytex.app.services.calculator`, which imports it.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from pytex.app.phases import list_builtin_phases, phase_from_request
from pytex.app.registry import (
    REGISTRY,
)
from pytex.app.results import AppResult, Column, ResultTable
from pytex.app.services._calculator_labels import _CITATION_ITA, phase_parameter
from pytex.core.point_groups import PointGroup, all_point_group_symbols

# --------------------------------------------------------------------------
# Catalogue and phase summary
# --------------------------------------------------------------------------


@REGISTRY.operation(
    "calc.catalog",
    title="Phase catalogue",
    summary="Built-in phases and the 32 crystallographic point groups.",
    help_text=(
        "Everything the phase picker needs before a phase is chosen. Built-in phases carry "
        "literal, cited cell parameters and a full atomic basis, so they work with no optional "
        "dependency installed. Point groups are listed with their crystal system and the metric "
        "constraints that system imposes, which is what the phase editor validates against."
    ),
    returns="A table of built-in phases, plus the point-group list under `data.point_groups`.",
    panel="calculator",
    citations=(_CITATION_ITA,),
    tags=("phase", "catalogue", "point group", "space group", "material"),
)
def _catalog(_: dict[str, Any]) -> dict[str, Any]:
    entries = list_builtin_phases()
    point_groups = []
    for symbol in all_point_group_symbols():
        group = PointGroup.from_symbol(symbol)
        point_groups.append(
            {
                "symbol": symbol,
                "crystal_system": str(group.crystal_system),
                "order": int(group.order),
                "laue_class": str(group.laue_class_symbol),
                "centrosymmetric": bool(group.is_centrosymmetric),
            }
        )
    table = ResultTable(
        columns=(
            Column("id", "Identifier"),
            Column("name", "Phase"),
            Column("crystal_system", "System"),
            Column("point_group", "Point group"),
            Column("space_group_symbol", "Space group"),
            Column("a", "a", units="Å", numeric=True, digits=5),
            Column("c", "c", units="Å", numeric=True, digits=5),
            Column("source", "Source"),
        ),
        rows=tuple(
            {
                "id": entry["id"],
                "name": entry["name"],
                "crystal_system": entry["crystal_system"],
                "point_group": entry["point_group"],
                "space_group_symbol": entry.get("space_group_symbol", "—"),
                "a": entry["a"],
                "c": entry["c"],
                "source": entry.get("source", ""),
            }
            for entry in entries
        ),
    )
    result = AppResult(
        title="Phase catalogue",
        summary=(
            f"{len(entries)} built-in phases are available, spanning cubic, hexagonal, "
            "trigonal and orthorhombic symmetry. Any other material can be entered directly "
            "as six cell parameters and one of the 32 crystallographic point groups."
        ),
        table=table,
        data={"phases": list(entries), "point_groups": point_groups},
        citations=(_CITATION_ITA,),
    )
    return result.to_json()


@REGISTRY.operation(
    "calc.phase_summary",
    title="Phase summary",
    summary="Cell metric, reciprocal cell, symmetry order, and centring absences.",
    help_text=(
        "The derived quantities that follow from the six cell parameters alone: cell volume, "
        "the direct and reciprocal metric tensors, the reciprocal cell parameters, and the "
        "order of the point group.\n\n"
        "Read the reciprocal parameters when you need to reason about a diffraction pattern's "
        "scale, and the metric tensor when you want to see *why* an angle came out as it did — "
        "every interplanar angle in this calculator is a quadratic form in one of these two "
        "matrices."
    ),
    parameters=(phase_parameter(),),
    returns="A one-row table of derived cell quantities; matrices under `data`.",
    panel="calculator",
    citations=(_CITATION_ITA,),
    tags=("cell", "volume", "reciprocal", "metric tensor", "symmetry"),
)
def _phase_summary(request: dict[str, Any]) -> dict[str, Any]:
    spec, phase = phase_from_request(request["phase"])
    lattice = phase.lattice
    metric = np.asarray(lattice.metric_tensor(), dtype=float)
    reciprocal_metric = np.asarray(lattice.reciprocal_metric_tensor(), dtype=float)
    volume = lattice.volume_angstrom3()
    # Basis vectors are the columns of the basis matrix, so the reciprocal axes
    # are its columns and the lengths are column norms.
    reciprocal_basis = np.asarray(lattice.reciprocal_basis().matrix, dtype=float).T
    reciprocal_lengths = np.linalg.norm(reciprocal_basis, axis=1)
    reciprocal_angles = [
        math.degrees(
            math.acos(
                float(
                    np.clip(
                        np.dot(reciprocal_basis[i], reciprocal_basis[j])
                        / (reciprocal_lengths[i] * reciprocal_lengths[j]),
                        -1.0,
                        1.0,
                    )
                )
            )
        )
        for i, j in ((1, 2), (0, 2), (0, 1))
    ]
    group = PointGroup.from_symbol(spec.point_group)
    notes: list[str] = []
    if spec.space_group_symbol is None:
        notes.append(
            "No space group was given, so systematic absences cannot be applied. Reflection "
            "tables will list every index, including ones a real pattern does not show."
        )
    if not spec.has_structure:
        notes.append(
            "No atomic basis was given, so structure factors and intensities are unavailable; "
            "lattice geometry is unaffected."
        )
    table = ResultTable(
        columns=(
            Column("quantity", "Quantity"),
            Column("value", "Value", numeric=True, digits=6),
            Column("units", "Units"),
        ),
        rows=(
            {"quantity": "a", "value": spec.a, "units": "Å"},
            {"quantity": "b", "value": spec.b, "units": "Å"},
            {"quantity": "c", "value": spec.c, "units": "Å"},
            {"quantity": "alpha", "value": spec.alpha, "units": "°"},
            {"quantity": "beta", "value": spec.beta, "units": "°"},
            {"quantity": "gamma", "value": spec.gamma, "units": "°"},
            {"quantity": "cell volume", "value": volume, "units": "Å³"},
            {"quantity": "a*", "value": float(reciprocal_lengths[0]), "units": "Å⁻¹"},
            {"quantity": "b*", "value": float(reciprocal_lengths[1]), "units": "Å⁻¹"},
            {"quantity": "c*", "value": float(reciprocal_lengths[2]), "units": "Å⁻¹"},
            {"quantity": "alpha*", "value": reciprocal_angles[0], "units": "°"},
            {"quantity": "beta*", "value": reciprocal_angles[1], "units": "°"},
            {"quantity": "gamma*", "value": reciprocal_angles[2], "units": "°"},
            {"quantity": "point-group order", "value": float(group.order), "units": ""},
        ),
    )
    result = AppResult(
        title=f"{spec.name}: cell summary",
        summary=(
            f"{spec.name} is {spec.crystal_system} with point group {spec.point_group} "
            f"(order {group.order}, Laue class {group.laue_class_symbol}). The unit cell has "
            f"volume {volume:.4f} Å³. Reciprocal parameters are stated with the "
            "crystallographic convention a*·a = 1, so |a*| is in Å⁻¹ and reciprocal-lattice "
            "vector magnitudes equal 1/d."
        ),
        table=table,
        data={
            "phase": spec.to_json(),
            "cell_volume_angstrom3": volume,
            "metric_tensor": metric.tolist(),
            "reciprocal_metric_tensor": reciprocal_metric.tolist(),
            "reciprocal_basis_cartesian": reciprocal_basis.tolist(),
            "point_group": {
                "symbol": spec.point_group,
                "order": int(group.order),
                "laue_class": str(group.laue_class_symbol),
                "crystal_system": str(group.crystal_system),
                "centrosymmetric": bool(group.is_centrosymmetric),
            },
        },
        inputs={"phase": spec.to_json()},
        notes=notes,
        citations=(_CITATION_ITA,),
    )
    return result.to_json()
