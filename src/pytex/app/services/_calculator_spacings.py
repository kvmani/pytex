"""Interplanar spacings and the structure-factor absences among them.

Registers ``calc.d_spacings``.
Private part of :mod:`pytex.app.services.calculator`, which imports it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pytex.app.errors import InvalidInputError
from pytex.app.phases import phase_from_request
from pytex.app.registry import (
    REGISTRY,
    BooleanParameter,
    IntegerParameter,
    NumberParameter,
)
from pytex.app.results import AppResult, Column, ResultTable
from pytex.app.services._calculator_labels import (
    _CITATION_CULLITY,
    _CITATION_ITA,
    _plane_family_representatives,
    _plane_set,
    family_label,
    phase_parameter,
)


@REGISTRY.operation(
    "calc.d_spacings",
    title="d-spacing table",
    summary="Reflections sorted by spacing, with multiplicity and centring absences.",
    help_text=(
        "Enumerates reflections up to an index limit, groups them into symmetry families, and "
        "reports the spacing, the reciprocal-lattice magnitude 1/d, and the multiplicity of "
        "each family.\n\n"
        "When the phase carries a space-group symbol, the centring letter is applied and "
        "systematically absent families are marked. When it also carries atom positions, the "
        "structure factor F(hkl) = Σ f exp[2πi(hx + ky + lz)] is evaluated as well, so the "
        "absences glide planes, screw axes and the atomic basis produce — silicon's {200} "
        "and {222}, the basal {0001} of an hcp metal — are marked too, with the rule that "
        "removed each family."
    ),
    parameters=(
        phase_parameter(),
        IntegerParameter(
            name="max_index",
            label="Index limit",
            help_text="Largest absolute value of h, k or l to enumerate.",
            default=3,
            minimum=1,
            maximum=8,
        ),
        NumberParameter(
            name="min_d_angstrom",
            label="Smallest spacing to report",
            help_text="Families with d below this are dropped. Set to 0 to keep everything.",
            units="Å",
            default=0.5,
            minimum=0.0,
            symbol="d_spacing",
            field_width="short",
        ),
        BooleanParameter(
            name="allowed_only",
            label="Hide systematically absent families",
            help_text=(
                "Hides families removed by the centring condition of the space group or, when "
                "atom positions are known, by a vanishing structure factor (glide, screw or "
                "basis). Has no effect on a phase with neither."
            ),
            default=True,
        ),
    ),
    returns="One row per symmetry family, sorted by decreasing d.",
    panel="calculator",
    citations=(_CITATION_ITA, _CITATION_CULLITY),
    tags=("d-spacing", "reflection", "multiplicity", "absence", "powder", "XRD"),
)
def _d_spacings(request: dict[str, Any]) -> dict[str, Any]:
    from pytex.diffraction import ReflectionCondition

    spec, phase = phase_from_request(request["phase"])
    max_index = int(request["max_index"])
    min_d = float(request["min_d_angstrom"])
    allowed_only = bool(request["allowed_only"])
    grid = np.arange(-max_index, max_index + 1)
    candidates = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1).reshape(-1, 3)
    candidates = candidates[np.any(candidates != 0, axis=1)]
    planes = _plane_set(phase, candidates)
    spacings = np.asarray(planes.d_spacings_angstrom(), dtype=float)
    keep = spacings >= min_d
    candidates = candidates[keep]
    spacings = spacings[keep]
    condition = ReflectionCondition.from_phase(phase) if spec.space_group_symbol else None
    has_sites = bool(phase.unit_cell is not None and phase.unit_cell.sites)
    if not candidates.size:
        raise InvalidInputError(
            f"No reflection within |h|, |k|, |l| ≤ {max_index} has d ≥ {min_d:g} Å.",
            field="min_d_angstrom",
            hint="Lower the smallest spacing, or raise the index limit.",
        )
    # One vectorized pass for the whole grid: grouping family by family would
    # apply the point group thousands of times for the same answer.
    representatives, orbit_sizes = _plane_family_representatives(phase, candidates)
    seen: dict[tuple[int, ...], dict[str, Any]] = {}
    for indices, spacing, representative, orbit in zip(
        candidates, spacings, representatives, orbit_sizes, strict=True
    ):
        family_key = tuple(int(value) for value in representative)
        if family_key in seen:
            continue
        row = tuple(int(value) for value in indices)
        centring_ok = bool(condition.is_allowed(row)) if condition is not None else True
        allowed = centring_ok
        absence = "" if centring_ok else "centring"
        seen[family_key] = {
            "family": family_label(family_key, spec=spec, family="plane"),
            "h": family_key[0],
            "k": family_key[1],
            "l": family_key[2],
            "d_angstrom": float(spacing),
            "g_inv_angstrom": float(1.0 / spacing),
            # Powder convention: (hkl) and (-h-k-l) diffract into different
            # points of the pattern, so both senses count, and the multiplicity
            # is twice the antipodal orbit size reported by the family operation.
            "multiplicity": 2 * int(orbit),
            "allowed": allowed,
            "absence": absence,
        }
    if has_sites:
        _mark_structure_absences(phase, seen)
    rows = sorted(seen.values(), key=lambda entry: -float(entry["d_angstrom"]))
    absent = [row for row in rows if not row["allowed"]]
    filtering = condition is not None or has_sites
    if allowed_only and filtering:
        rows = [row for row in rows if row["allowed"]]
    notes: list[str] = []
    if not filtering:
        notes.append(
            "No space group and no atom positions were given, so no systematic absences were "
            "applied and every family is listed as allowed."
        )
    else:
        if condition is not None:
            notes.append(f"Centring letter {condition.centering!r} applied.")
        if has_sites:
            notes.append(
                "Structure-factor absences applied: a family whose kinematic F(hkl), with "
                "f = Z for every atom, vanishes is extinct by the glide, screw or atomic basis "
                "even where the centring allows it. Such a family can still appear weakly in a "
                "real pattern through bonding or multiple scattering — silicon's {222} is the "
                "classic case."
            )
        else:
            notes.append(
                "The phase carries no atom positions, so glide and screw absences could not be "
                "evaluated; a family marked allowed may still be extinct."
            )
    result = AppResult(
        title=f"d-spacings of {spec.name}",
        summary=(
            f"{len(rows)} reflection families with |h|, |k|, |l| ≤ {max_index} and "
            f"d ≥ {min_d:g} Å"
            + (
                f", after removing {len(absent)} systematically absent families."
                if filtering and allowed_only
                else "."
            )
            + " Multiplicity is the powder convention — both senses of each family member — so "
            "it is what weights the corresponding powder peak: 8 for {111} and 6 for {200} in a "
            "cubic crystal."
        ),
        table=ResultTable(
            columns=(
                Column("family", "Family"),
                Column("h", "h", numeric=True),
                Column("k", "k", numeric=True),
                Column("l", "l", numeric=True),
                Column("d_angstrom", "d", units="Å", numeric=True, digits=5),
                Column("g_inv_angstrom", "1/d", units="Å⁻¹", numeric=True, digits=5),
                Column(
                    "multiplicity",
                    "Multiplicity",
                    numeric=True,
                    help_text=(
                        "Powder multiplicity: both senses of each family member counted, "
                        "so 8 for {111} in a cubic crystal."
                    ),
                ),
                Column("allowed", "Allowed"),
                Column(
                    "absence",
                    "Absent by",
                    help_text=(
                        "Which rule removes the family: the lattice centring, or a vanishing "
                        "structure factor (glide plane, screw axis or atomic basis)."
                    ),
                ),
            ),
            rows=tuple(rows),
            caption=f"Reflection families of {spec.name}.",
        ),
        data={
            "family_count": len(rows),
            "forbidden_count": len(absent),
            "centering": str(condition.centering) if condition is not None else None,
        },
        inputs={
            "phase": spec.to_json(),
            "max_index": max_index,
            "min_d_angstrom": min_d,
            "allowed_only": allowed_only,
        },
        notes=notes,
        citations=(_CITATION_ITA, _CITATION_CULLITY),
    )
    return result.to_json()


def _mark_structure_absences(phase: Any, families: dict[tuple[int, ...], dict[str, Any]]) -> None:
    """Mark families whose kinematic structure factor vanishes.

    Uses ``f = Z`` for every atom, so an absence found here is one the symmetry
    and the basis force (a glide, a screw, identical atoms cancelling), not an
    accident of form-factor values. Relative to the strongest family, |F|² below
    10⁻⁸ counts as zero: floating-point cancellation leaves ~10⁻²⁸.
    """

    from pytex.diffraction.xrd import _structure_factors_xray

    keys = list(families)
    if not keys:
        return
    amplitude = np.abs(_structure_factors_xray(phase, np.asarray(keys, dtype=float))) ** 2
    scale = float(np.max(amplitude)) if amplitude.size else 0.0
    if scale <= 0.0:
        return
    for key, value in zip(keys, amplitude, strict=True):
        entry = families[key]
        if entry["allowed"] and float(value) / scale < 1.0e-8:
            entry["allowed"] = False
            entry["absence"] = "structure factor"
