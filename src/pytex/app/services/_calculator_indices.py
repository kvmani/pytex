"""Symmetry families, three- and four-index notation, and zone axes.

Registers ``calc.symmetry_family``, ``calc.hexagonal_indices`` and
``calc.zone_axis``.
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
    ChoiceParameter,
    IndicesParameter,
    IntegerParameter,
)
from pytex.app.results import AppResult, Column, ResultTable
from pytex.app.services._calculator_labels import (
    _CITATION_CULLITY,
    _CITATION_FRANK,
    _CITATION_ITA,
    _CITATION_OTTE_CROCKER,
    _direction_set,
    _plane_set,
    direction_label,
    family_label,
    phase_parameter,
    plane_label,
)
from pytex.core.hexagonal import (
    direction_uvtw_to_uvw,
    direction_uvw_to_uvtw,
    plane_hkil_to_hkl,
    plane_hkl_to_hkil,
)
from pytex.core.miller import (
    reduce_indices,
)
from pytex.core.notation import format_miller_indices
from pytex.core.point_groups import PointGroup

# --------------------------------------------------------------------------
# Symmetry families, zone axes, spacings
# --------------------------------------------------------------------------


@REGISTRY.operation(
    "calc.symmetry_family",
    title="Symmetry-equivalent set",
    summary="The full {hkl} or ⟨uvw⟩ family, with its multiplicity.",
    help_text=(
        "Applies the point group of the phase to one plane or direction and lists every "
        "distinct member of the resulting family, together with the multiplicity.\n\n"
        "The multiplicity is *not* simply the order of the point group: whenever an operation "
        "maps the plane onto itself the orbit is shorter, which is why {100} has 3 members in "
        "m-3m and not 48.\n\n"
        "Planes are always treated with antipodal equivalence — (hkl) and (-h-k-l) are the same "
        "plane — so {100} is listed as (100), (010), (001). Powder multiplicity counts the two "
        "senses separately and is therefore twice this number, 6 for {100}; the d-spacing table "
        "reports that convention, since it is the one that weights a diffraction peak. "
        "Directions can be treated either way."
    ),
    parameters=(
        phase_parameter(),
        ChoiceParameter(
            name="family",
            label="Kind",
            help_text="Whether the indices describe a plane or a direction.",
            options=(
                (
                    "plane",
                    "Plane {hkl}",
                    "Symmetry family of a plane, through the reciprocal basis.",
                ),
                (
                    "direction",
                    "Direction ⟨uvw⟩",
                    "Symmetry family of a lattice direction, through the direct basis.",
                ),
            ),
            default="plane",
        ),
        IndicesParameter(
            name="indices",
            label="Indices",
            help_text="Three indices, for example '1 1 1'.",
            default=(1, 1, 1),
        ),
        BooleanParameter(
            name="antipodal",
            label="Treat reversed directions as equal",
            help_text=(
                "Applies to directions only; planes are always antipodal. Off doubles most "
                "direction families, listing [uvw] and [-u-v-w] separately."
            ),
            default=True,
            advanced=True,
        ),
    ),
    returns="One row per family member; multiplicity under `data.multiplicity`.",
    panel="calculator",
    citations=(_CITATION_ITA, _CITATION_CULLITY),
    tags=("family", "multiplicity", "orbit", "symmetry", "equivalent"),
)
def _symmetry_family(request: dict[str, Any]) -> dict[str, Any]:
    spec, phase = phase_from_request(request["phase"])
    indices = tuple(request["indices"])
    family = str(request["family"])
    antipodal = bool(request["antipodal"])
    if family == "plane":
        members, mask = _plane_set(phase, [indices]).symmetry_equivalent_indices()
    else:
        members, mask = _direction_set(phase, [indices]).symmetry_equivalent_indices(
            antipodal=antipodal
        )
    valid = np.asarray(members[0])[np.asarray(mask[0], dtype=bool)]
    labeller = plane_label if family == "plane" else direction_label
    rows = tuple(
        {
            "index": position + 1,
            "member": labeller(tuple(int(value) for value in row), spec=spec),
            "h": int(row[0]),
            "k": int(row[1]),
            "l": int(row[2]),
        }
        for position, row in enumerate(valid)
    )
    multiplicity = len(rows)
    group = PointGroup.from_symbol(spec.point_group)
    label = family_label(indices, spec=spec, family=family)
    stabilizer = int(group.order) // max(multiplicity, 1)
    extras: dict[str, Any] = {}
    if family == "plane":
        d_spacing = float(_plane_set(phase, [indices]).d_spacings_angstrom()[0])
        extras["d_spacing_angstrom"] = d_spacing
    result = AppResult(
        title=f"{label} in {spec.name}",
        summary=(
            f"The family {label} has {multiplicity} distinct members under point group "
            f"{spec.point_group} (order {group.order}). The ratio {group.order}/{multiplicity} "
            f"= {stabilizer} is the number of operations that map "
            + ("the plane" if family == "plane" else "the direction")
            + " onto itself, which is why the family is shorter than the group. "
            + (
                "Every member shares the interplanar spacing "
                f"d = {extras['d_spacing_angstrom']:.5f} Å."
                if family == "plane"
                else "Every member is crystallographically indistinguishable from the input."
            )
        ),
        table=ResultTable(
            columns=(
                Column("index", "#", numeric=True),
                Column("member", "Member"),
                Column("h", "h" if family == "plane" else "u", numeric=True),
                Column("k", "k" if family == "plane" else "v", numeric=True),
                Column("l", "l" if family == "plane" else "w", numeric=True),
            ),
            rows=rows,
            caption=f"Members of {label}.",
        ),
        data={
            "family_label": label,
            "multiplicity": multiplicity,
            "point_group_order": int(group.order),
            "self_mapping_operations": stabilizer,
            "members": [[int(value) for value in row] for row in valid],
            **extras,
        },
        inputs={
            "phase": spec.to_json(),
            "family": family,
            "indices": list(indices),
            "antipodal": antipodal,
        },
        citations=(_CITATION_ITA, _CITATION_CULLITY),
    )
    return result.to_json()


@REGISTRY.operation(
    "calc.hexagonal_indices",
    title="Hexagonal index converter (3 ↔ 4)",
    summary="Miller (hkl) or [uvw] to Miller-Bravais (hkil) or [UVTW], and back.",
    help_text=(
        "Converts one plane or one direction between the three-index Miller form and the "
        "four-index Miller-Bravais form used for hexagonal and trigonal crystals, in whichever "
        "of the two directions is wanted.\n\n"
        "**Why the four-index form exists.** The hexagonal basal plane has three equivalent "
        "⟨a⟩ axes at 120°, but a three-index basis names only two of them. The three "
        "crystallographically identical close-packed directions therefore get the unrelated "
        "labels [100], [010] and [-1-10], and nothing about those symbols says they are the same "
        "family. Adding the redundant third basal index makes them permutations of each other — "
        "[2-1-10], [-12-10], [-1-120] — so a family can be read off the indices.\n\n"
        "**Planes take the redundant index; directions take a change of basis.** For a plane, "
        "`i = -(h + k)` and nothing else changes, because the reciprocal basis vectors are "
        "already at 120° to one another. For a direction the transformation is real: "
        "`U = (2u - v)/3`, `V = (2v - u)/3`, `T = -(U + V)`, `W = w`, and back through "
        "`u = 2U + V`, `v = 2V + U`, `w = W`. This is why (100) and [100] convert differently, "
        "and why converting a direction as though it were a plane is a silent error rather than "
        "a loud one.\n\n"
        "**Redundancy is checked, not assumed.** A four-index plane must satisfy "
        "`i = -(h + k)` and a four-index direction `U + V + T = 0`; a quadruple that does not is "
        "refused rather than quietly reinterpreted. The three-index direction is carried through "
        "exact rational arithmetic and the denominators cleared, so the answer is always an "
        "integer quadruple describing the same line — [111] becomes [11-23], not a decimal.\n\n"
        "The table is the symmetry family of whichever entity was given, written in both "
        "notations side by side, because seeing the four-index members as permutations of one "
        "another is the point of the notation."
    ),
    parameters=(
        phase_parameter(
            help_text=(
                "A hexagonal or trigonal phase. The conversion itself needs only the crystal "
                "system, but the family, the spacing and the angle reported alongside it are "
                "properties of this cell and this point group."
            ),
            builtin="ti_hcp",
        ),
        ChoiceParameter(
            name="kind",
            label="Kind",
            help_text=(
                "Whether the indices describe a plane or a direction. The two convert by "
                "different rules, so this is not a labelling choice."
            ),
            options=(
                (
                    "plane",
                    "Plane (hkl) ↔ (hkil)",
                    "Insert or drop the redundant index i = -(h + k).",
                ),
                (
                    "direction",
                    "Direction [uvw] ↔ [UVTW]",
                    "Change basis between the two- and three-axis basal descriptions.",
                ),
            ),
            default="direction",
        ),
        ChoiceParameter(
            name="input_notation",
            label="Given in",
            help_text=(
                "Which of the two rows below is read. The other is ignored, and the answer is "
                "reported in both notations either way."
            ),
            options=(
                ("three", "Three indices", "Convert the three-index row to four indices."),
                ("four", "Four indices", "Convert the four-index row to three indices."),
            ),
            default="four",
        ),
        IndicesParameter(
            name="three_index",
            label="Three-index row (hkl)",
            help_text=(
                "Read when *Given in* is Three indices. A plane (hkl) or a direction [uvw] — "
                "which one is set by *Kind*, not by this box."
            ),
            default=(1, 1, 1),
            group="Indices",
        ),
        IndicesParameter(
            name="four_index",
            label="Four-index row (hkil)",
            help_text=(
                "Read when *Given in* is Four indices. A plane (hkil) with i = -(h + k), or a "
                "direction [UVTW] with U + V + T = 0."
            ),
            default=(1, 1, -2, 0),
            width=4,
            group="Indices",
        ),
        BooleanParameter(
            name="antipodal",
            label="Treat reversed directions as equal",
            help_text=(
                "Applies to directions only; planes are always antipodal. On, the family lists "
                "one representative per reversed pair, which is the shorter list. Off lists both "
                "senses, and is the setting under which the four-index members are literally "
                "permutations of one another rather than permutations up to sign."
            ),
            default=True,
            advanced=True,
        ),
    ),
    returns=(
        "One row per member of the family, in both notations; the converted row itself under "
        "`data.three_index` and `data.four_index`."
    ),
    panel="calculator",
    citations=(
        _CITATION_ITA,
        _CITATION_FRANK,
        _CITATION_OTTE_CROCKER,
    ),
    tags=(
        "hexagonal",
        "Miller-Bravais",
        "four-index",
        "hkil",
        "UVTW",
        "conversion",
        "notation",
        "hcp",
    ),
)
def _hexagonal_indices(request: dict[str, Any]) -> dict[str, Any]:
    spec, phase = phase_from_request(request["phase"])
    if not spec.uses_miller_bravais:
        raise InvalidInputError(
            f"{spec.name} is {spec.point_group}, which is neither hexagonal nor trigonal, so "
            "the four-index Miller-Bravais notation does not apply to it.",
            field="phase",
            hint=(
                "Miller-Bravais indices exist to make the three equivalent basal ⟨a⟩ axes "
                "permutations of one another, which only happens under hexagonal symmetry. "
                "Choose a hexagonal phase such as titanium, zirconium or magnesium, or load a "
                "hexagonal CIF."
            ),
        )
    kind = str(request["kind"])
    given = str(request["input_notation"])
    is_plane = kind == "plane"

    widen = plane_hkl_to_hkil if is_plane else direction_uvw_to_uvtw
    if given == "three":
        three = tuple(int(value) for value in request["three_index"])
        four = tuple(int(value) for value in widen(three))
    else:
        four = tuple(int(value) for value in request["four_index"])
        narrow = plane_hkil_to_hkl if is_plane else direction_uvtw_to_uvw
        try:
            three = tuple(int(value) for value in narrow(four))
        except ValueError as error:
            constraint = "i = -(h + k)" if is_plane else "U + V + T = 0"
            raise InvalidInputError(
                f"That four-index {kind} is not self-consistent: {error}",
                field="four_index",
                hint=(
                    f"The third index is redundant, not free: it is fixed by {constraint}. For "
                    + (
                        "the first-order prism plane the row is 1 0 -1 0, not 1 0 1 0."
                        if is_plane
                        else "the close-packed direction the row is 2 -1 -1 0, not 2 -1 1 0."
                    )
                ),
            ) from error

    three_text = format_miller_indices(three, family=kind, style="plain", scope="specific")
    four_text = format_miller_indices(four, family=kind, style="plain", scope="specific")
    family_text = format_miller_indices(four, family=kind, style="plain", scope="family")

    antipodal = bool(request["antipodal"])
    if is_plane:
        members, mask = _plane_set(phase, [three]).symmetry_equivalent_indices()
    else:
        members, mask = _direction_set(phase, [three]).symmetry_equivalent_indices(
            antipodal=antipodal
        )
    valid = np.asarray(members[0])[np.asarray(mask[0], dtype=bool)]
    rows: list[dict[str, Any]] = []
    for position, row in enumerate(valid):
        triple = tuple(int(value) for value in row)
        quadruple = tuple(int(value) for value in widen(triple))
        rows.append(
            {
                "index": position + 1,
                "three_index": format_miller_indices(
                    triple, family=kind, style="plain", scope="specific"
                ),
                "four_index": format_miller_indices(
                    quadruple, family=kind, style="plain", scope="specific"
                ),
                "i1": quadruple[0],
                "i2": quadruple[1],
                "i3": quadruple[2],
                "i4": quadruple[3],
            }
        )

    # One geometric fact about the converted entity, so the answer is checkable
    # against something other than the arithmetic that produced it: a spacing
    # for a plane, and for a direction its inclination from the c axis, which is
    # 90 degrees for every basal direction whatever its indices.
    extras: dict[str, Any] = {}
    if is_plane:
        extras["d_spacing_angstrom"] = float(_plane_set(phase, [three]).d_spacings_angstrom()[0])
        fact = f"Every member has the interplanar spacing d = {extras['d_spacing_angstrom']:.5f} Å."
    else:
        c_axis = _direction_set(phase, [(0, 0, 1)])
        angle_deg = float(np.degrees(_direction_set(phase, [three]).angle_matrix_rad(c_axis)[0, 0]))
        extras["angle_to_c_axis_deg"] = angle_deg
        fact = f"It lies {angle_deg:.3f}° from the c axis [0001]" + (
            ", so it is a basal direction." if abs(angle_deg - 90.0) < 1e-6 else "."
        )

    symbols = "hkl → hkil" if is_plane else "uvw → UVTW"
    rule = (
        "the redundant index i = -(h + k) is inserted, because the reciprocal basis vectors "
        "already lie at 120° to one another"
        if is_plane
        else "the basal components are re-expressed on three coplanar axes through "
        "U = (2u - v)/3, V = (2v - u)/3, T = -(U + V), W = w, and the denominators cleared"
    )
    result = AppResult(
        title=f"{three_text} = {four_text} in {spec.name}",
        summary=(
            f"The {kind} {three_text} is written {four_text} in Miller-Bravais notation "
            f"({symbols}): {rule}. {fact} Its family {family_text} has {len(rows)} distinct "
            "members. In the four-index form those members are permutations of the first three "
            "indices, up to the sign convention in force; in the three-index form they are not, "
            "which is what the notation exists to fix."
        ),
        table=ResultTable(
            columns=(
                Column("index", "#", numeric=True),
                Column("three_index", "Three-index"),
                Column("four_index", "Four-index"),
                Column("i1", "h" if is_plane else "U", numeric=True),
                Column("i2", "k" if is_plane else "V", numeric=True),
                Column("i3", "i" if is_plane else "T", numeric=True),
                Column("i4", "l" if is_plane else "W", numeric=True),
            ),
            rows=tuple(rows),
            caption=f"Members of {family_text}, in both notations.",
        ),
        data={
            "kind": kind,
            "three_index": list(three),
            "four_index": list(four),
            "three_index_label": three_text,
            "four_index_label": four_text,
            "family_label": family_text,
            "multiplicity": len(rows),
            "members": [
                {"three_index": row["three_index"], "four_index": row["four_index"]} for row in rows
            ],
            **extras,
        },
        inputs={
            "phase": spec.to_json(),
            "kind": kind,
            "input_notation": given,
            "three_index": list(three),
            "four_index": list(four),
            "antipodal": antipodal,
        },
        notes=(
            "Planes and directions convert by different rules. A four-index plane is the same "
            "three numbers with i = -(h + k) inserted; a four-index direction is a genuine change "
            "of basis. The two therefore disagree in general — (100) is (10-10) while [100] is "
            "[2-1-10] — and where they do coincide, as (110) and [110] both do, that is a "
            "property of those particular indices rather than a rule.",
            "Directions are reduced to lowest terms, so [11-23] rather than [22-46].",
        ),
        citations=(_CITATION_ITA, _CITATION_FRANK, _CITATION_OTTE_CROCKER),
    )
    return result.to_json()


@REGISTRY.operation(
    "calc.zone_axis",
    title="Zone axis from two planes",
    summary="The common direction of two planes, and the reflections in that zone.",
    help_text=(
        "The zone axis of two planes is the direction lying in both, obtained as the cross "
        "product of their index triples and then reduced to the smallest integers.\n\n"
        "This is the operation behind indexing a diffraction pattern: two indexed spots fix "
        "the zone axis, and every other spot in the pattern must satisfy the zone law against "
        "it. The table lists the reflections that do, up to the index limit, which is the set "
        "of spots the pattern can contain."
    ),
    parameters=(
        phase_parameter(),
        IndicesParameter(
            name="first",
            label="First plane (hkl)",
            help_text="One of the two planes defining the zone.",
            default=(1, 1, 1),
        ),
        IndicesParameter(
            name="second",
            label="Second plane (hkl)",
            help_text="The other plane. It must not be parallel to the first.",
            default=(1, -1, 0),
        ),
        IntegerParameter(
            name="max_index",
            label="Index limit for the zone list",
            help_text=(
                "Largest absolute value of h, k or l when listing reflections in the zone. "
                "Raise it to reach higher-order spots; the count grows roughly as its cube."
            ),
            default=3,
            minimum=0,
            maximum=8,
            advanced=True,
        ),
    ),
    returns="The zone axis under `data.zone_axis`; in-zone reflections as rows.",
    panel="calculator",
    citations=(_CITATION_ITA, _CITATION_CULLITY),
    tags=("zone axis", "cross product", "indexing", "Weiss zone law"),
)
def _zone_axis(request: dict[str, Any]) -> dict[str, Any]:
    spec, phase = phase_from_request(request["phase"])
    first = np.asarray(request["first"], dtype=int)
    second = np.asarray(request["second"], dtype=int)
    axis = np.cross(first, second)
    if not np.any(axis):
        raise InvalidInputError(
            "The two planes are parallel, so they do not define a zone axis.",
            field="second",
            hint="Choose a second plane that is not a multiple of the first.",
        )
    axis = np.asarray(reduce_indices(axis[np.newaxis, :])[0], dtype=int)
    max_index = int(request["max_index"])
    rows: list[dict[str, Any]] = []
    if max_index > 0:
        grid = np.arange(-max_index, max_index + 1)
        candidates = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1).reshape(-1, 3)
        candidates = candidates[np.any(candidates != 0, axis=1)]
        in_zone = candidates[candidates @ axis == 0]
        if in_zone.size:
            planes = _plane_set(phase, in_zone)
            spacings = np.asarray(planes.d_spacings_angstrom(), dtype=float)
            order = np.argsort(-spacings)
            for position in order:
                indices = tuple(int(value) for value in in_zone[position])
                rows.append(
                    {
                        "plane": plane_label(indices, spec=spec),
                        "h": indices[0],
                        "k": indices[1],
                        "l": indices[2],
                        "d_angstrom": float(spacings[position]),
                        "g_inv_angstrom": float(1.0 / spacings[position]),
                    }
                )
    axis_text = direction_label(tuple(int(value) for value in axis), spec=spec)
    result = AppResult(
        title=f"Zone axis {axis_text} in {spec.name}",
        summary=(
            f"{plane_label(tuple(int(v) for v in first), spec=spec)} and "
            f"{plane_label(tuple(int(v) for v in second), spec=spec)} intersect along "
            f"{axis_text}. Within |h|, |k|, |l| ≤ {max_index}, {len(rows)} reflections satisfy "
            "the zone law against it and could therefore appear in a pattern taken down this "
            "axis. Whether they actually appear also depends on the structure factor and on "
            "systematic absences, which this table does not apply."
        ),
        table=ResultTable(
            columns=(
                Column("plane", "Reflection"),
                Column("h", "h", numeric=True),
                Column("k", "k", numeric=True),
                Column("l", "l", numeric=True),
                Column("d_angstrom", "d", units="Å", numeric=True, digits=5),
                Column("g_inv_angstrom", "|g| = 1/d", units="Å⁻¹", numeric=True, digits=5),
            ),
            rows=tuple(rows),
            caption=f"Reflections in the {axis_text} zone of {spec.name}.",
        ),
        data={
            "zone_axis": [int(value) for value in axis],
            "zone_axis_label": axis_text,
            "reflection_count": len(rows),
        },
        inputs={
            "phase": spec.to_json(),
            "first": [int(value) for value in first],
            "second": [int(value) for value in second],
            "max_index": max_index,
        },
        notes=(
            "Systematic absences are not applied here; use the d-spacing table for a list "
            "filtered by the centring condition.",
        ),
        citations=(_CITATION_ITA, _CITATION_CULLITY),
    )
    return result.to_json()
