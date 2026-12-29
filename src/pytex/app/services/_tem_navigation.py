"""Tilt planning to another zone axis, and the zone axes worth going to.

Registers ``tem.plan_tilt`` and ``tem.zone_axis_atlas``. Private part of
:mod:`pytex.app.services.tem`, which imports it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pytex.app.errors import InvalidInputError
from pytex.app.phases import phase_from_request
from pytex.app.registry import (
    REGISTRY,
    BooleanParameter,
    DocumentationLink,
    IndicesParameter,
    IntegerParameter,
    NumberParameter,
)
from pytex.app.results import AppResult, Column, ResultTable
from pytex.app.services._tem_geometry import _member_label, _orientation_with_axis_on_beam
from pytex.app.services._tem_inputs import _CITATION_EDINGTON, _CITATION_HIRSCH, _CITATION_WILLIAMS
from pytex.app.services.calculator import (
    direction_label,
    family_label,
    phase_parameter,
)


@REGISTRY.operation(
    "tem.plan_tilt",
    title="Plan the tilt to another zone axis",
    summary="Alpha and beta tilts to reach a target axis, and whether the stage can.",
    help_text=(
        "Given where the crystal is now — the orientation indexing established, and the stage "
        "angles it was recorded at — this works out the tilts that bring a chosen zone axis onto "
        "the beam.\n\n"
        "It answers three questions a microscopist has to answer before touching the controls. "
        "**Which member?** A cubic ⟨011⟩ has twelve symmetry-equivalent members and they are not "
        "equally far away; the plan ranks them by how much tilting each costs. **Can the stage "
        "get there?** Every solution reports its margin against the tilt envelope, so a target "
        "outside the holder's beta range is stated as unreachable before ten minutes are spent "
        "discovering it. **What will I see on the way?** Each solution carries the path the "
        "crystal traverses, which is what makes it possible to recognise the intermediate axes "
        "and Kikuchi bands as they arrive rather than getting lost between them.\n\n"
        "The uncertainty columns matter. An orientation known to half a degree does not place a "
        "zone axis to half a degree: the holder's two axes are not orthogonal in the crystal, and "
        "the conditioning number reports how badly that amplifies the error for this particular "
        "move."
    ),
    parameters=(
        phase_parameter(),
        IndicesParameter(
            name="current_zone_axis",
            label="Current zone axis [uvw]",
            help_text="The axis on the beam now — normally the one indexing just found.",
            default=(0, 0, 1),
        ),
        IndicesParameter(
            name="target_zone_axis",
            label="Target zone axis [uvw]",
            help_text=(
                "Where you want to be. Any symmetry-equivalent member is acceptable, and the "
                "plan picks the cheapest reachable one."
            ),
            default=(0, 1, 1),
        ),
        NumberParameter(
            name="alpha_deg",
            label="Current alpha",
            help_text="The holder's primary tilt, as the stage reads now.",
            units="°",
            default=0.0,
            group="Stage",
            symbol="alpha_tilt",
            row="Stage tilt",
            field_width="short",
        ),
        NumberParameter(
            name="beta_deg",
            label="Current beta",
            help_text="The holder's secondary tilt, as the stage reads now.",
            units="°",
            default=0.0,
            group="Stage",
            symbol="beta_tilt",
            row="Stage tilt",
            field_width="short",
        ),
        NumberParameter(
            name="alpha_limit_deg",
            label="Alpha limit",
            help_text=(
                "The holder's alpha range, plus and minus. A double-tilt holder is often ±30°."
            ),
            units="°",
            default=30.0,
            minimum=1.0,
            maximum=90.0,
            group="Stage",
            row="Stage limits",
        ),
        NumberParameter(
            name="beta_limit_deg",
            label="Beta limit",
            help_text=(
                "The holder's beta range. Usually smaller than alpha, and usually what makes a "
                "target unreachable."
            ),
            units="°",
            default=20.0,
            minimum=1.0,
            maximum=90.0,
            group="Stage",
            row="Stage limits",
        ),
        NumberParameter(
            name="beam_rotation_deg",
            label="Rotation about the beam",
            help_text=(
                "How the crystal is rolled about the beam direction. One indexed pattern cannot "
                "give this — every roll produces the same spot positions — so it comes from a "
                "second pattern at a different tilt, from a Kikuchi pattern, or from the known "
                "orientation of a feature in the image.\n\n"
                "It matters: which member of the target family is nearest and how far the crystal "
                "must turn do not depend on the roll, but how that turn divides between alpha and "
                "beta does, and so therefore does whether the holder can make the move at all."
            ),
            units="°",
            default=0.0,
            group="Stage",
            field_width="short",
        ),
        NumberParameter(
            name="orientation_uncertainty_deg",
            label="Orientation uncertainty",
            help_text=(
                "How well the current orientation is known. It propagates into the predicted "
                "tilts through the stage geometry, which is what the sigma columns report."
            ),
            units="°",
            default=0.5,
            minimum=0.0,
            maximum=10.0,
            advanced=True,
        ),
        NumberParameter(
            name="tolerance_deg",
            label="On-axis tolerance",
            help_text="How close to exactly on-axis counts as arrived.",
            units="°",
            default=0.5,
            minimum=0.05,
            maximum=5.0,
            advanced=True,
        ),
        BooleanParameter(
            name="allow_reverse",
            label="Allow the opposite sense",
            help_text=(
                "Treat [uvw] and [-u-v-w] as the same destination. Correct for diffraction, "
                "where the two give the same pattern, and usually halves the travel."
            ),
            default=True,
            advanced=True,
        ),
    ),
    returns="One row per candidate move; the full report and paths under `data`.",
    panel="tem",
    documentation=DocumentationLink(
        "TEM specimen tilt navigation", "theory/tem_specimen_tilt_navigation"
    ),
    citations=(
        _CITATION_WILLIAMS,
        "Liu, J. Appl. Crystallogr. 27 (1994) 755 (double-tilt holder geometry).",
    ),
    tags=("TEM", "tilt", "navigation", "zone axis", "stage", "alpha", "beta", "holder"),
)
def _plan_tilt(request: dict[str, Any]) -> dict[str, Any]:
    from pytex.core.lattice import CrystalDirection, ZoneAxis
    from pytex.tem.navigation import plan_tilt_to_zone_axis
    from pytex.tem.reconstruction import CurrentState
    from pytex.tem.stage import DoubleTiltStage, RectangularEnvelope, StagePosition

    spec, phase = phase_from_request(request["phase"])
    current_indices = tuple(request["current_zone_axis"])
    target_indices = tuple(request["target_zone_axis"])

    alpha_limit = float(request["alpha_limit_deg"])
    beta_limit = float(request["beta_limit_deg"])
    stage = DoubleTiltStage(
        envelope=RectangularEnvelope(
            alpha_min_deg=-alpha_limit,
            alpha_max_deg=alpha_limit,
            beta_min_deg=-beta_limit,
            beta_max_deg=beta_limit,
        )
    )
    position = StagePosition(
        alpha_deg=float(request["alpha_deg"]), beta_deg=float(request["beta_deg"])
    )
    current_axis = ZoneAxis(indices=np.asarray(current_indices, dtype=int), phase=phase)
    state = CurrentState.from_orientation(
        _orientation_with_axis_on_beam(
            phase, current_axis, position, roll_deg=float(request["beam_rotation_deg"])
        ),
        position,
        current_zone_axis=current_axis,
        orientation_uncertainty_deg=float(request["orientation_uncertainty_deg"]),
    )
    report = plan_tilt_to_zone_axis(
        state,
        CrystalDirection(coordinates=np.asarray(target_indices, dtype=float), phase=phase),
        stage,
        tolerance_deg=float(request["tolerance_deg"]),
        allow_reverse=bool(request["allow_reverse"]),
    )

    # An unreachable target is a result, not an error. "You can get within 15
    # degrees, at alpha -30" is what a microscopist needs to hear; refusing to
    # answer would send them to tilt blindly and find out the same thing slowly.
    solutions = list(report.solutions)
    exact = bool(solutions)
    if not exact and report.nearest_approach is not None:
        solutions = [report.nearest_approach]

    rows = [
        {
            "member": _member_label(solution, target_indices, spec)[0],
            "verdict": str(solution.verdict),
            "alpha_deg": float(solution.position.alpha_deg),
            "beta_deg": float(solution.position.beta_deg),
            "delta_alpha_deg": float(solution.delta_alpha_deg),
            "delta_beta_deg": float(solution.delta_beta_deg),
            "travel_deg": float(solution.travel_deg),
            "margin_deg": float(solution.envelope_margin_deg),
            "sigma_alpha_deg": float(solution.sigma_alpha_deg),
            "sigma_beta_deg": float(solution.sigma_beta_deg),
            "conditioning": float(solution.conditioning),
            "residual_deg": float(solution.residual_deg),
        }
        for solution in solutions
    ]
    if not rows:
        raise InvalidInputError(
            f"No member of this target family can be approached within ±{alpha_limit:g}° alpha "
            f"and ±{beta_limit:g}° beta.",
            field="target_zone_axis",
            hint=(
                "Widen the holder limits if the holder really allows it, or choose an "
                "intermediate axis, tilt there, re-index, and plan again."
            ),
        )

    best = rows[0]
    current_text = direction_label(current_indices, spec=spec)
    target_text = direction_label(target_indices, spec=spec)
    # The repository notation standard is explicit: a specific direction is
    # [uvw] and a symmetry family is <uvw>. "Members of [012]" is a category
    # error — [012] has no members — so the sentence that counts members writes
    # the family form even though the title keeps the direction the user typed.
    target_family = family_label(target_indices, spec=spec, family="direction")
    route = (
        f"{best['member']}: alpha {best['delta_alpha_deg']:+.2f}° to {best['alpha_deg']:.2f}°, "
        f"beta {best['delta_beta_deg']:+.2f}° to {best['beta_deg']:.2f}°, a crystal rotation of "
        f"{best['travel_deg']:.2f}°"
    )
    result = AppResult(
        title=f"{current_text} → {target_text}",
        summary=(
            (
                f"{report.reachable_orbit_size} of {report.orbit_size} symmetry-equivalent "
                f"members of {target_family} are reachable from {current_text} within the "
                f"holder's "
                f"range. The cheapest is {route}. Predicted to ±"
                f"{best['sigma_alpha_deg']:.2f}° in alpha and ±{best['sigma_beta_deg']:.2f}° in "
                "beta from the stated orientation uncertainty."
            )
            if exact
            else (
                f"No member of {target_family} is reachable from {current_text} within ±"
                f"{alpha_limit:g}° alpha and ±{beta_limit:g}° beta. The closest the holder can "
                f"come is {route}, leaving the target {best['residual_deg']:.2f}° off axis — "
                "often still enough to see and work with, and the usual answer is to tilt to an "
                "intermediate axis, re-index there, and plan the rest from the new orientation."
            )
        ),
        table=ResultTable(
            columns=(
                Column("member", "Target member"),
                Column("verdict", "Reachable"),
                Column("delta_alpha_deg", "Δα", units="°", numeric=True, digits=2),
                Column("delta_beta_deg", "Δβ", units="°", numeric=True, digits=2),
                Column("alpha_deg", "α", units="°", numeric=True, digits=2),
                Column("beta_deg", "β", units="°", numeric=True, digits=2),
                Column(
                    "travel_deg",
                    "Crystal rotation",
                    units="°",
                    numeric=True,
                    digits=2,
                    help_text="How far the crystal turns, which is not the sum of the tilts.",
                ),
                Column(
                    "margin_deg",
                    "Envelope margin",
                    units="°",
                    numeric=True,
                    digits=2,
                    help_text="How much tilt range is left over. Negative means out of reach.",
                ),
                Column(
                    "residual_deg",
                    "Off axis",
                    units="°",
                    numeric=True,
                    digits=2,
                    help_text="How far the target still is from the beam after this move.",
                ),
                Column("sigma_alpha_deg", "σα", units="°", numeric=True, digits=2),
                Column("sigma_beta_deg", "σβ", units="°", numeric=True, digits=2),
                Column(
                    "conditioning",
                    "Conditioning",
                    numeric=True,
                    digits=2,
                    help_text=(
                        "How much this move amplifies orientation error into tilt error. Large "
                        "means the two holder axes are nearly degenerate for this target."
                    ),
                ),
            ),
            rows=tuple(rows),
            caption=f"Routes from {current_text} to {target_text}.",
        ),
        data={
            "current_zone_axis": list(current_indices),
            "target_zone_axis": list(target_indices),
            "orbit_size": int(report.orbit_size),
            "reachable_orbit_size": int(report.reachable_orbit_size),
            "exact": exact,
            "nearest_approach_deg": (
                float(report.nearest_approach.residual_deg)
                if report.nearest_approach is not None
                else None
            ),
            "waypoints": [
                {
                    "indices": [
                        round(value) for value in np.asarray(waypoint.coordinates, dtype=float)
                    ],
                    "label": direction_label(
                        tuple(
                            round(value) for value in np.asarray(waypoint.coordinates, dtype=float)
                        ),
                        spec=spec,
                    ),
                }
                for waypoint in report.waypoints
            ]
            if report.waypoints
            else [],
            "envelope": {
                "alpha_limit_deg": alpha_limit,
                "beta_limit_deg": beta_limit,
            },
            "start": {
                "alpha_deg": float(request["alpha_deg"]),
                "beta_deg": float(request["beta_deg"]),
            },
            "describe": solutions[0].describe() if solutions else "",
        },
        inputs={
            "phase": spec.to_json(),
            "current_zone_axis": list(current_indices),
            "target_zone_axis": list(target_indices),
            "alpha_deg": float(request["alpha_deg"]),
            "beta_deg": float(request["beta_deg"]),
            "alpha_limit_deg": alpha_limit,
            "beta_limit_deg": beta_limit,
            "beam_rotation_deg": float(request["beam_rotation_deg"]),
            "orientation_uncertainty_deg": float(request["orientation_uncertainty_deg"]),
            "tolerance_deg": float(request["tolerance_deg"]),
            "allow_reverse": bool(request["allow_reverse"]),
        },
        notes=(
            *report.notes,
            "The tilts above hold for the stated rotation about the beam. Which member is "
            "nearest and how far the crystal must turn do not depend on that rotation; how the "
            "turn divides between alpha and beta does, and so does reachability. If the roll is "
            "not known, index a second pattern at a different tilt to fix it.",
        ),
        citations=(_CITATION_WILLIAMS,),
    )
    return result.to_json()


@REGISTRY.operation(
    "tem.zone_axis_atlas",
    title="Find the zone axes worth going to",
    summary="Nearby axes of this phase: pattern, angle, and whether the holder can get there.",
    help_text=(
        "The other half of tilt planning. Planning a tilt answers *can I reach the axis I named*; "
        "this answers *which axis should I name* — which is the question actually asked at the "
        "column, with the beam already down something and the specimen still uncharacterised.\n\n"
        "Each row is one symmetry-distinct zone-axis family, with four things that decide the "
        "choice. **How far** it is, measured to the nearest member of the family rather than to "
        "the one you typed, because they are all the same pattern. **How many members** it has: a "
        "family of twelve offers twelve chances that one of them is inside the holder's range. "
        "**How rich** its pattern is, as the number of reflections inside a fixed cut-off — a "
        "trip to a two-spot zone buys very little. **What it looks like**, as the n-fold symmetry "
        "you will recognise on the screen when you arrive, which is the first confirmation that "
        "you arrived where you meant to.\n\n"
        "Reachability is computed by the same planner the tilt panel uses, against the same holder "
        "envelope and rotation about the beam, so a row marked reachable here is reachable there."
    ),
    parameters=(
        phase_parameter(help_text="The phase whose zone axes to enumerate."),
        IndicesParameter(
            name="current_zone_axis",
            label="Current zone axis [uvw]",
            help_text="The axis on the beam now. Angles in the table are measured from it.",
            default=(0, 0, 1),
        ),
        NumberParameter(
            name="max_angle_deg",
            label="Search within",
            help_text=(
                "Ignore families farther than this from the current axis. 60° reaches every "
                "low-index cubic axis — ⟨110⟩ at 45° and ⟨111⟩ at 54.74° — while staying short "
                "of the far side of the stereographic triangle."
            ),
            units="°",
            default=60.0,
            minimum=1.0,
            maximum=90.0,
        ),
        NumberParameter(
            name="alpha_deg",
            label="Current alpha",
            help_text="The holder's primary tilt, as the stage reads now.",
            units="°",
            default=0.0,
            group="Stage",
            symbol="alpha_tilt",
            row="Stage tilt",
            field_width="short",
        ),
        NumberParameter(
            name="beta_deg",
            label="Current beta",
            help_text="The holder's secondary tilt, as the stage reads now.",
            units="°",
            default=0.0,
            group="Stage",
            symbol="beta_tilt",
            row="Stage tilt",
            field_width="short",
        ),
        NumberParameter(
            name="alpha_limit_deg",
            label="Alpha limit",
            help_text="The holder's alpha range, plus and minus.",
            units="°",
            default=30.0,
            minimum=1.0,
            maximum=90.0,
            group="Stage",
            row="Stage limits",
        ),
        NumberParameter(
            name="beta_limit_deg",
            label="Beta limit",
            help_text="The holder's beta range. Usually what makes a target unreachable.",
            units="°",
            default=20.0,
            minimum=1.0,
            maximum=90.0,
            group="Stage",
            row="Stage limits",
        ),
        NumberParameter(
            name="beam_rotation_deg",
            label="Rotation about the beam",
            help_text=(
                "How the crystal is rolled about the beam. It does not change which axes are "
                "near, but it does change how the move divides between alpha and beta, and "
                "therefore which rows come back reachable."
            ),
            units="°",
            default=0.0,
            group="Stage",
            field_width="short",
        ),
        IntegerParameter(
            name="max_index",
            label="Index limit",
            help_text=(
                "Largest |u|, |v| or |w| considered. 2 gives the axes a standard stereogram "
                "labels — ⟨100⟩, ⟨110⟩, ⟨111⟩, ⟨210⟩, ⟨211⟩, ⟨221⟩ — which is what a session "
                "normally uses. Raising it admits axes such as ⟨320⟩ and ⟨331⟩: nearer, but with "
                "sparse patterns that are harder to recognise and buy less information."
            ),
            default=2,
            minimum=1,
            maximum=5,
            advanced=True,
        ),
        IntegerParameter(
            name="limit",
            label="Rows",
            help_text="How many families to return, after ranking by distance.",
            default=12,
            minimum=1,
            maximum=40,
            advanced=True,
        ),
    ),
    returns="One row per zone-axis family, nearest first; the full atlas under `data`.",
    panel="tem",
    citations=(_CITATION_WILLIAMS, _CITATION_EDINGTON, _CITATION_HIRSCH),
    tags=("TEM", "zone axis", "atlas", "navigation", "tilt", "stage", "planning"),
)
def _zone_axis_atlas(request: dict[str, Any]) -> dict[str, Any]:
    from pytex.core.lattice import CrystalDirection, ZoneAxis
    from pytex.tem.atlas import zone_axis_atlas
    from pytex.tem.navigation import plan_tilt_to_zone_axis
    from pytex.tem.reconstruction import CurrentState
    from pytex.tem.stage import DoubleTiltStage, RectangularEnvelope, StagePosition

    spec, phase = phase_from_request(request["phase"])
    current_indices = tuple(request["current_zone_axis"])
    current_axis = ZoneAxis(indices=np.asarray(current_indices, dtype=int), phase=phase)
    limit = int(request["limit"])

    atlas = zone_axis_atlas(
        phase,
        current_zone_axis=current_axis,
        max_index=int(request["max_index"]),
        max_angle_deg=float(request["max_angle_deg"]),
        limit=limit,
    )

    alpha_limit = float(request["alpha_limit_deg"])
    beta_limit = float(request["beta_limit_deg"])
    stage = DoubleTiltStage(
        envelope=RectangularEnvelope(
            alpha_min_deg=-alpha_limit,
            alpha_max_deg=alpha_limit,
            beta_min_deg=-beta_limit,
            beta_max_deg=beta_limit,
        )
    )
    position = StagePosition(
        alpha_deg=float(request["alpha_deg"]), beta_deg=float(request["beta_deg"])
    )
    state = CurrentState.from_orientation(
        _orientation_with_axis_on_beam(
            phase, current_axis, position, roll_deg=float(request["beam_rotation_deg"])
        ),
        position,
        current_zone_axis=current_axis,
    )

    rows: list[dict[str, Any]] = []
    reachable_count = 0
    for entry in atlas.entries:
        indices = tuple(int(value) for value in entry.indices)
        row: dict[str, Any] = {
            "family": family_label(indices, spec=spec, family="direction"),
            "target": direction_label(indices, spec=spec),
            "angle_deg": float(entry.angle_from_current_deg),
            "family_size": int(entry.family_size),
            "reflections": int(entry.reflection_count),
            "symmetry": f"{entry.rotational_order}-fold",
            "verdict": "current axis",
            "reachable": False,
            "delta_alpha_deg": 0.0,
            "delta_beta_deg": 0.0,
            "travel_deg": 0.0,
            "margin_deg": float("nan"),
        }
        # A thousandth of a degree, not machine epsilon: the angle is an arccos
        # near 1, where the square-root behaviour turns 1e-16 of cosine error
        # into ~1e-6 of a degree — enough for the axis already on the beam to
        # miss a tighter test and be reported as somewhere worth tilting to.
        if entry.angle_from_current_deg > 1e-3:
            report = plan_tilt_to_zone_axis(
                state,
                CrystalDirection(coordinates=np.asarray(indices, dtype=float), phase=phase),
                stage,
            )
            solution = report.solutions[0] if report.solutions else report.nearest_approach
            if solution is None:
                row["verdict"] = "no solution"
            else:
                label, member = _member_label(solution, indices, spec)
                row["target"] = label
                # The same four verdicts the tilt panel reports, so a row here
                # and the plan it produces there cannot describe the same move
                # in two different vocabularies.
                row["verdict"] = str(solution.verdict)
                row["delta_alpha_deg"] = float(solution.delta_alpha_deg)
                row["delta_beta_deg"] = float(solution.delta_beta_deg)
                row["travel_deg"] = float(solution.travel_deg)
                row["margin_deg"] = float(solution.envelope_margin_deg)
                row["indices"] = member
                row["reachable"] = bool(report.solutions)
                if report.solutions:
                    reachable_count += 1
        row.setdefault("indices", list(indices))
        rows.append(row)

    if not rows:
        raise InvalidInputError(
            "No zone-axis family of this phase lies within the search angle.",
            field="max_angle_deg",
            hint="Widen the search angle, or raise the index limit to admit higher-index axes.",
        )

    current_text = direction_label(current_indices, spec=spec)
    candidates = [row for row in rows if row["verdict"] != "current axis"]
    nearest_reachable = next((row for row in candidates if row["reachable"]), None)
    result = AppResult(
        title=f"Zone axes near {current_text}",
        summary=(
            f"{len(candidates)} zone-axis families of {spec.name} lie within "
            f"{float(request['max_angle_deg']):g}° of {current_text}, of which {reachable_count} "
            f"are reachable within ±{alpha_limit:g}° alpha and ±{beta_limit:g}° beta. "
            + (
                f"The nearest reachable one is {nearest_reachable['target']} at "
                f"{nearest_reachable['angle_deg']:.2f}°, showing "
                f"{nearest_reachable['reflections']} reflections with "
                f"{nearest_reachable['symmetry']} symmetry."
                if nearest_reachable is not None
                else (
                    "None of them is reachable in one move from this position: tilt to the "
                    "closest partial approach, re-index there, and plan the rest from the new "
                    "orientation."
                )
            )
        ),
        table=ResultTable(
            columns=(
                Column("family", "Family"),
                Column(
                    "target",
                    "Nearest member",
                    help_text="The member of the family the holder would actually go to.",
                ),
                Column("angle_deg", "Angle", units="°", numeric=True, digits=2),
                Column(
                    "family_size",
                    "Members",
                    numeric=True,
                    help_text=(
                        "Symmetry-equivalent axes giving the same pattern. More members means "
                        "more chances one of them is inside the holder's range."
                    ),
                ),
                Column(
                    "reflections",
                    "Reflections",
                    numeric=True,
                    help_text=(
                        "Kinematic reflections inside 1.5 Å⁻¹. How much the pattern has to say."
                    ),
                ),
                Column(
                    "symmetry",
                    "Pattern",
                    help_text="Apparent rotational symmetry — what you will recognise on arrival.",
                ),
                Column("verdict", "Reachable"),
                Column("delta_alpha_deg", "Δα", units="°", numeric=True, digits=2),
                Column("delta_beta_deg", "Δβ", units="°", numeric=True, digits=2),
                Column("travel_deg", "Crystal rotation", units="°", numeric=True, digits=2),
                Column(
                    "margin_deg",
                    "Envelope margin",
                    units="°",
                    numeric=True,
                    digits=2,
                    help_text="Tilt range left over. Negative means out of reach.",
                ),
            ),
            rows=tuple(rows),
            caption=f"Zone-axis families of {spec.name} within reach of {current_text}.",
        ),
        data={
            "current_zone_axis": list(current_indices),
            "current_zone_axis_label": current_text,
            "entries": [entry.to_json() for entry in atlas.entries],
            "reachable_count": reachable_count,
            "envelope": {"alpha_limit_deg": alpha_limit, "beta_limit_deg": beta_limit},
            "start": {
                "alpha_deg": float(request["alpha_deg"]),
                "beta_deg": float(request["beta_deg"]),
            },
            "describe": atlas.describe(),
        },
        inputs={
            "phase": spec.to_json(),
            "current_zone_axis": list(current_indices),
            "max_angle_deg": float(request["max_angle_deg"]),
            "alpha_deg": float(request["alpha_deg"]),
            "beta_deg": float(request["beta_deg"]),
            "alpha_limit_deg": alpha_limit,
            "beta_limit_deg": beta_limit,
            "beam_rotation_deg": float(request["beam_rotation_deg"]),
            "max_index": int(request["max_index"]),
            "limit": limit,
        },
        notes=(
            "Reflection counts are kinematic and exclude double diffraction, so a real plate of a "
            "diamond-structure or hcp phase will show a few more spots than the count states.",
            "Angles between zone axes are fixed by the lattice and are independent of the holder, "
            "the rotation about the beam, and the calibration. Only the reachability columns "
            "depend on those.",
        ),
        citations=(_CITATION_WILLIAMS, _CITATION_HIRSCH),
    )
    return result.to_json()
