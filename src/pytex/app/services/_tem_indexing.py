"""Indexing a picked pattern, and fitting a lattice to the picks.

Registers ``tem.solve_pattern`` and ``tem.fit_lattice``. Private part of
:mod:`pytex.app.services.tem`, which imports it.
"""

from __future__ import annotations

from dataclasses import replace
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
    ObjectParameter,
)
from pytex.app.results import AppResult, Column, ResultTable
from pytex.app.services._tem_geometry import _calculated_overlay, _symmetry_angle_deg
from pytex.app.services._tem_inputs import (
    _CALIBRATION_PARAMETERS,
    _CITATION_EDINGTON,
    _CITATION_WILLIAMS,
    _picks,
    measured_pattern_from_picks,
)
from pytex.app.services.calculator import (
    direction_label,
    phase_parameter,
    plane_label,
)
from pytex.app.services.tem_derivation import indexing_derivation
from pytex.app.services.tem_figures import lattice_fit_figure, solve_figures


@REGISTRY.operation(
    "tem.solve_pattern",
    title="Index a diffraction pattern",
    summary="From picked spots to phase, zone axis, and an index for every spot.",
    help_text=(
        "Takes the spots you picked and works out which phase they belong to, which zone axis the "
        "beam is down, and the indices of every reflection — with the residual of each, the "
        "fraction of spots that were indexed, and the alternative solutions that were "
        "considered.\n\n"
        "**Pick the beam first.** The transmitted beam is not a reflection; it is the origin "
        "every spot is measured from, and an error in its position biases every d-spacing in the "
        "pattern.\n\n"
        "**The method is geometric.** Indexing uses the two shortest non-collinear spots as a "
        "seed, requires both their lengths to match a calculated pair within the length "
        "tolerance and their angle within the angle tolerance, and then projects every remaining "
        "spot. Intensities are never used, which is deliberate: kinematic intensities are "
        "unreliable in a real pattern and geometry alone is enough.\n\n"
        "**Every candidate carries its calculated pattern.** Superimposing what a solution "
        "*predicts* on what was *measured* turns accepting it into a judgement made by looking: a "
        "calculated pattern uniformly too large is a camera constant, one turned is a roll, one "
        "with rows the plate does not show is the wrong phase. The prediction is bounded by the "
        "index limit below, so a plate spot with no calculated node beside it means "
        "*check the index limit* before doubting the solution.\n\n"
        "**Read the verdict, not just the answer.** A pattern with two solutions of similar score "
        "is genuinely ambiguous, and the result says so. That usually means the zone axis is a "
        "high-symmetry one where two phases give the same spot arrangement, and the way out is a "
        "second pattern at a different tilt rather than a tighter tolerance."
    ),
    parameters=(
        phase_parameter(help_text="The phase to test the pattern against."),
        ObjectParameter(
            name="picks",
            label="Picked spots",
            help_text=(
                "The transmitted beam and the reflections, marked on the image. Click the direct "
                "beam first, then the spots."
            ),
            editor="spot-picker",
        ),
        *_CALIBRATION_PARAMETERS,
        NumberParameter(
            name="length_tolerance",
            label="Length tolerance",
            help_text=(
                "Fractional agreement required between a measured |g| and a calculated one. "
                "0.03 means 3 percent, which is realistic for a well-calibrated instrument; "
                "loosening it admits more solutions rather than better ones."
            ),
            default=0.03,
            minimum=0.001,
            maximum=0.3,
            advanced=True,
        ),
        NumberParameter(
            name="angle_tolerance_deg",
            label="Angle tolerance",
            help_text="Agreement required between the measured and calculated interspot angle.",
            units="°",
            default=2.0,
            minimum=0.1,
            maximum=15.0,
            advanced=True,
        ),
        IntegerParameter(
            name="max_index",
            label="Index limit",
            help_text="Largest |h|, |k| or |l| considered when matching.",
            default=4,
            minimum=1,
            maximum=8,
            advanced=True,
        ),
        NumberParameter(
            name="score_length_weight",
            label="Weight: d-spacing agreement",
            help_text=(
                "How much a d-spacing disagreement counts in the fused accuracy score. Sensitive "
                "to the camera constant, which is the one calibration that can be wrong while "
                "everything else stays self-consistent."
            ),
            default=1.0,
            minimum=0.0,
            maximum=10.0,
            group="Scoring",
            advanced=True,
        ),
        NumberParameter(
            name="score_angle_weight",
            label="Weight: angle agreement",
            help_text=(
                "How much an interspot-angle disagreement counts. Weighted above d-spacings by "
                "default because angles are calibration-free: a wrong camera constant scales "
                "every length and leaves every angle alone, so an angular disagreement is "
                "evidence about the crystallography rather than about the instrument."
            ),
            default=1.5,
            minimum=0.0,
            maximum=10.0,
            group="Scoring",
            advanced=True,
        ),
        NumberParameter(
            name="score_coverage_weight",
            label="Weight: spots explained",
            help_text=(
                "How much the fraction of picked spots indexed counts. Weighted highest by "
                "default: an unindexed spot is unexplained evidence, and precision on the others "
                "does not answer it."
            ),
            default=2.0,
            minimum=0.0,
            maximum=10.0,
            group="Scoring",
            advanced=True,
        ),
        NumberParameter(
            name="score_length_tolerance",
            label="Half-score d-spacing deviation",
            help_text=(
                "The relative d-spacing deviation that scores one half on its term. 0.02 is two "
                "percent, about what a well-calibrated instrument achieves."
            ),
            default=0.02,
            minimum=0.0001,
            maximum=0.5,
            group="Scoring",
            advanced=True,
        ),
        NumberParameter(
            name="score_angle_tolerance_deg",
            label="Half-score angle deviation",
            help_text=(
                "The angular deviation that scores one half on its term. One degree is roughly "
                "the precision of picking two spots and measuring the angle between them."
            ),
            units="deg",
            default=1.0,
            minimum=0.01,
            maximum=30.0,
            group="Scoring",
            advanced=True,
        ),
        IndicesParameter(
            name="expected_zone_axis",
            label="Check against axis [uvw]",
            help_text=(
                "Optional. If you already know which axis this pattern is down — a practice "
                "plate, a reference specimen, a pattern you have indexed before — give it here "
                "and the result states whether the indexing agrees, measuring the disagreement in "
                "degrees. The comparison is made up to symmetry, because a bcc [110] pattern is "
                "indistinguishable from a [101] one and calling that a mismatch would be wrong."
            ),
            required=False,
            advanced=True,
        ),
        ObjectParameter(
            name="second_phase",
            label="Second candidate phase",
            help_text=(
                "Optional. Give a second phase to have the solver choose between them — which is "
                "how a pattern is used to identify a precipitate rather than to confirm one."
            ),
            editor="phase",
            required=False,
        ),
    ),
    returns=(
        "One row per spot with its index and its d-spacing deviation; the scored, ranked "
        "solutions and their calculated patterns under `data`."
    ),
    panel="tem",
    documentation=DocumentationLink(
        "Ratio/angle indexing of measured SAED", "theory/saed_ratio_angle_indexing"
    ),
    citations=(_CITATION_WILLIAMS, _CITATION_EDINGTON),
    tags=("TEM", "SAED", "indexing", "solve", "zone axis", "pattern", "calibration", "score"),
)
def _solve_pattern(request: dict[str, Any]) -> dict[str, Any]:
    from pytex.diffraction.solving import solve_saed_pattern

    spec, phase = phase_from_request(request["phase"])
    phases = [phase]
    specs = [spec]
    if request.get("second_phase"):
        second_spec, second_phase = phase_from_request(request["second_phase"])
        phases.append(second_phase)
        specs.append(second_spec)

    pattern, centre, picks = measured_pattern_from_picks(request)
    report = solve_saed_pattern(
        pattern,
        phases,
        max_index=int(request["max_index"]),
        length_tolerance_relative=float(request["length_tolerance"]),
        angle_tolerance_deg=float(request["angle_tolerance_deg"]),
    )
    if not report.solutions:
        observed = pattern.d_spacings_angstrom()
        raise InvalidInputError(
            "No solution matches these spots within the tolerances.",
            field="picks",
            hint=(
                "Observed spacings are "
                + ", ".join(f"{value:.3f}" for value in sorted(observed, reverse=True)[:6])
                + " Å. If those look wrong for this phase the camera constant is the first thing "
                "to check; if they look right, loosen the length tolerance or raise the index "
                "limit."
            ),
        )
    from pytex.diffraction.solution_scoring import ScoringWeights, score_solution

    weights = ScoringWeights(
        length=float(request["score_length_weight"]),
        angle=float(request["score_angle_weight"]),
        coverage=float(request["score_coverage_weight"]),
        length_tolerance=float(request["score_length_tolerance"]),
        angle_tolerance_deg=float(request["score_angle_tolerance_deg"]),
    )
    measured_g = np.asarray(pattern.g_vectors_inv_angstrom(), dtype=float)
    scored = [
        (solution, score_solution(solution, measured_g, weights=weights))
        for solution in report.solutions
    ]
    # Rank by the fused score rather than by the solver own sort key. That key
    # orders by matched fraction then residual and is explicitly not a quality;
    # the score is one, it is the thing the user configured, and a list sorted
    # by something other than the number printed beside it would be a trap.
    ranked = sorted(scored, key=lambda item: -item[1].score)
    best, best_score = ranked[0]
    reordered = best is not report.solutions[0]

    spec_by_name = {item.name: item for item in specs}
    best_spec = spec_by_name.get(best.phase_name, spec)
    observed_d = np.asarray(pattern.d_spacings_angstrom(), dtype=float)
    rows: list[dict[str, Any]] = []
    assigned: dict[int, tuple[int, int, int]] = {}
    for spot in best.solved_spots:
        index = int(spot.measured_index)
        indices = tuple(int(value) for value in np.asarray(spot.hkl, dtype=int))
        if any(indices):
            assigned[index] = (indices[0], indices[1], indices[2])
        # `predicted_g_inv_angstrom` is the in-plane vector, not its length.
        predicted = float(np.linalg.norm(np.asarray(spot.predicted_g_inv_angstrom, dtype=float)))
        calculated_d = 1.0 / predicted if predicted > 0.0 else float("nan")
        rows.append(
            {
                "spot": index + 1,
                "hkl": plane_label(indices, spec=best_spec) if any(indices) else "—",
                "d_observed": float(observed_d[index]),
                "d_calculated": calculated_d,
                "d_deviation_percent": (
                    100.0 * (observed_d[index] - calculated_d) / calculated_d
                    if calculated_d > 0.0
                    else float("nan")
                ),
                "residual": float(spot.residual_inv_angstrom),
                "x": picks[index]["x"],
                "y": picks[index]["y"],
            }
        )
    rows.sort(key=lambda row: int(row["spot"]))

    zone_indices = tuple(int(value) for value in np.asarray(best.zone_axis.indices, dtype=int))
    zone_text = direction_label(zone_indices, spec=best_spec)
    alternatives = [
        {
            "phase": solution.phase_name,
            # `PatternSolution.zone_axis_label` is the solver's own three-index
            # rendering. Everything the user sees elsewhere goes through
            # `direction_label`, which writes four indices for a hexagonal phase,
            # and a candidate list that says [010] beside a title reading
            # [1̄21̄0] is describing the same axis in two notations.
            "zone_axis": direction_label(
                tuple(int(value) for value in np.asarray(solution.zone_axis.indices, dtype=int)),
                spec=spec_by_name.get(solution.phase_name, spec),
            ),
            "zone_axis_indices": [
                int(value) for value in np.asarray(solution.zone_axis.indices, dtype=int)
            ],
            # Each candidate carries its own orientation, not only the best one:
            # accepting a candidate is a judgement, and everything drawn from the
            # accepted solution — the Kikuchi overlay above all — needs the
            # orientation of the one that was accepted.
            "crystal_to_pattern": [
                float(value)
                for value in np.asarray(solution.orientation.as_matrix(), dtype=float).reshape(-1)
            ],
            "matched_spots": round(solution.matched_fraction * solution.measured_spot_count),
            "matched_fraction": float(solution.matched_fraction),
            "mean_residual_inv_angstrom": float(solution.mean_residual_inv_angstrom),
            "score": float(item.score),
            "length_agreement": float(item.length_agreement),
            "angle_agreement": float(item.angle_agreement),
            "coverage_agreement": float(item.coverage_agreement),
            "rms_relative_length_deviation": float(item.rms_relative_length_deviation),
            "rms_angle_deviation_deg": float(item.rms_angle_deviation_deg),
            # Everything the browser needs to draw this candidate over the
            # measured pattern, so accepting a solution can be a judgement made
            # by looking rather than by reading a residual column.
            "overlay": _calculated_overlay(
                spec_by_name.get(solution.phase_name, spec),
                solution,
                request=request,
                centre=centre,
            ),
            "describe": item.describe(),
        }
        for solution, item in ranked
    ]
    conclusive = bool(report.is_conclusive)
    notes: list[str] = []
    check: dict[str, Any] | None = None
    if request.get("expected_zone_axis"):
        expected = tuple(int(value) for value in request["expected_zone_axis"])
        deviation = _symmetry_angle_deg(phase, expected, zone_indices)
        expected_text = direction_label(expected, spec=best_spec)
        # Half a degree is the same tolerance the tilt planner treats as
        # on-axis; anything inside it is the same zone, differently rounded.
        matched = deviation <= 0.5
        check = {
            "expected": list(expected),
            "expected_label": expected_text,
            "deviation_deg": deviation,
            "correct": matched,
        }
        notes.append(
            (
                f"This agrees with the expected axis {expected_text}, up to symmetry — the two "
                f"differ by {deviation:.3f}°."
            )
            if matched
            else (
                f"This does *not* agree with the expected axis {expected_text}: the indexed axis "
                f"is {deviation:.2f}° away from it, which is more than a rounding difference. "
                "Check the beam pick first — an error there biases every d-spacing — then the "
                "camera constant, then whether every picked spot really is a reflection."
            )
        )
    if reordered:
        notes.append(
            "The accuracy score puts a different solution first than the solver ordering does. "
            "The two ask different questions - the solver ranks by how many spots were indexed "
            "and how tightly, the score weighs d-spacings, angles and coverage by the policy you "
            "set - and a disagreement between them is a sign the pattern does not settle the "
            "answer on its own."
        )
    if not conclusive:
        notes.append(
            "Two or more solutions score similarly, so this pattern does not identify the phase "
            "or the axis on its own. Record a second pattern at a different tilt: two zone axes "
            "settle what one cannot."
        )
    if best.unindexed_spot_indices:
        notes.append(
            f"{len(best.unindexed_spot_indices)} spot(s) were not indexed. Double diffraction, a "
            "second phase, or a misplaced pick are the usual causes, in that order."
        )

    result = AppResult(
        title=f"{best.phase_name} down {zone_text}",
        summary=(
            f"The pattern indexes as {best.phase_name} with the beam along {zone_text}. "
            f"{len(rows)} of {best.measured_spot_count} picked spots were indexed "
            f"({best.matched_fraction * 100:.0f}%), with a mean residual of "
            f"{best.mean_residual_inv_angstrom:.4f} Å⁻¹. "
            + (
                "No competing solution comes close, so the answer is unambiguous."
                if conclusive
                else "The answer is not unambiguous — see the note below."
            )
        ),
        table=ResultTable(
            columns=(
                Column("spot", "Spot", numeric=True),
                Column("hkl", "Index"),
                Column("d_observed", "d measured", units="Å", numeric=True, digits=4),
                Column("d_calculated", "d calculated", units="Å", numeric=True, digits=4),
                Column(
                    "d_deviation_percent",
                    "Δd",
                    units="%",
                    numeric=True,
                    digits=2,
                    help_text=(
                        "Measured minus calculated, as a percentage. The same sign on every spot "
                        "is the signature of a wrong camera constant rather than a wrong indexing."
                    ),
                ),
                Column(
                    "residual",
                    "Residual",
                    units="Å⁻¹",
                    numeric=True,
                    digits=5,
                    help_text="Distance in reciprocal space between the measured and indexed spot.",
                ),
                Column("x", "x", numeric=True, digits=2),
                Column("y", "y", numeric=True, digits=2),
            ),
            rows=tuple(rows),
            caption=f"Indexed spots of {best.phase_name} down {zone_text}.",
        ),
        data={
            "phase_name": best.phase_name,
            "zone_axis": list(zone_indices),
            "zone_axis_label": zone_text,
            "crystal_to_pattern": np.asarray(best.orientation.as_matrix(), dtype=float)
            .reshape(-1)
            .tolist(),
            "matched_fraction": float(best.matched_fraction),
            "mean_residual_inv_angstrom": float(best.mean_residual_inv_angstrom),
            "max_residual_inv_angstrom": float(best.max_residual_inv_angstrom),
            "unindexed_spots": [int(value) + 1 for value in best.unindexed_spot_indices],
            "seed_spots": [int(value) + 1 for value in best.seed_spot_indices],
            "alternatives": alternatives,
            "score": best_score.to_json(),
            "reordered_by_score": reordered,
            "conclusive": conclusive,
            "check": check,
            "centre": list(centre),
            "describe": report.describe(),
        },
        inputs={
            "phase": spec.to_json(),
            "second_phase": specs[1].to_json() if len(specs) > 1 else None,
            "picks": {"centre": list(centre), "spots": picks},
            "units": request["units"],
            "camera_constant_mm_angstrom": request.get("camera_constant_mm_angstrom"),
            "pixel_size_mm": request.get("pixel_size_mm"),
            "length_tolerance": float(request["length_tolerance"]),
            "angle_tolerance_deg": float(request["angle_tolerance_deg"]),
            "max_index": int(request["max_index"]),
            "score_length_weight": float(request["score_length_weight"]),
            "score_angle_weight": float(request["score_angle_weight"]),
            "score_coverage_weight": float(request["score_coverage_weight"]),
            "score_length_tolerance": float(request["score_length_tolerance"]),
            "score_angle_tolerance_deg": float(request["score_angle_tolerance_deg"]),
            "expected_zone_axis": (
                list(request["expected_zone_axis"]) if request.get("expected_zone_axis") else None
            ),
        },
        notes=notes,
        citations=(_CITATION_WILLIAMS, _CITATION_EDINGTON),
    )
    phase_by_name = {item.name: candidate for item, candidate in zip(specs, phases, strict=True)}
    result = replace(
        result,
        figures=solve_figures(rows, alternatives, best_label=f"{best.phase_name} {zone_text}"),
        stages=indexing_derivation(
            phase=phase_by_name.get(best.phase_name, phase),
            measured_g=measured_g,
            assigned=assigned,
            seeds=[int(value) for value in best.seed_spot_indices],
            zone_label=zone_text,
            camera_constant=(
                float(request["camera_constant_mm_angstrom"])
                if request.get("camera_constant_mm_angstrom")
                else None
            ),
            pixel_size_mm=(
                float(request["pixel_size_mm"]) if request.get("pixel_size_mm") else None
            ),
            units=str(request["units"]),
            plane_text=lambda indices: plane_label(
                tuple(int(value) for value in indices), spec=best_spec, style="unicode"
            ),
        ),
    )
    return result.to_json()


@REGISTRY.operation(
    "tem.fit_lattice",
    title="Fit a lattice to the picks",
    summary="Refine the beam centre from the spots, and show which picks do not belong.",
    help_text=(
        "A zone-axis pattern is a plane of the reciprocal lattice, so its spots lie on a "
        "two-dimensional lattice. Imposing that — before any phase, camera constant or zone axis "
        "enters — buys two things.\n\n"
        "**The beam centre stops being a guess.** Picking the transmitted beam by eye is the "
        "largest avoidable error in the whole workflow: it biases every d-spacing at once, and it "
        "does so while leaving the pattern self-consistent, so the result is a plausible answer "
        "for the wrong material rather than an obvious failure. But four or more spots give more "
        "equations than unknowns, so the centre can be *solved for* instead of clicked.\n\n"
        "**A mis-picked spot becomes visible.** The fitted lattice is drawn over the pattern; a "
        "spot clicked one node out, or clicked on a dust particle, stops matching the grid. That "
        "is a judgement anyone makes instantly from a picture, and slowly from residuals.\n\n"
        "**This is geometry, not indexing.** A good fit says the picks are consistent with some "
        "lattice, which is necessary for a correct indexing and nowhere near sufficient. It does "
        "not know what phase this is and cannot tell you.\n\n"
        "Two limits are worth knowing. A centre wrong by an exact lattice vector is undetectable "
        "here — every spot is still an exact node — and what identifies the transmitted beam is "
        "that it is the brightest thing on the plate. And a centre more than half a spacing out "
        "cannot be refined without changing which node the origin is, so the fit is held there and "
        "says so."
    ),
    parameters=(
        ObjectParameter(
            name="picks",
            label="Picked spots",
            help_text=(
                "The transmitted beam and the reflections. The beam is the starting point for the "
                "refinement, not the answer."
            ),
            editor="spot-picker",
        ),
        BooleanParameter(
            name="refine_centre",
            label="Refine the beam centre",
            help_text=(
                "Solve for the centre along with the lattice. Turn it off to hold a centre "
                "established another way — a measured beam-stop position, for instance."
            ),
            default=True,
        ),
        NumberParameter(
            name="inlier_fraction",
            label="Pick tolerance",
            help_text=(
                "How close a click must land to a lattice node to count as that node, as a "
                "fraction of the shortest separation between two picked spots. It stands in for "
                "picking precision: 0.04 is a few pixels on a typical plate."
            ),
            default=0.04,
            minimum=0.001,
            maximum=0.5,
            advanced=True,
        ),
        IntegerParameter(
            name="node_limit",
            label="Overlay extent",
            help_text="Largest lattice index drawn in the overlay, in each direction.",
            default=6,
            minimum=1,
            maximum=20,
            advanced=True,
        ),
        NumberParameter(
            name="frame_width",
            label="Frame width",
            help_text="Image width, so the overlay carries no nodes outside the picture.",
            default=1024.0,
            minimum=1.0,
            required=False,
            advanced=True,
            row="Frame size",
            field_width="short",
        ),
        NumberParameter(
            name="frame_height",
            label="Frame height",
            help_text="Image height, so the overlay carries no nodes outside the picture.",
            default=1024.0,
            minimum=1.0,
            required=False,
            advanced=True,
            row="Frame size",
            field_width="short",
        ),
    ),
    returns="One row per picked spot with its lattice node and residual; the overlay under `data`.",
    panel="tem",
    documentation=DocumentationLink(
        "Planar lattice fit and spot error minimization",
        "theory/lattice_fit_and_solution_scoring",
    ),
    citations=(_CITATION_WILLIAMS, _CITATION_EDINGTON),
    tags=("TEM", "SAED", "lattice", "centre", "refine", "picks", "overlay"),
)
def _fit_lattice(request: dict[str, Any]) -> dict[str, Any]:
    from pytex.diffraction.lattice_fit import fit_planar_lattice

    centre, picks = _picks(request.get("picks"))
    positions = np.asarray([[spot["x"], spot["y"]] for spot in picks], dtype=float)
    try:
        fit = fit_planar_lattice(
            positions,
            centre,
            refine_centre=bool(request["refine_centre"]),
            inlier_fraction=float(request["inlier_fraction"]),
        )
    except ValueError as error:
        raise InvalidInputError(
            str(error),
            field="picks",
            hint=(
                "A lattice needs two directions. Pick at least one spot off the row you already "
                "have, and check that the transmitted beam was marked first."
            ),
        ) from error

    rows = [
        {
            "spot": spot.index + 1,
            "node": f"({spot.lattice_indices[0]}, {spot.lattice_indices[1]})",
            "x": float(spot.position[0]),
            "y": float(spot.position[1]),
            "predicted_x": float(spot.predicted[0]),
            "predicted_y": float(spot.predicted[1]),
            "residual": float(spot.residual),
            "verdict": "on the lattice" if spot.inlier else "off the lattice",
        }
        for spot in fit.spots
    ]
    # The two basis vectors, aimed at the picks that actually generate them.
    #
    # Pointing the arrow at the *picked spot* rather than at the ideal node is
    # the whole value of drawing it: the arrow then moves with the spot as it is
    # adjusted, and the gap between where it lands and where the lattice says it
    # should be is visible directly. When no pick sits on a unit node — the user
    # picked only second-order reflections, say — the ideal node is used instead
    # and the row says so, because an arrow to a spot that is not there would be
    # a lie about which pick is driving the fit.
    by_node = {spot.lattice_indices: spot for spot in fit.spots}
    basis_vectors: list[dict[str, Any]] = []
    for label, node, opposite in (("a", (1, 0), (-1, 0)), ("b", (0, 1), (0, -1))):
        spot = by_node.get(node)
        sense = 1
        if spot is None:
            spot = by_node.get(opposite)
            sense = -1
        row = 0 if label == "a" else 1
        ideal = np.asarray(fit.centre, dtype=float) + sense * np.asarray(fit.basis[row])
        tip = np.asarray(spot.position, dtype=float) if spot is not None else ideal
        basis_vectors.append(
            {
                "label": label if sense > 0 else f"-{label}",
                "from": [float(value) for value in fit.centre],
                "to": [float(tip[0]), float(tip[1])],
                "length": float(np.linalg.norm(tip - np.asarray(fit.centre, dtype=float))),
                "spot": (spot.index + 1) if spot is not None else None,
                "on_a_pick": spot is not None,
            }
        )

    bounds = (
        float(request["frame_width"]) if request.get("frame_width") else None,
        float(request["frame_height"]) if request.get("frame_height") else None,
    )
    nodes = fit.node_positions(
        max_index=int(request["node_limit"]),
        bounds=(bounds[0], bounds[1]) if bounds[0] and bounds[1] else None,
    )
    short, long_ = fit.basis_lengths

    result = AppResult(
        title="Lattice fitted to the picks",
        summary=(
            f"The {len(fit.spots)} picked spots fit a lattice with sides of {short:.1f} and "
            f"{long_:.1f} picking units at {fit.basis_angle_deg:.2f} degrees, explaining "
            f"{fit.inlier_count} of them to an r.m.s. of {fit.rms_residual:.2f} units. "
            + (
                f"The transmitted beam is held where it was picked, at ({fit.centre[0]:.1f}, "
                f"{fit.centre[1]:.1f})."
                if not fit.centre_refined
                else (
                    f"The transmitted beam refines to ({fit.centre[0]:.1f}, {fit.centre[1]:.1f}), "
                    f"{fit.centre_shift:.1f} units from where it was picked."
                    if fit.centre_shift > 0.05
                    else "The transmitted beam is already where the spots say it should be."
                )
            )
        ),
        table=ResultTable(
            columns=(
                Column("spot", "Spot", numeric=True),
                Column(
                    "node",
                    "Lattice node",
                    help_text="Which (m, n) node of the fitted lattice this pick was assigned to.",
                ),
                Column("x", "x", numeric=True, digits=1),
                Column("y", "y", numeric=True, digits=1),
                Column("predicted_x", "Node x", numeric=True, digits=1),
                Column("predicted_y", "Node y", numeric=True, digits=1),
                Column(
                    "residual",
                    "Residual",
                    numeric=True,
                    digits=2,
                    help_text="Distance from the pick to its node, in picking units.",
                ),
                Column("verdict", "Verdict"),
            ),
            rows=tuple(rows),
            caption="Every pick, and the lattice node it was assigned to.",
        ),
        data={
            "fit": fit.to_json(),
            "centre": [float(value) for value in fit.centre],
            "supplied_centre": [float(value) for value in fit.supplied_centre],
            "centre_shift": float(fit.centre_shift),
            # Whether `centre` is a measurement or an echo of the click. The
            # overlay draws the grid from it and the panel offers to adopt it, so
            # a caller that cannot tell the two apart will present a clicked
            # position as a refined one — which is the misreading this whole
            # operation exists to prevent.
            "centre_refined": bool(fit.centre_refined),
            "nodes": [
                {"x": float(row[0]), "y": float(row[1]), "m": int(row[2]), "n": int(row[3])}
                for row in nodes
            ],
            "basis_vectors": basis_vectors,
            "outliers": [spot.index + 1 for spot in fit.outliers],
            "describe": fit.describe(),
        },
        inputs={
            "picks": {"centre": list(centre), "spots": picks},
            "refine_centre": bool(request["refine_centre"]),
            "inlier_fraction": float(request["inlier_fraction"]),
        },
        notes=(
            *fit.notes,
            "This is geometry, not indexing: a lattice that fits says the picks are mutually "
            "consistent, which is necessary for a correct indexing and far from sufficient.",
        ),
        citations=(_CITATION_WILLIAMS, _CITATION_EDINGTON),
    )
    result = replace(
        result,
        figures=(
            lattice_fit_figure(
                rows,
                centre=[float(value) for value in fit.centre],
                rms=float(fit.rms_residual),
            ),
        ),
    )
    return result.to_json()
