# ruff: noqa: RUF001
"""The staged report of a phase identification: cell search, matches and scores.

Private part of :mod:`pytex.app.services.xrd`, which imports it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from pytex.app.results import (
    Column,
    ResultMetric,
    ResultStage,
    ResultTable,
)
from pytex.app.services._xrd_stages import (
    _STAGE_PEAK_COLUMNS,
    _peak_stage_rows,
    _powder_label,
    _scan_stage,
)
from pytex.diffraction.xrd import RadiationSpec
from pytex.diffraction.xrd_measurement import MeasuredPowderPattern

_CRITERION_LABELS = {
    "explained_intensity_fraction": "Intensity explained",
    "completeness": "Lines seen",
    "position_score": "Position",
    "intensity_agreement": "Intensity agreement",
}


_STAGE_CELL_SEARCH_COLUMNS = (
    Column("phase_name", "Candidate"),
    Column(
        "cell_dilation_percent",
        "Cell dilation",
        units="%",
        numeric=True,
        digits=3,
        help_text="Uniform scale applied to the candidate's cell before matching, minus one.",
    ),
    Column(
        "at_edge",
        "At the search limit",
        help_text="A dilation at the limit means the candidate had to be stretched to fit.",
    ),
    Column("indexed", "Peaks indexed"),
)


_STAGE_MATCH_COLUMNS = (
    Column("hkl_label", "Reflection"),
    Column("two_theta_observed_deg", "2θ observed", units="°", numeric=True, digits=4),
    Column("two_theta_calculated_deg", "2θ calculated", units="°", numeric=True, digits=4),
    Column("delta_mdeg", "Δ2θ", units="m°", numeric=True, digits=1),
    Column(
        "intensity_observed",
        "I observed",
        numeric=True,
        digits=3,
        help_text="Integrated intensity relative to the strongest indexed peak.",
    ),
    Column(
        "intensity_calculated",
        "I calculated",
        numeric=True,
        digits=3,
        help_text="Calculated relative intensity of the reflection.",
    ),
)


_STAGE_SCORE_COLUMNS = (
    Column("rank", "Rank", numeric=True),
    Column("phase_name", "Candidate"),
    *(
        Column(
            f"from_{name}",
            f"From {label.lower()}",
            numeric=True,
            digits=3,
            help_text=(
                "This criterion's weighted contribution to the score: weight × value, divided by "
                "the total weight of the criteria defined for this candidate."
            ),
        )
        for name, label in _CRITERION_LABELS.items()
    ),
    Column("score", "Score", numeric=True, digits=3),
)


def _cell_search_rows(
    candidates: list[Any], search: float
) -> tuple[list[dict[str, Any]], int]:
    """Each candidate's cell dilation, whether it hit the search limit, and what it indexed.

    Returns the rows and the number of indexed candidates stretched to the limit.
    """

    cell_rows = []
    at_edge_count = 0
    for candidate in candidates:
        dilation = float(candidate.cell_scale) - 1.0
        at_edge = search > 0.0 and abs(dilation) >= 0.98 * search
        if at_edge and candidate.indexing is not None:
            at_edge_count += 1
        unindexed = 0 if candidate.indexing is None else len(candidate.indexing.unindexed_peaks)
        cell_rows.append(
            {
                "phase_name": candidate.phase_name,
                "cell_dilation_percent": 100.0 * dilation,
                "at_edge": "yes" if at_edge else "no",
                "indexed": (
                    candidate.rejection
                    if candidate.indexing is None
                    else f"{candidate.indexed_count} of {candidate.indexed_count + unindexed}"
                ),
            }
        )
    return cell_rows, at_edge_count


def _match_stage(key: str, title: str, candidate: Any, *, spec: Any) -> ResultStage:
    """One indexed candidate's assignment of the measured peaks, reflection by reflection."""

    indexing = candidate.indexing
    reflections = list(indexing.reflections)
    strongest = max(
        (float(item.peak.integrated_intensity) for item in reflections), default=0.0
    )
    unindexed = [float(peak.two_theta_deg) for peak in indexing.unindexed_peaks]
    merit_m, count_m = indexing.figure_of_merit_m()
    summary = (
        f"{candidate.phase_name} indexed {indexing.indexed_count} of "
        f"{indexing.indexed_count + len(unindexed)} peaks within "
        f"±{indexing.tolerance_deg:.3f}°, with a mean |Δ2θ| of "
        f"{1000.0 * indexing.mean_absolute_delta_two_theta_deg:.1f} m° and de Wolff "
        f"M_{count_m} = {merit_m:.1f}."
    )
    if unindexed:
        summary += (
            " Unindexed: " + ", ".join(f"{value:.3f}°" for value in unindexed) + "."
        )
    if candidate.strongest_unobserved_relative_intensity > 0.0:
        summary += (
            f" The strongest predicted line that was not observed has "
            f"{100.0 * candidate.strongest_unobserved_relative_intensity:.0f} % relative "
            "intensity."
        )
    return ResultStage(
        key=key,
        title=title,
        summary=summary,
        metrics=(
            ResultMetric("Peaks indexed", int(indexing.indexed_count)),
            ResultMetric("Peaks unindexed", len(unindexed)),
            ResultMetric(
                "Strongest unexplained peak",
                100.0 * float(candidate.strongest_unexplained_fraction),
                "% of strongest",
                "Near 100 % means the most prominent feature of the scan is unexplained.",
            ),
            ResultMetric(
                "Strongest unobserved line",
                100.0 * float(candidate.strongest_unobserved_relative_intensity),
                "% relative",
                "A strong predicted line that is absent argues against the candidate.",
            ),
            ResultMetric(f"de Wolff M_{count_m}", float(merit_m)),
        ),
        table=ResultTable(
            columns=_STAGE_MATCH_COLUMNS,
            rows=tuple(
                {
                    "hkl_label": _powder_label(item.miller_indices, spec=spec),
                    "two_theta_observed_deg": float(item.peak.two_theta_deg),
                    "two_theta_calculated_deg": float(item.two_theta_calculated_deg),
                    "delta_mdeg": 1000.0 * float(item.delta_two_theta_deg),
                    "intensity_observed": (
                        float(item.peak.integrated_intensity) / strongest
                        if strongest > 0.0
                        else 0.0
                    ),
                    "intensity_calculated": float(item.relative_intensity_calculated),
                }
                for item in reflections
            ),
            caption=f"How {candidate.phase_name}'s dilated cell accounts for the peaks.",
        ),
        explanation=(
            "Peaks are assigned one-to-one to calculated reflections within the tolerance, "
            "after the cell dilation of the previous stage. Δ2θ that scatters about zero is "
            "a good match; a trend with angle means the cell or a zero error is still off. "
            "Compare the two intensity columns row by row: preferred orientation moves "
            "intensities without moving positions, so disagreement there is weaker evidence "
            "than a missing strong line."
        ),
        status="warning" if unindexed else "ok",
    )


def _score_rows(candidates: list[Any]) -> list[dict[str, Any]]:
    """Each candidate's weighted contribution per criterion; undefined criteria left empty."""

    score_rows = []
    for position, candidate in enumerate(candidates, start=1):
        criteria = dict(candidate.criteria)
        defined = {
            name: value for name, value in criteria.items() if np.isfinite(value)
        }
        total_weight = sum(float(candidate.weights[name]) for name in defined)
        row: dict[str, Any] = {"rank": position, "phase_name": candidate.phase_name}
        for name in _CRITERION_LABELS:
            if candidate.indexing is None or name not in defined or total_weight <= 0.0:
                row[f"from_{name}"] = None
            else:
                row[f"from_{name}"] = (
                    float(candidate.weights[name]) * float(defined[name]) / total_weight
                )
        row["score"] = float(candidate.score)
        score_rows.append(row)
    return score_rows


def _identification_stages(
    *,
    request: Mapping[str, Any],
    measured: MeasuredPowderPattern,
    generated: bool,
    radiation: RadiationSpec,
    spec: Any,
    identification: Any,
    table: Any,
) -> tuple[ResultStage, ...]:
    """Report every step of a phase identification as its own stage.

    Detection, the per-candidate cell search, the assignment of the leading
    candidates, the criterion-by-criterion scores, and the decision against its
    thresholds. The ranking alone cannot say whether a candidate lost on its
    cell, its centring or its intensities; the stages can.
    """

    stages: list[ResultStage] = [
        _scan_stage(
            request=request,
            measured=measured,
            generated=generated,
            radiation=radiation,
            displacement=None,
        )
    ]
    peaks = list(table)
    prominence = float(request["prominence_sigma"])
    floor = float(request["minimum_two_theta_deg"])
    stages.append(
        ResultStage(
            key="peaks",
            title="2. Peak detection and profile fitting",
            summary=(
                f"{len(peaks)} converged peak fits were kept above {prominence:g} robust noise "
                "standard deviations"
                + (f" and above {floor:.2f}° 2θ" if floor > 0.0 else "")
                + ". Every candidate is judged against this one list, so a missed or spurious "
                "peak affects all of them alike."
            ),
            metrics=(
                ResultMetric("Peaks kept", len(peaks)),
                ResultMetric("Detection threshold", prominence, "σ"),
                ResultMetric("Angular floor", floor, "°"),
                ResultMetric(
                    "Total integrated intensity",
                    float(np.sum(table.integrated_intensity)) if peaks else 0.0,
                ),
            ),
            table=ResultTable(
                columns=_STAGE_PEAK_COLUMNS,
                rows=_peak_stage_rows(peaks),
                caption="The measured lines every candidate is scored against.",
            ),
            explanation=(
                "Peaks are found by a width-matched Ricker filter on the variance-stabilized "
                "scan and each is fitted with a pseudo-Voigt on a linear local background; only "
                "converged fits are kept. The integrated intensity of each peak is what the "
                "'intensity explained' criterion sums, so a background ripple promoted to a peak "
                "lowers every candidate's score, and a weak line lost below the threshold can "
                "hide a second phase."
            ),
            status="warning" if len(peaks) < 3 else "ok",
        )
    )

    candidates = list(identification.candidates)
    search = float(request["cell_scale_range"])
    cell_rows, at_edge_count = _cell_search_rows(candidates, search)
    stages.append(
        ResultStage(
            key="cell_search",
            title="3. Cell dilation search",
            summary=(
                (
                    f"Each candidate's cell was scaled uniformly within ±{100.0 * search:.2f} % "
                    "to place its lines best before matching."
                    if search > 0.0
                    else "No cell dilation was searched: every candidate was matched at its "
                    "tabulated cell."
                )
                + (
                    f" {at_edge_count} indexed candidate"
                    f"{'s' if at_edge_count != 1 else ''} reached the limit of the search."
                    if at_edge_count
                    else ""
                )
            ),
            metrics=(ResultMetric("Search half-range", 100.0 * search, "%"),),
            table=ResultTable(columns=_STAGE_CELL_SEARCH_COLUMNS, rows=tuple(cell_rows)),
            explanation=(
                "A tabulated cell belongs to someone else's specimen; a real solid solution, "
                "temperature or residual stress shifts it by a fraction of a per cent, which "
                "displaces back-reflection lines by more than any sensible tolerance. The search "
                "tries a grid of uniform scales and keeps the one minimizing the total "
                "tolerance-clipped distance from each measured peak to its nearest calculated "
                "line. A uniform scale preserves every ratio of d spacings, so it cannot make a "
                "wrong structure fit; a dilation at the limit of the range, however, means the "
                "candidate was stretched as far as allowed and should be read with suspicion."
            ),
            status="warning" if at_edge_count else "ok",
        )
    )

    indexed = [candidate for candidate in candidates if candidate.indexing is not None]
    if indexed:
        stages.append(
            _match_stage(
                "best_match", "4. Assignment of the leading candidate", indexed[0], spec=spec
            )
        )
    if len(indexed) > 1:
        stages.append(
            _match_stage(
                "runner_up_match", "5. Assignment of the runner-up", indexed[1], spec=spec
            )
        )

    weights = dict(candidates[0].weights) if candidates else {}
    score_rows = _score_rows(candidates)
    number = len(stages) + 1
    weighting = str(request.get("weighting", "standard"))
    best = identification.best
    stages.append(
        ResultStage(
            key="scoring",
            title=f"{number}. Criterion scores",
            summary=(
                f"Scores combine four criteria with the '{weighting}' weighting ("
                + ", ".join(
                    f"{_CRITERION_LABELS[name].lower()} {100.0 * float(value):.0f} %"
                    for name, value in weights.items()
                )
                + f"). {best.phase_name} leads at {best.score:.3f}."
            ),
            metrics=tuple(
                ResultMetric(f"Weight: {_CRITERION_LABELS[name]}", float(value))
                for name, value in weights.items()
            ),
            table=ResultTable(
                columns=_STAGE_SCORE_COLUMNS,
                rows=tuple(score_rows),
                caption=(
                    "Each criterion's weighted contribution; the contributions sum to the score."
                ),
            ),
            explanation=(
                "Intensity explained is the share of the measured integrated intensity carried "
                "by the peaks the candidate indexed. Lines seen is the share of the candidate's "
                "own strong reflections inside the scan that were observed — the criterion that "
                "separates two cells differing only by a centring. Position is "
                "1 − mean|Δ2θ| / tolerance. Intensity agreement is one minus the Bray–Curtis "
                "dissimilarity of observed and calculated relative intensities. A criterion that "
                "cannot be measured for a candidate — intensity agreement with fewer than two "
                "indexed lines — is left out and the remaining weights renormalized, rather than "
                "counted as a failure. Read which column a losing candidate falls short in: "
                "position points to the wrong cell size, lines seen to the wrong centring or "
                "basis, intensity explained to a phase that is missing from the list."
            ),
        )
    )

    runner = identification.runner_up
    stages.append(
        ResultStage(
            key="decision",
            title=f"{number + 1}. Decision",
            summary=(
                f"The best score {best.score:.3f} "
                + (
                    "reaches"
                    if identification.is_conclusive
                    else "falls short of"
                )
                + f" the {identification.minimum_score:.2f} threshold"
                + (
                    ""
                    if runner is None
                    else f", and leads {runner.phase_name} by {identification.margin:.3f} "
                    f"against a required margin of {identification.decisive_margin:.3f}"
                )
                + ". The identification is "
                + (
                    "conclusive and decisive."
                    if identification.is_conclusive and identification.is_decisive
                    else "conclusive but not decisive."
                    if identification.is_conclusive
                    else "not conclusive."
                )
            ),
            metrics=(
                ResultMetric("Best score", float(best.score)),
                ResultMetric("Minimum score", float(identification.minimum_score)),
                ResultMetric(
                    "Runner-up score", None if runner is None else float(runner.score)
                ),
                ResultMetric("Margin", float(identification.margin)),
                ResultMetric("Required margin", float(identification.decisive_margin)),
                ResultMetric("Conclusive", bool(identification.is_conclusive)),
                ResultMetric("Decisive", bool(identification.is_decisive)),
            ),
            explanation=(
                "Conclusive means the best candidate explains the pattern well enough to be "
                "believed at all; decisive means, in addition, that no other candidate comes "
                "within the margin. A conclusive but indecisive result says the scan cannot "
                "separate the two leaders — extend the angular range, count longer, or add a "
                "technique that can. With a single candidate this is a check of that phase, not "
                "an identification, and a low best score is as likely to mean the right "
                "structure is missing from the list as that the scan is poor."
            ),
            status=(
                "ok"
                if identification.is_conclusive and identification.is_decisive
                else "warning"
            ),
        )
    )
    return tuple(stages)
