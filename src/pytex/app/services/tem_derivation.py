# ruff: noqa: RUF001
"""Step-by-step derivation of indexing a selected-area diffraction pattern.

What it does
    Writes the textbook ratio-and-angle method (Williams & Carter, ch. 18;
    Edington 1975) with the picked spots of this pattern substituted: spot
    distances to spacings through the camera constant, the seed pair's length
    ratio and angle compared with a candidate pair of planes through the
    reciprocal metric, the zone axis from the Weiss zone law, and every other
    spot as an integer sum of the seed pair.

How the numbers are kept honest
    Measured quantities come from the measured reciprocal vectors the solver
    used; calculated ones from the phase's reciprocal metric and the indices
    the solver assigned. The tests hold the derived zone axis and spacings to
    the solver's.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from pytex.app import mathml as mm
from pytex.app.derivation import Equations, degrees, quantity, sig, stage
from pytex.app.results import Column, ResultMetric, ResultStage, ResultTable

__all__ = ["indexing_derivation"]


def _fn(name: str, argument: mm.Node) -> mm.Node:
    return mm.row(mm.space(0.17), mm.function(name, argument))


def _g(index: int | str) -> mm.Node:
    return mm.sub(
        mm.mi("g", font="bold"), mm.mn(str(index)) if isinstance(index, int) else mm.mi(index)
    )


def _h(index: int | str) -> mm.Node:
    return mm.sub(
        mm.mi("h", font="bold"), mm.mn(str(index)) if isinstance(index, int) else mm.mi(index)
    )


def _sqrt(content: mm.Node) -> mm.Node:
    return {"tag": "msqrt", "children": [content]}


def indexing_derivation(
    *,
    phase: Any,
    measured_g: np.ndarray,
    assigned: dict[int, tuple[int, int, int]],
    seeds: Sequence[int],
    zone_label: str,
    camera_constant: float | None,
    pixel_size_mm: float | None,
    units: str,
    plane_text: Any,
) -> tuple[ResultStage, ...]:
    """Four steps of ratio-and-angle indexing for the accepted solution.

    ``assigned`` maps a measured-spot index (0-based) to the integer indices
    the solver gave it; ``seeds`` are the two spots the solution was grown
    from; ``plane_text`` writes indices as the phase names them.
    """

    if len(seeds) < 2 or any(seed not in assigned for seed in seeds[:2]):
        return ()
    first, second = int(seeds[0]), int(seeds[1])
    reciprocal = np.asarray(phase.lattice.reciprocal_basis().matrix, dtype=float)
    metric = reciprocal.T @ reciprocal  # G*: |g|² = hᵀ G* h for |g| = 1/d
    eq = Equations()
    stages: list[ResultStage] = []
    d_sym = mm.symbol("d_spacing")
    lam_l = mm.symbol("camera_constant")

    # -- Step 1: distances to spacings -------------------------------------------------
    g1, g2 = measured_g[first], measured_g[second]
    length1, length2 = float(np.linalg.norm(g1)), float(np.linalg.norm(g2))
    eq.add(
        mm.mi("R"),
        mm.space(0.17),
        d_sym,
        "=",
        lam_l,
        lead=(
            "A spot at distance R from the transmitted beam comes from planes of spacing d; "
            "the camera constant Lλ (camera length times wavelength) links the two:"
        ),
        note="Equivalently |g| = 1/d = R/(Lλ): the pattern is a scaled section of the "
        "reciprocal lattice.",
    )
    if units == "px" and camera_constant and pixel_size_mm:
        radius_px = length1 * camera_constant / pixel_size_mm
        eq.add(
            mm.sub(d_sym, mm.mn(str(first + 1))),
            "=",
            mm.frac(lam_l, mm.sub(mm.mi("R"), mm.mn(str(first + 1)))),
            "=",
            mm.frac(
                quantity(camera_constant, "mm Å", 6),
                mm.row(
                    sig(radius_px, 5),
                    mm.space(0.17),
                    mm.mi("px", font="upright"),
                    mm.mo("×"),
                    quantity(pixel_size_mm, "mm/px", 4),
                ),
            ),
            "=",
            quantity(1.0 / length1, "Å", 5),
            lead=f"For spot {first + 1}, measured {radius_px:.1f} px from the centre:",
        )
    stages.append(
        stage(
            "derivation-calibration",
            "Step 1. From spot distances to plane spacings",
            "Every picked spot becomes a spacing d = Lλ/R and a direction in the pattern. An "
            "error in the camera constant scales every d by the same factor.",
            eq,
            table=ResultTable(
                columns=(
                    Column("spot", "Spot", numeric=True),
                    Column("g", "|g| = 1/d", "Å⁻¹", numeric=True, digits=5),
                    Column("d", "d", "Å", numeric=True, digits=5),
                ),
                rows=tuple(
                    {
                        "spot": index + 1,
                        "g": float(np.linalg.norm(vector)),
                        "d": 1.0 / float(np.linalg.norm(vector)),
                    }
                    for index, vector in enumerate(measured_g)
                    if float(np.linalg.norm(vector)) > 0.0
                ),
                caption="The measured spacing of every picked spot.",
            ),
            explanation=(
                "The beam (centre) position enters every R. A centre picked a few pixels off "
                "makes spots on one side look too close and on the other too far; check it "
                "first when spacings disagree in pairs."
            ),
        )
    )

    # -- Step 2: the seed pair, ratio and angle ------------------------------------------
    h1 = np.asarray(assigned[first], dtype=float)
    h2 = np.asarray(assigned[second], dtype=float)
    gg11, gg22, gg12 = float(h1 @ metric @ h1), float(h2 @ metric @ h2), float(h1 @ metric @ h2)
    calc_ratio = math.sqrt(gg22 / gg11)
    calc_angle = math.degrees(math.acos(max(-1.0, min(1.0, gg12 / math.sqrt(gg11 * gg22)))))
    meas_ratio = length2 / length1
    meas_angle = math.degrees(math.acos(max(-1.0, min(1.0, float(g1 @ g2) / (length1 * length2)))))
    label1, label2 = plane_text(assigned[first]), plane_text(assigned[second])
    eq.add(
        mm.frac(mm.row(mm.mo("|"), _g(2), mm.mo("|")), mm.row(mm.mo("|"), _g(1), mm.mo("|"))),
        "=",
        mm.frac(mm.sub(mm.mi("R"), mm.mn("2")), mm.sub(mm.mi("R"), mm.mn("1"))),
        "=",
        sig(meas_ratio, 5),
        mm.mo(","),
        mm.space(0.8),
        mm.mi("φ"),
        "=",
        degrees(meas_angle, 4),
        lead=(
            f"The method needs no absolute calibration: it compares two spots, here spots "
            f"{first + 1} (1) and {second + 1} (2), by the ratio of their lengths and the angle "
            "between them, as measured:"
        ),
    )
    eq.add(
        mm.function("cos", mm.mi("φ")),
        "=",
        mm.frac(
            mm.row(
                mm.sup(_h(1), mm.mi("T", font="sans")),
                mm.sup(mm.mi("G", font="bold"), mm.mo("*")),
                _h(2),
            ),
            _sqrt(
                mm.row(
                    mm.fenced(
                        mm.row(
                            mm.sup(_h(1), mm.mi("T", font="sans")),
                            mm.sup(mm.mi("G", font="bold"), mm.mo("*")),
                            _h(1),
                        )
                    ),
                    mm.fenced(
                        mm.row(
                            mm.sup(_h(2), mm.mi("T", font="sans")),
                            mm.sup(mm.mi("G", font="bold"), mm.mo("*")),
                            _h(2),
                        )
                    ),
                )
            ),
        ),
        mm.mo(","),
        mm.space(0.8),
        mm.frac(mm.row(mm.mo("|"), _g(2), mm.mo("|")), mm.row(mm.mo("|"), _g(1), mm.mo("|"))),
        "=",
        _sqrt(
            mm.frac(
                mm.row(
                    mm.sup(_h(2), mm.mi("T", font="sans")),
                    mm.sup(mm.mi("G", font="bold"), mm.mo("*")),
                    _h(2),
                ),
                mm.row(
                    mm.sup(_h(1), mm.mi("T", font="sans")),
                    mm.sup(mm.mi("G", font="bold"), mm.mo("*")),
                    _h(1),
                ),
            )
        ),
        lead=(
            "A candidate pair of planes h₁, h₂ predicts both through the reciprocal metric "
            "tensor G* of the phase:"
        ),
    )
    eq.add(
        mm.function("cos", mm.mi("φ")),
        "=",
        mm.frac(sig(gg12, 5), _sqrt(mm.row(sig(gg11, 5), mm.mo("×"), sig(gg22, 5)))),
        "⇒",
        mm.mi("φ"),
        "=",
        degrees(calc_angle, 4),
        mm.mo(","),
        mm.space(0.8),
        mm.mtext("ratio"),
        "=",
        sig(calc_ratio, 5),
        lead=f"For h₁ = {label1} and h₂ = {label2} (values in Å⁻²):",
        note=(
            f"Measured against predicted: ratio {meas_ratio:.4f} vs {calc_ratio:.4f} "
            f"({100.0 * (meas_ratio / calc_ratio - 1.0):+.2f} %), angle {meas_angle:.2f}° vs "
            f"{calc_angle:.2f}° ({meas_angle - calc_angle:+.2f}°)."
        )
        .replace("+-", "−")
        .replace("-", "−"),
    )
    stages.append(
        stage(
            "derivation-seed-pair",
            "Step 2. The seed pair: length ratio and angle",
            f"Spots {first + 1} and {second + 1} are matched to {label1} and {label2}, the pair "
            "of planes whose predicted ratio and angle agree with the measured ones within the "
            "tolerances.",
            eq,
            metrics=(
                ResultMetric("Measured ratio", meas_ratio),
                ResultMetric("Predicted ratio", calc_ratio),
                ResultMetric("Measured angle", meas_angle, "°"),
                ResultMetric("Predicted angle", calc_angle, "°"),
            ),
            explanation=(
                "Several plane pairs of a cubic crystal share a ratio and an angle; that is why "
                "the solver then checks every other spot (Step 4) and why a second zone axis "
                "settles what one pattern cannot."
            ),
        )
    )

    # -- Step 3: zone axis -------------------------------------------------------------
    zone = np.cross(assigned[first], assigned[second]).astype(int)
    divisor = math.gcd(math.gcd(abs(int(zone[0])), abs(int(zone[1]))), abs(int(zone[2]))) or 1
    reduced = tuple(int(value) // divisor for value in zone)
    u, v, w = (int(value) for value in zone)
    (a1, b1, c1), (a2, b2, c2) = assigned[first], assigned[second]

    eq.add(
        mm.from_mathtext("[uvw]"),
        "=",
        _h(1),
        mm.mo("×"),
        _h(2),
        lead=(
            "Both planes contain the beam direction, so the zone axis is perpendicular to both "
            "plane normals (Weiss zone law, hu + kv + lw = 0):"
        ),
    )
    eq.add(
        mm.matrix_of([[mm.mi("u")], [mm.mi("v")], [mm.mi("w")]]),
        "=",
        mm.matrix_of(
            [
                [
                    mm.row(
                        mm.mn(str(b1)),
                        mm.mo("⋅"),
                        mm.mn(str(c2)),
                        mm.mo(mm.MINUS),
                        mm.mn(str(c1)),
                        mm.mo("⋅"),
                        mm.mn(str(b2)),
                    )
                ],
                [
                    mm.row(
                        mm.mn(str(c1)),
                        mm.mo("⋅"),
                        mm.mn(str(a2)),
                        mm.mo(mm.MINUS),
                        mm.mn(str(a1)),
                        mm.mo("⋅"),
                        mm.mn(str(c2)),
                    )
                ],
                [
                    mm.row(
                        mm.mn(str(a1)),
                        mm.mo("⋅"),
                        mm.mn(str(b2)),
                        mm.mo(mm.MINUS),
                        mm.mn(str(b1)),
                        mm.mo("⋅"),
                        mm.mn(str(a2)),
                    )
                ],
            ]
        ),
        "=",
        mm.matrix_of([[mm.mn(str(u))], [mm.mn(str(v))], [mm.mn(str(w))]]),
        lead=f"With h₁ = {label1} and h₂ = {label2},",
        note=(
            f"Divided by their common factor {divisor}, the zone is {list(reduced)}; the "
            f"result names it {zone_label}, the same axis or a symmetry-equivalent one."
        ),
    )
    stages.append(
        stage(
            "derivation-zone",
            "Step 3. The zone axis",
            f"The beam lies along {zone_label}.",
            eq,
            explanation=(
                "The sign of the zone axis depends on the order of the two planes; [uvw] and "
                "[ūv̄w̄] are the same beam direction viewed from opposite sides."
            ),
        )
    )

    # -- Step 4: every other spot ---------------------------------------------------------
    basis = np.column_stack([h1, h2])
    rows = []
    for index, indices in sorted(assigned.items()):
        coefficients, *_ = np.linalg.lstsq(basis, np.asarray(indices, dtype=float), rcond=None)
        m, n = (round(float(value)) for value in coefficients)
        predicted = math.sqrt(max(float(np.asarray(indices) @ metric @ np.asarray(indices)), 0.0))
        measured = float(np.linalg.norm(measured_g[index]))
        rows.append(
            {
                "spot": index + 1,
                "hkl": plane_text(indices),
                "m": m,
                "n": n,
                "g_measured": measured,
                "g_predicted": predicted,
                "deviation": 100.0 * (measured / predicted - 1.0) if predicted > 0 else None,
            }
        )
    eq.add(
        mm.sub(mm.mi("g", font="bold"), mm.mi("i")),
        "=",
        mm.mi("m"),
        _g(1),
        "+",
        mm.mi("n"),
        _g(2),
        "⇒",
        mm.sub(mm.mi("h", font="bold"), mm.mi("i")),
        "=",
        mm.mi("m"),
        _h(1),
        "+",
        mm.mi("n"),
        _h(2),
        lead=(
            "Every spot of a zone-axis pattern is a lattice point of the plane the seed pair "
            "spans, so its indices are an integer combination of theirs:"
        ),
        note="The table gives m and n for every spot and compares its measured |g| with the "
        "one its indices predict.",
    )
    stages.append(
        stage(
            "derivation-all-spots",
            "Step 4. Every other spot from the seed pair",
            f"{len(rows)} spots indexed as integer combinations of {label1} and {label2}.",
            eq,
            table=ResultTable(
                columns=(
                    Column("spot", "Spot", numeric=True),
                    Column("hkl", "hkl"),
                    Column("m", "m", numeric=True),
                    Column("n", "n", numeric=True),
                    Column("g_measured", "|g| measured", "Å⁻¹", numeric=True, digits=5),
                    Column("g_predicted", "|g| predicted", "Å⁻¹", numeric=True, digits=5),
                    Column("deviation", "Deviation", "%", numeric=True, digits=2),
                ),
                rows=tuple(rows),
                caption="Each indexed spot as m g₁ + n g₂.",
            ),
            explanation=(
                "A spot whose indices are not an integer combination of the seed pair, or "
                "whose length deviates far more than the others, belongs to something else: "
                "double diffraction, a second phase, or a mispicked feature."
            ),
        )
    )
    return tuple(stages)
