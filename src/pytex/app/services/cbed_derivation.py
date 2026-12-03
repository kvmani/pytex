# ruff: noqa: RUF001
"""Step-by-step derivation of a foil thickness from two-beam CBED fringes.

What it does
    Writes Kelly's method (Kelly et al. 1975; Williams & Carter ch. 21) with
    the measured fringe minima substituted: the two-beam condition for a
    minimum, its rearrangement into a straight line, the line through the
    points, the thickness and extinction distance read from it, and -- because
    the order of the innermost fringe is an assumption -- every order
    assignment the data allow, side by side.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from pytex.app import mathml as mm
from pytex.app.derivation import Equations, quantity, sig, stage
from pytex.app.results import Column, ResultMetric, ResultStage, ResultTable

__all__ = ["thickness_derivation"]


def _sq(node: mm.Node) -> mm.Node:
    return mm.sup(node, mm.mn("2"))


def _inv_sq(node: mm.Node) -> mm.Node:
    return mm.sup(node, mm.row(mm.mo(mm.MINUS), mm.mn("2")))


def thickness_derivation(
    *, minima: Sequence[float], first_order: int, max_first_order: int = 6
) -> tuple[ResultStage, ...]:
    """Four steps from fringe minima to t and ξ_g, with the order assignment shown."""

    values = np.asarray(minima, dtype=float)
    orders = np.arange(first_order, first_order + values.size, dtype=float)
    x = 1.0 / orders**2
    y = (values / orders) ** 2
    slope, intercept = (float(v) for v in np.polyfit(x, y, 1))
    thickness = 1.0 / math.sqrt(intercept)
    extinction = 1.0 / math.sqrt(-slope)
    eq = Equations()
    stages: list[ResultStage] = []
    s_i = mm.sub(mm.mi("s"), mm.mi("i"))
    n_i = mm.sub(mm.mi("n"), mm.mi("i"))
    t = mm.symbol("foil_thickness")
    xi = mm.sub(mm.mi("ξ"), mm.mi("g"))

    eq.add(
        _sq(s_i),
        "+",
        _inv_sq(xi),
        "=",
        mm.frac(_sq(n_i), _sq(t)),
        lead=(
            "In the two-beam approximation a dark fringe in the diffracted disc falls where the "
            "effective deviation √(s² + ξ_g⁻²) puts a whole number nᵢ of extinction periods "
            "through the foil of thickness t:"
        ),
        note="sᵢ is the deviation parameter of the i-th minimum, measured from the disc's "
        "centre line (Bragg condition).",
    )
    eq.add(
        _sq(mm.fenced(mm.frac(s_i, n_i))),
        "=",
        _inv_sq(t),
        mm.mo(mm.MINUS),
        _inv_sq(xi),
        mm.frac(mm.mn("1"), _sq(n_i)),
        lead="Dividing by nᵢ² makes it a straight line in 1/nᵢ²:",
        note="Intercept t⁻², slope −ξ_g⁻²: both unknowns come from one plot, so the thickness "
        "does not rely on a tabulated extinction distance.",
    )
    stages.append(
        stage(
            "derivation-condition",
            "Step 1. The fringe condition as a straight line",
            "Kelly's linearization of the two-beam rocking curve.",
            eq,
            explanation=(
                "The two-beam model needs one strongly excited reflection: tilt until the disc "
                "shows clear, symmetric fringes, away from other strong beams."
            ),
        )
    )

    eq.add(
        mm.sub(mm.mi("x"), mm.mn("1")),
        "=",
        mm.frac(mm.mn("1"), _sq(mm.mn(str(int(orders[0]))))),
        "=",
        sig(float(x[0]), 5),
        mm.mo(","),
        mm.space(0.8),
        mm.sub(mm.mi("y"), mm.mn("1")),
        "=",
        _sq(mm.fenced(mm.frac(quantity(float(values[0]), "Å⁻¹", 4), mm.mn(str(int(orders[0])))))),
        "=",
        quantity(float(y[0]), "Å⁻²", 5),
        lead=f"With the innermost minimum assigned n₁ = {int(orders[0])}, its point is",
    )
    stages.append(
        stage(
            "derivation-points",
            "Step 2. Each minimum as a point",
            f"{values.size} minima, orders {int(orders[0])} to {int(orders[-1])}.",
            eq,
            table=ResultTable(
                columns=(
                    Column("n", "n", numeric=True),
                    Column("s", "s", "Å⁻¹", numeric=True, digits=5),
                    Column("x", "1/n²", numeric=True, digits=5),
                    Column("y", "(s/n)²", "Å⁻²", numeric=True),
                ),
                rows=tuple(
                    {"n": int(orders[i]), "s": float(values[i]), "x": float(x[i]), "y": float(y[i])}
                    for i in range(values.size)
                ),
                caption="The linearized coordinates of every minimum.",
            ),
            explanation=(
                "Consecutive minima take consecutive orders; skipping a fringe when reading "
                "the disc breaks the line."
            ),
        )
    )

    eq.add(
        mm.mi("t"),
        "=",
        mm.frac(mm.mn("1"), _sqrt(mm.mi("c"))),
        "=",
        mm.frac(mm.mn("1"), _sqrt(quantity(intercept, "Å⁻²", 5))),
        "=",
        quantity(thickness, "Å", 5),
        lead=(
            f"The least-squares line through the points has slope m = {slope:.5g} Å⁻² and "
            f"intercept c = {intercept:.5g} Å⁻², so"
        ),
    )
    eq.add(
        xi,
        "=",
        mm.frac(mm.mn("1"), _sqrt(mm.row(mm.mo(mm.MINUS), mm.mi("m")))),
        "=",
        mm.frac(mm.mn("1"), _sqrt(quantity(-slope, "Å⁻²", 5))),
        "=",
        quantity(extinction, "Å", 5),
    )
    stages.append(
        stage(
            "derivation-line",
            "Step 3. Thickness and extinction distance from the line",
            f"t = {thickness:.1f} Å ({thickness / 10:.2f} nm), ξ_g = {extinction:.1f} Å.",
            eq,
            metrics=(
                ResultMetric("Intercept c = t⁻²", intercept, "Å⁻²"),
                ResultMetric("Slope m = −ξ_g⁻²", slope, "Å⁻²"),
                ResultMetric("Foil thickness t", thickness, "Å"),
                ResultMetric("Extinction distance ξ_g", extinction, "Å"),
            ),
            explanation=(
                "Compare ξ_g with the value the structure predicts for this reflection and "
                "voltage. Agreement checks the order assignment; disagreement usually means it "
                "is wrong."
            ),
        )
    )

    rows = []
    for candidate in range(1, max_first_order + 1):
        trial = np.arange(candidate, candidate + values.size, dtype=float)
        tx, ty = 1.0 / trial**2, (values / trial) ** 2
        m, c = (float(v) for v in np.polyfit(tx, ty, 1))
        physical = c > 0.0 and m < 0.0
        spread = float(np.sum((ty - ty.mean()) ** 2))
        r2 = 1.0 if spread <= 0 else 1.0 - float(np.sum((ty - (m * tx + c)) ** 2)) / spread
        rows.append(
            {
                "first_order": candidate,
                "thickness": 1.0 / math.sqrt(c) if physical else None,
                "extinction": 1.0 / math.sqrt(-m) if physical else None,
                "r_squared": r2 if physical else None,
                "chosen": "yes" if candidate == first_order else "",
            }
        )
    physical_count = sum(1 for row in rows if row["thickness"] is not None)
    ambiguous = values.size == 2 and physical_count > 1
    at_edge = (not ambiguous) and first_order == max_first_order
    eq.add(
        mm.sub(mm.mi("n"), mm.mn("1")),
        "=",
        mm.mn(str(first_order)),
        lead="The order of the innermost minimum is not measured; it is chosen as the "
        "assignment that gives a physical line (c > 0, m < 0) with the best R²:",
        note=(
            "With only two minima every physical assignment fits exactly (R² = 1), so the "
            "data cannot choose: the first physical one is taken. Read a third minimum, or "
            "check ξ_g against its predicted value."
            if ambiguous
            else (
                f"The best R² is at the largest order searched (n₁ = {max_first_order}): the "
                "true order may be higher still, and R² is rising too slowly to decide. Check "
                "ξ_g against its predicted value."
                if at_edge
                else "Every candidate is listed in the table, so the choice can be checked."
            )
        ),
    )
    stages.append(
        stage(
            "derivation-orders",
            "Step 4. Which order is the innermost fringe?",
            (
                f"{physical_count} assignments are physical and two minima cannot tell them "
                "apart; the thickness depends on the choice."
                if ambiguous
                else (
                    f"n₁ = {first_order} is the largest order searched; the assignment is "
                    "not settled by the fit."
                    if at_edge
                    else f"n₁ = {first_order} gives the straightest physical line."
                )
            ),
            eq,
            table=ResultTable(
                columns=(
                    Column("first_order", "n₁", numeric=True),
                    Column("thickness", "t", "Å", numeric=True, digits=1),
                    Column("extinction", "ξ_g", "Å", numeric=True, digits=1),
                    Column("r_squared", "R²", numeric=True, digits=6),
                    Column("chosen", "Chosen"),
                ),
                rows=tuple(rows),
                caption="Every first-order assignment; blank where the line is unphysical.",
            ),
            explanation=(
                "A wrong assignment changes t and ξ_g together. Only one ξ_g is right for "
                "this reflection, which is how the table settles an ambiguous case."
            ),
            status="warning" if ambiguous or at_edge else "ok",
        )
    )
    return tuple(stages)


def _sqrt(content: mm.Node) -> mm.Node:
    return {"tag": "msqrt", "children": [content]}
