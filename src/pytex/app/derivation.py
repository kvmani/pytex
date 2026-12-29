# ruff: noqa: RUF001, RUF002
"""Building blocks for a result's step-by-step derivation.

Purpose
-------
A number is only as believable as the calculation behind it, and a student can
only learn from a calculation they can follow. A *derivation* is the section of
a result that shows that calculation the way a paper or a textbook prints it:
each step names what it does, states its equation, substitutes the values of
this run into it, and writes the number that came out -- typeset, numbered
once across the whole derivation so the prose can cite "Eq. (4)".

This module holds what every derivation shares, so the XRD, stress and variant
derivations read alike:

- :class:`Equations` numbers equations continuously across stages;
- :func:`stage` builds a :class:`~pytex.app.results.ResultStage` in the
  ``derivation`` report section;
- number and quantity nodes that print the way a reader expects: a fixed
  number of significant figures, a true minus sign, a power of ten written as
  one (``6.84 × 10⁻⁵``), a unit set upright after a thin space, the plane-angle
  degree sign with no space;
- :func:`column_matrix` for a tall data matrix, eliding its middle rows.

Every node is built with :mod:`pytex.app.mathml`, so the whitelist, the
registry-symbol rule and the two printed forms (MathML for the browser and the
HTML report, LaTeX for the Markdown report) apply unchanged.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from pytex.app import mathml as mm
from pytex.app.results import ResultEquation, ResultMetric, ResultStage, ResultTable

__all__ = [
    "Equations",
    "after_result",
    "column_matrix",
    "degrees",
    "quantity",
    "sig",
    "stage",
    "term",
    "transpose",
]


@dataclass
class Equations:
    """Numbers a derivation's equations continuously across its stages.

    ``add`` returns the tag, so a later lead can cite it (``f"Eq. ({tag})"``);
    ``take`` hands the equations collected since the last call to one stage.
    """

    count: int = 0
    collected: list[ResultEquation] = field(default_factory=list)

    def add(self, *items: mm.Node | str, lead: str | None = None, note: str | None = None) -> str:
        """Add a numbered equation and return its tag.

        Parameters
        ----------
        *items : Node or str
            The parts of the equation, joined by :func:`pytex.app.mathml.equation`.
        lead : str, optional
            A sentence shown before the equation.
        note : str, optional
            A sentence shown after it.

        Returns
        -------
        str
            The equation number, for a later lead to cite as ``f"Eq. ({tag})"``.
        """

        self.count += 1
        tag = str(self.count)
        self.collected.append(
            ResultEquation(math=mm.equation(*items), lead=lead, tag=tag, note=note)
        )
        return tag

    def take(self) -> tuple[ResultEquation, ...]:
        """Hand over the equations added since the last call, and start a new batch.

        Numbering continues across batches, so each stage gets its own equations
        while the tags stay unique in the whole derivation.
        """

        taken = tuple(self.collected)
        self.collected = []
        return taken


def stage(
    key: str,
    title: str,
    summary: str,
    equations: Equations,
    *,
    metrics: Sequence[ResultMetric] = (),
    table: ResultTable | None = None,
    explanation: str | None = None,
    status: str = "ok",
) -> ResultStage:
    """One derivation step, taking the equations collected since the last step."""

    return ResultStage(
        key=key,
        title=title,
        summary=summary,
        metrics=tuple(metrics),
        table=table,
        explanation=explanation,
        status=status,
        section="derivation",
        equations=equations.take(),
    )


# -- numbers ------------------------------------------------------------------------

_SUPERSCRIPT_THRESHOLD = 3


def sig(value: float, figures: int = 5) -> mm.Node:
    """A real number to ``figures`` significant figures.

    Between 10⁻³ and 10⁵ it is written in positional notation; outside that a
    power of ten is written as one, ``6.8368 × 10⁻⁵``, never ``6.8368e-05``.
    A true minus sign throughout, and no negative zero.
    """

    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Only finite numbers can be typeset.")
    if number == 0.0:
        return mm.mn("0")
    exponent = math.floor(math.log10(abs(number)))
    if -_SUPERSCRIPT_THRESHOLD <= exponent < 5:
        decimals = max(0, figures - 1 - exponent)
        return mm.number(number, decimals)
    mantissa = number / 10.0**exponent
    # Rounding can carry the mantissa to 10.0 (9.99996 → 10.000).
    if round(abs(mantissa), figures - 1) >= 10.0:
        mantissa /= 10.0
        exponent += 1
    return mm.row(
        mm.number(mantissa, figures - 1),
        mm.mo("×"),
        mm.sup(
            mm.mn("10"),
            mm.row(mm.mo(mm.MINUS), mm.mn(str(-exponent)))
            if exponent < 0
            else mm.mn(str(exponent)),
        ),
    )


def term(value: float, figures: int = 5) -> list[mm.Node | str]:
    """A signed term inside a sum: ``["+", 0.5]`` or ``["−", 0.5]``.

    ``a + −0.5`` is how a typing error looks; the sign belongs to the operator.
    """

    number = float(value)
    return ["−" if number < 0 else "+", sig(abs(number), figures)]


def quantity(value: float | mm.Node, unit: str, figures: int = 5) -> mm.Node:
    """A value with its unit: ``1.5406 Å``, ``25.0 nm``; ``30.0°`` without a space.

    The unit is set upright, as SI requires, after a thin space -- except the
    plane-angle signs, which follow the number directly.
    """

    number = value if isinstance(value, dict) else sig(float(value), figures)
    if unit in {"°", "′", "″"}:
        return mm.row(number, mm.mo(unit))
    return mm.row(number, mm.space(0.17), mm.mi(unit, font="upright"))


def degrees(value: float, figures: int = 5) -> mm.Node:
    """An angle in degrees."""

    return quantity(value, "°", figures)


def transpose(node: mm.Node) -> mm.Node:
    """``Xᵀ``; a subscripted symbol takes the T above its subscript, as in print."""

    mark = mm.mi("T", font="sans")
    if node.get("tag") == "msub":
        base, script = node["children"]
        return mm.subsup(base, script, mark)
    return mm.sup(node, mark)


def column_matrix(
    rows: Sequence[Sequence[float]], *, figures: int = 5, head: int = 3, tail: int = 2
) -> mm.Node:
    """A tall data matrix, its middle rows elided with a vertical ellipsis.

    A design matrix with thirteen rows is a page of numbers that teaches nothing
    a reader cannot see from its first three and last two; the elision is shown,
    not hidden, and the full matrix is the stage's table.
    """

    values = [[float(entry) for entry in row_] for row_ in rows]
    if not values:
        raise ValueError("A matrix needs at least one row.")
    width = len(values[0])
    if len(values) <= head + tail + 1:
        shown: list[list[mm.Node | str]] = [
            [sig(entry, figures) for entry in row_] for row_ in values
        ]
    else:
        shown = [[sig(entry, figures) for entry in row_] for row_ in values[:head]]
        shown.append([mm.mo("⋮") for _ in range(width)])
        shown.extend([sig(entry, figures) for entry in row_] for row_ in values[-tail:])
    return mm.matrix_of(shown)


def after_result(
    stages: Sequence[ResultStage], derivation: Sequence[ResultStage]
) -> tuple[ResultStage, ...]:
    """Insert a derivation where a report is read: after the result, before the evidence."""

    head = [item for item in stages if item.section == "result"]
    tail = [item for item in stages if item.section != "result"]
    return (*head, *derivation, *tail)
