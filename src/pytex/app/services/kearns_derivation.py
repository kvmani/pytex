# ruff: noqa: RUF001
"""Step-by-step derivation of a Kearns texture parameter.

What it does
    Writes Kearns' definition and the route this result took to it -- an
    average over orientations through the orientation tensor, or Kearns'
    quadrature over a tilt profile -- with this result's numbers substituted,
    and the closure of the triad that follows from the definition.

Reference
    Kearns, J. J. (1965), "Thermal expansion and preferred orientation in
    Zircaloy", WAPD-TM-472; Anderson et al., J. Nucl. Mater. (2010) for the
    orientation-tensor form.

Every number shown is read from the result payload or recomputed from it by
the formula on the page; the tests hold it to the reported f.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from pytex.app import mathml as mm
from pytex.app.derivation import Equations, degrees, sig, stage
from pytex.app.results import Column, ResultStage, ResultTable

__all__ = ["kearns_derivation"]


def _fn(name: str, argument: mm.Node) -> mm.Node:
    return mm.row(mm.space(0.17), mm.function(name, argument))


def _cos2(argument: mm.Node) -> mm.Node:
    head = mm.sup(mm.mi("cos", font="upright"), mm.mn("2"))
    return mm.row(mm.space(0.17), head, mm.mo("⁡"), mm.space(0.17), argument)


def _f(label: str) -> mm.Node:
    return mm.sub(mm.mi("f"), mm.mi(label, font="upright"))


def _sum(body: mm.Node, index: str = "i") -> mm.Node:
    return mm.row(mm.under(mm.mo("∑", largeop="true"), mm.mi(index)), body)


def kearns_derivation(data: Mapping[str, Any]) -> tuple[ResultStage, ...]:
    """The derivation for one Kearns result payload (``KearnsReport`` wire form)."""

    directions = list(data.get("directions") or [])
    if not directions:
        return ()
    eq = Equations()
    stages: list[ResultStage] = []
    phi = mm.mi("φ")
    pole = str(data.get("pole") or "(0002)")

    # -- Step 1: the definition --------------------------------------------------------
    eq.add(
        mm.sub(mm.mi("f"), mm.mi("d", font="bold")),
        "=",
        mm.row(mm.mo("⟨"), _cos2(phi), mm.mo("⟩")),
        "=",
        mm.subsup(mm.mo("∫", largeop="true"), mm.mn("0"), mm.frac(mm.mi("π"), mm.mn("2"))),
        mm.mi("V"),
        mm.fenced(phi),
        _cos2(phi),
        mm.space(0.17),
        mm.mi("d"),
        phi,
        lead=(
            f"Kearns' parameter for a direction d is the volume-weighted mean of cos²φ, φ "
            f"being the angle between d and the {pole} pole of each grain; V(φ) dφ is the "
            "volume fraction whose pole lies between φ and φ + dφ:"
        ),
        note="A random texture gives f = 1/3 in every direction; all poles along d gives 1.",
    )
    stages.append(
        stage(
            "derivation-definition",
            "Step 1. What f measures",
            "f is the fraction of the crystal's c-axis response resolved onto a direction: it "
            "is what weights a property such as thermal expansion or irradiation growth.",
            eq,
            explanation=(
                "f compares only the c-axis distribution with a direction; two textures with "
                "the same f can differ in everything else, such as the prism-plane spread."
            ),
        )
    )

    # -- Step 2: the route ---------------------------------------------------------------
    tensor = data.get("orientation_tensor")
    quadrature = data.get("quadrature")
    profile = data.get("profile")
    if quadrature is None and isinstance(profile, Mapping) and profile.get("polar_deg"):
        quadrature = _quadrature(profile)
    if tensor is not None:
        matrix = np.asarray(tensor, dtype=float)
        bold_c = mm.mi("c", font="bold")
        hat_c = {
            "tag": "mover",
            "attrs": {"accent": "true"},
            "children": [bold_c, mm.mo("ˆ", stretchy="false")],
        }
        eq.add(
            mm.mi("T", font="bold"),
            "=",
            mm.frac(mm.mn("1"), mm.mi("N")),
            _sum(
                mm.row(
                    mm.sub(hat_c, mm.mi("i")),
                    mm.sup(mm.sub(hat_c, mm.mi("i")), mm.mi("T", font="sans")),
                )
            ),
            "=",
            mm.matrix(matrix, digits=4),
            lead=(
                f"With the {pole} pole of every grain written as a unit vector ĉᵢ in the specimen "
                "frame (RD, TD, ND), the average of cos²φ over grains is a quadratic form in d of "
                "one symmetric matrix, the orientation tensor:"
            ),
        )
        eq.add(
            mm.sub(mm.mi("f"), mm.mi("d", font="bold")),
            "=",
            mm.frac(mm.mn("1"), mm.mi("N")),
            _sum(
                mm.sup(
                    mm.fenced(
                        mm.row(mm.sub(hat_c, mm.mi("i")), mm.mo("⋅"), mm.mi("d", font="bold"))
                    ),
                    mm.mn("2"),
                )
            ),
            "=",
            mm.sup(mm.mi("d", font="bold"), mm.mi("T", font="sans")),
            mm.mi("T", font="bold"),
            mm.mi("d", font="bold"),
            lead="Kearns' f along any unit direction d is then",
            note="Along RD, TD and ND it is simply the diagonal entry of T.",
        )
        cells: list[mm.Node | str] = []
        for entry in directions:
            label = str(entry.get("label"))
            if cells:
                cells += [mm.mo(","), mm.space(0.8)]
            cells += [_f(label), "=", sig(float(entry["f"]), 4)]
        eq.add(*cells, lead="Reading the diagonal:")
        eigen = np.linalg.eigvalsh(matrix)
        stages.append(
            stage(
                "derivation-route",
                "Step 2. From orientations to f: the orientation tensor",
                "T holds every Kearns value at once: f in any direction is dᵀTd, and its "
                f"eigenvalues {', '.join(f'{value:.4f}' for value in eigen)} are the extreme "
                "values of f over all directions.",
                eq,
                explanation=(
                    "Off-diagonal entries far from zero mean the texture's symmetry axes are "
                    "not RD, TD and ND; the eigenvectors of T are then the directions of the "
                    "largest and smallest f."
                ),
            )
        )
    elif quadrature:
        rows = list(quadrature)
        weight = mm.sub(mm.mi("V"), mm.mi("i"))
        eq.add(
            weight,
            "=",
            mm.frac(
                mm.row(mm.sub(mm.mi("I"), mm.mi("i")), _fn("sin", mm.sub(phi, mm.mi("i")))),
                _sum(
                    mm.row(mm.sub(mm.mi("I"), mm.mi("j")), _fn("sin", mm.sub(phi, mm.mi("j")))), "j"
                ),
            ),
            mm.mo(","),
            mm.space(0.8),
            mm.mi("f"),
            "=",
            _sum(mm.row(weight, _cos2(mm.sub(phi, mm.mi("i"))))),
            lead=(
                "With the pole density Iᵢ measured at equally spaced tilts φᵢ, Kearns' quadrature "
                "weights each node by the solid angle of its ring, which is proportional to "
                "sin φ, so the volume fraction and f are"
            ),
            note="The common bin width cancels between numerator and denominator.",
        )
        first = rows[0]
        total = sum(
            float(r["intensity"]) * math.sin(math.radians(float(r["polar_deg"]))) for r in rows
        )
        eq.add(
            mm.sub(mm.mi("V"), mm.mn("1")),
            "=",
            mm.frac(
                mm.row(
                    sig(float(first["intensity"]), 4),
                    _fn("sin", degrees(float(first["polar_deg"]), 3)),
                ),
                sig(total, 5),
            ),
            "=",
            sig(float(first["volume_fraction"]), 4),
            mm.mo(","),
            mm.space(0.8),
            mm.sub(mm.mi("V"), mm.mn("1")),
            _cos2(mm.sub(phi, mm.mn("1"))),
            "=",
            sig(float(first["volume_fraction"]), 4),
            mm.mo("×"),
            sig(float(first["cos2"]), 4),
            "=",
            sig(float(first["contribution"]), 4),
            lead=f"For the first node, φ₁ = {float(first['polar_deg']):g}°:",
        )
        f_value = sum(float(r["contribution"]) for r in rows)
        eq.add(
            mm.mi("f"),
            "=",
            *[item for r in rows for item in ("+", sig(float(r["contribution"]), 3))][1:],
            "=",
            sig(f_value, 4),
            lead="Summing the contributions of every node:",
        )
        stages.append(
            stage(
                "derivation-route",
                "Step 2. From a tilt profile to f: Kearns' quadrature",
                f"{len(rows)} nodes; f = {f_value:.4f}.",
                eq,
                table=ResultTable(
                    columns=(
                        Column("polar_deg", "φ", "°", numeric=True, digits=1),
                        Column("intensity", "I", numeric=True, digits=4),
                        Column("volume_fraction", "V = I sin φ / Σ", numeric=True, digits=4),
                        Column("cos2", "cos²φ", numeric=True, digits=4),
                        Column("contribution", "V cos²φ", numeric=True, digits=4),
                    ),
                    rows=tuple(
                        {
                            key: float(r[key])
                            for key in (
                                "polar_deg",
                                "intensity",
                                "volume_fraction",
                                "cos2",
                                "contribution",
                            )
                        }
                        for r in rows
                    ),
                    caption="Each tilt node's weight and contribution to f.",
                ),
                explanation=(
                    "Nodes near φ = 90° carry the most solid angle but contribute least, through "
                    "cos²φ; a profile that stops short of 90° therefore misses little of f but "
                    "biases the normalization, which is why the full range matters."
                ),
            )
        )
    else:
        return tuple(stages)

    # -- Step 3: the triad --------------------------------------------------------------
    if len(directions) == 3 and data.get("triad_sum") is not None:
        labels = [str(entry.get("label")) for entry in directions]
        eq.add(
            _f(labels[0]),
            "+",
            _f(labels[1]),
            "+",
            _f(labels[2]),
            "=",
            mm.function("tr", mm.mi("T", font="bold")),
            "=",
            mm.mn("1"),
            lead="For three orthogonal directions, the cos² of a unit vector's direction cosines "
            "add to one, so the triad closes:",
            note=f"Here the sum is {float(data['triad_sum']):.6f}. Closure is guaranteed by "
            "construction, so it checks the arithmetic, not the measurement.",
        )
        stages.append(
            stage(
                "derivation-triad",
                "Step 3. The triad closes by construction",
                " + ".join(f"f_{label}" for label in labels)
                + f" = {float(data['triad_sum']):.4f}.",
                eq,
                explanation=(
                    "Three values measured independently (three specimen sections) need not "
                    "sum to one; their departure from one is a real check on those "
                    "measurements. Values computed from one data set always close."
                ),
            )
        )
    return tuple(stages)


def _quadrature(profile: Mapping[str, Any]) -> list[dict[str, float]]:
    """Kearns' quadrature rows recomputed from a tilt profile (equal steps)."""

    tilts = np.asarray(profile["polar_deg"], dtype=float)
    values = np.asarray(profile["intensity"], dtype=float)
    radians = np.deg2rad(tilts)
    volume = values * np.sin(radians)
    total = float(np.sum(volume))
    if total <= 0.0:
        return []
    fractions = volume / total
    cos2 = np.cos(radians) ** 2
    return [
        {
            "polar_deg": float(tilts[i]),
            "intensity": float(values[i]),
            "volume_fraction": float(fractions[i]),
            "cos2": float(cos2[i]),
            "contribution": float(fractions[i] * cos2[i]),
        }
        for i in range(tilts.size)
    ]
