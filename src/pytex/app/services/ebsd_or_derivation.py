# ruff: noqa: RUF001
"""Step-by-step derivation of an orientation relationship fitted to grain pairs.

What it does
    Writes the fit the way a methods section would: the measured
    parent-to-child rotation of every pair, its alignment to one symmetry
    description, the quaternion mean that makes the fitted relationship, the
    residual of every pair, and the distance from the fit to each named
    relationship -- with this run's numbers substituted.

Method
    Symmetry-aware rotation averaging (Humbert et al. 1995; Cayron 2007): each
    Vᵢ = CᵢᵀPᵢ is replaced by the equivalent description S_c Vᵢ S_p nearest the
    current estimate, and the estimate by the eigenvector of largest eigenvalue
    of Σ wᵢ qᵢqᵢᵀ (Markley et al. 2007), to a fixed point. The derivation
    rebuilds that fixed point from the grains and shows it reproduces the fit.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from pytex.app import mathml as mm
from pytex.app.derivation import Equations, sig, stage, transpose
from pytex.app.results import Column, ResultMetric, ResultStage, ResultTable

__all__ = ["or_fit_derivation"]


def _bold(letter: str, script: str | None = None) -> mm.Node:
    node = mm.mi(letter, font="bold")
    return mm.sub(node, mm.mi(script)) if script else node


def _angle_deg(matrix: np.ndarray) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(matrix)) - 1.0) / 2.0))))


def or_fit_derivation(
    *,
    parent_matrices: Sequence[np.ndarray],
    child_matrices: Sequence[np.ndarray],
    weights: np.ndarray | None,
    parent_phase: Any,
    child_phase: Any,
    fitted: np.ndarray,
    catalog: Sequence[tuple[str, float]],
    tolerance_deg: float,
) -> tuple[ResultStage, ...]:
    """Four steps from measured pairs to a named relationship."""

    from pytex.core.orientation import matrices_to_quaternions
    from pytex.core.transformation import _align_measured_rotations, _normalized_pair_weights

    measured = np.stack(
        [
            np.asarray(c).T @ np.asarray(p)
            for p, c in zip(parent_matrices, child_matrices, strict=True)
        ]
    )
    count = measured.shape[0]
    w = _normalized_pair_weights(weights, count)
    parent_ops = np.asarray(parent_phase.symmetry.operators, dtype=float)
    child_ops = np.asarray(child_phase.symmetry.operators, dtype=float)
    fitted = np.asarray(fitted, dtype=float)
    aligned, _ = _align_measured_rotations(measured, fitted, parent_ops, child_ops)
    quaternions = np.asarray(matrices_to_quaternions(aligned), dtype=float)
    scatter = quaternions.T @ (w[:, None] * quaternions)
    eigenvalues, eigenvectors = np.linalg.eigh(scatter)
    mean = eigenvectors[:, int(np.argmax(eigenvalues))]
    from pytex.core.orientation import Rotation

    mean_matrix = np.asarray(Rotation(quaternion=mean).as_matrix(), dtype=float)
    reproduction = _angle_deg(mean_matrix @ fitted.T)
    residuals = [_angle_deg(aligned[i] @ fitted.T) for i in range(count)]

    eq = Equations()
    stages: list[ResultStage] = []
    p1, c1 = np.asarray(parent_matrices[0]), np.asarray(child_matrices[0])

    # -- Step 1 ----------------------------------------------------------------------
    eq.add(
        _bold("V", "i"),
        "=",
        transpose(_bold("C", "i")),
        _bold("P", "i"),
        lead=(
            "Each pair's parent orientation P and child orientation C (crystal-to-specimen "
            "matrices from their Euler angles) give the rotation that carries parent crystal "
            "axes onto child crystal axes:"
        ),
    )
    eq.add(
        mm.sub(mm.mi("V", font="bold"), mm.mn("1")),
        "=",
        mm.matrix(c1.T, digits=4),
        mm.matrix(p1, digits=4),
        "=",
        mm.matrix(measured[0], digits=4),
        lead="For pair 1:",
        note=f"A rotation of {_angle_deg(measured[0]):.3f}° in this description; the crystal "
        "symmetries allow many others of the same physical relationship.",
    )
    stages.append(
        stage(
            "derivation-measured",
            "Step 1. The measured rotation of every pair",
            f"{count} pair(s), each a parent-to-child rotation.",
            eq,
            explanation=(
                "Vᵢ is only defined up to the parent and child point groups: Sc Vᵢ Sp describes "
                "the same two crystals for every proper Sc and Sp, so pairs can only be "
                "averaged after they are written in one common description."
            ),
        )
    )

    # -- Step 2 ----------------------------------------------------------------------
    eq.add(
        mm.sub(_tilde_v(), mm.mi("i")),
        "=",
        mm.under(
            mm.mo("argmin"),
            mm.row(_bold("S", "c"), mm.mo(","), _bold("S", "p")),
        ),
        mm.mi("ω"),
        mm.fenced(mm.row(_bold("S", "c"), _bold("V", "i"), _bold("S", "p"), transpose(_bold("R")))),
        lead=(
            "Each Vᵢ is replaced by the equivalent description nearest the current estimate R "
            "of the relationship (ω is the rotation angle):"
        ),
    )
    eq.add(
        _bold("M"),
        "=",
        mm.row(
            mm.under(mm.mo("∑", largeop="true"), mm.mi("i")),
            mm.sub(mm.mi("w"), mm.mi("i")),
            mm.sub(mm.mi("q", font="bold"), mm.mi("i")),
            mm.sup(mm.sub(mm.mi("q", font="bold"), mm.mi("i")), mm.mi("T", font="sans")),
        ),
        "=",
        mm.matrix(scatter, digits=4),
        lead=(
            "and the mean rotation is the quaternion that maximizes the weighted agreement with "
            "every aligned qᵢ, the eigenvector of the largest eigenvalue of"
        ),
    )
    eq.add(
        {
            "tag": "mover",
            "attrs": {"accent": "true"},
            "children": [mm.mi("q", font="bold"), mm.mo("¯", stretchy="true")],
        },
        "=",
        mm.matrix([[value] for value in mean], digits=5),
        mm.mo(","),
        mm.space(0.8),
        mm.mi("λ"),
        "=",
        sig(float(np.max(eigenvalues)), 6),
        lead="Its largest eigenpair:",
        note=f"The rotation of q̄ is {reproduction:.2g}° from the reported fit: the fit is this "
        "fixed point. λ = 1 when the pairs agree perfectly.",
    )
    stages.append(
        stage(
            "derivation-average",
            "Step 2. One description, then the average rotation",
            f"Quaternion eigen-mean of {count} aligned rotation(s); λ_max = "
            f"{float(np.max(eigenvalues)):.6f}.",
            eq,
            metrics=(
                ResultMetric("Largest eigenvalue λ", float(np.max(eigenvalues))),
                ResultMetric("Mean rotation angle", _angle_deg(mean_matrix), "°"),
            ),
            explanation=(
                "Averaging rotation matrices entry by entry does not give a rotation; the "
                "quaternion eigen-mean does, and is the least-squares (chordal) mean."
            ),
        )
    )

    # -- Step 3 ----------------------------------------------------------------------
    eq.add(
        mm.sub(mm.mi("r"), mm.mi("i")),
        "=",
        mm.mi("ω"),
        mm.fenced(mm.row(mm.sub(_tilde_v(), mm.mi("i")), transpose(_bold("R")))),
        lead="Each pair's residual is its angle from the fitted relationship:",
        note="For one pair it is zero by construction and says nothing about the measurement.",
    )
    stages.append(
        stage(
            "derivation-residuals",
            "Step 3. How far each pair sits from the fit",
            f"Largest residual {max(residuals):.3f}°.",
            eq,
            table=ResultTable(
                columns=(
                    Column("pair", "Pair", numeric=True),
                    Column("weight", "Weight", numeric=True, digits=3),
                    Column("residual", "Residual", "°", numeric=True, digits=3),
                ),
                rows=tuple(
                    {"pair": i + 1, "weight": float(w[i]), "residual": float(residuals[i])}
                    for i in range(count)
                ),
                caption="Residual of every pair from the fitted rotation.",
            ),
            explanation=(
                "Residuals of a degree or two are EBSD scatter plus the natural spread of a "
                "transformation; one pair far above the others belongs to another parent "
                "grain or another relationship."
            ),
        )
    )

    # -- Step 4 ----------------------------------------------------------------------
    eq.add(
        mm.sub(mm.mi("θ"), mm.mi("n")),
        "=",
        mm.under(
            mm.mo("min"),
            mm.row(_bold("S", "c"), mm.mo(","), _bold("S", "p")),
        ),
        mm.mi("ω"),
        mm.fenced(
            mm.row(
                _bold("S", "c"),
                _bold("R"),
                _bold("S", "p"),
                transpose(mm.sub(_bold("R"), mm.mi("n"))),
            )
        ),
        lead=(
            "A named relationship Rₙ (Kurdjumov–Sachs, Burgers, …) is identified by its "
            "symmetry-reduced distance from the fit:"
        ),
        note=f"Named when θₙ is within {tolerance_deg:g}° and clearly ahead of the runner-up.",
    )
    stages.append(
        stage(
            "derivation-naming",
            "Step 4. Which named relationship is it?",
            "; ".join(f"{name} {value:.3f}°" for name, value in catalog[:3]) + ".",
            eq,
            table=ResultTable(
                columns=(
                    Column("name", "Relationship"),
                    Column("theta", "θₙ", "°", numeric=True, digits=3),
                ),
                rows=tuple({"name": name, "theta": float(value)} for name, value in catalog),
                caption="Distance from the fit to every catalogued relationship.",
            ),
            explanation=(
                "θₙ is a different angle from the residuals: the residuals measure scatter "
                "among the pairs, θₙ how far their common relationship is from a textbook one."
            ),
        )
    )
    return tuple(stages)


def _tilde_v() -> mm.Node:
    return {
        "tag": "mover",
        "attrs": {"accent": "true"},
        "children": [mm.mi("V", font="bold"), mm.mo("˜", stretchy="false")],
    }
