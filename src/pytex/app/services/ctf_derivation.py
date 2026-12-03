# ruff: noqa: RUF001
"""Step-by-step derivation of the objective-lens contrast transfer function.

What it does
    Writes the weak-phase-object transfer function the way a textbook does
    (Williams & Carter ch. 28; Kirkland, Advanced Computing in Electron
    Microscopy, ch. 3) with this lens's numbers substituted: the relativistic
    wavelength, the aberration phase χ(q), the coherence envelopes, and the two
    resolutions read from them -- the first zero of sin χ and the frequency at
    which the envelope falls to 1/e².

Every number is evaluated here from the same aberration object the result
used; the tests hold the derived resolutions to the reported ones.
"""

from __future__ import annotations

import math
from typing import Any

from pytex.app import mathml as mm
from pytex.app.derivation import Equations, quantity, sig, stage
from pytex.app.results import ResultMetric, ResultStage

__all__ = ["ctf_derivation"]


def _fn(name: str, argument: mm.Node) -> mm.Node:
    return mm.row(mm.space(0.17), mm.function(name, argument))


def _pow(node: mm.Node, power: int) -> mm.Node:
    return mm.sup(node, mm.mn(str(power)))


def ctf_derivation(*, aberrations: Any, ctf: Any) -> tuple[ResultStage, ...]:
    """Four steps: wavelength, χ(q), envelopes, and the two resolutions."""

    eq = Equations()
    stages: list[ResultStage] = []
    lam = mm.symbol("wavelength")
    q = mm.mi("q")
    defocus = mm.symbol("defocus")
    cs = mm.symbol("spherical_aberration")
    c5 = mm.symbol("spherical_aberration_5th")
    spread = mm.symbol("focal_spread")
    energy = float(aberrations.energy_kev)
    wavelength = float(aberrations.wavelength_angstrom)
    df = float(aberrations.defocus_angstrom)
    cs_a = float(aberrations.cs_angstrom)
    c5_a = float(aberrations.c5_angstrom)
    delta = float(aberrations.focal_spread_angstrom)
    alpha = float(aberrations.convergence_semiangle_mrad) * 1e-3
    volts = energy * 1e3

    # -- Step 1: wavelength --------------------------------------------------------------
    eq.add(
        lam,
        "=",
        mm.frac(
            mm.mi("h"),
            _sqrt(
                mm.row(
                    mm.mn("2"),
                    mm.sub(mm.mi("m"), mm.mn("0")),
                    mm.mi("e"),
                    mm.mi("V"),
                    mm.fenced(
                        mm.row(
                            mm.mn("1"),
                            "+",
                            mm.frac(
                                mm.row(mm.mi("e"), mm.mi("V")),
                                mm.row(
                                    mm.mn("2"), mm.sub(mm.mi("m"), mm.mn("0")), _pow(mm.mi("c"), 2)
                                ),
                            ),
                        )
                    ),
                )
            ),
        ),
        "=",
        mm.frac(
            sig(12.26426, 7),
            _sqrt(
                mm.row(
                    sig(volts, 6), mm.fenced(mm.row(mm.mn("1"), "+", sig(0.97848e-6 * volts, 6)))
                )
            ),
        ),
        "=",
        quantity(wavelength, "Å", 5),
        lead=(
            f"At {energy:g} kV the electrons are relativistic, so the wavelength carries the "
            "correction in eV/(2m₀c²):"
        ),
        note="With V in volts, h/√(2m₀e) = 12.26426 Å·V^½ and e/(2m₀c²) = 0.97848 × 10⁻⁶ V⁻¹.",
    )
    stages.append(
        stage(
            "derivation-wavelength",
            "Step 1. The electron wavelength",
            f"λ = {wavelength:.5f} Å at {energy:g} kV.",
            eq,
            explanation=(
                "Ignoring the relativistic term at 200 kV makes λ about 10% too long, and every "
                "aberration term scales with a power of λ."
            ),
        )
    )

    # -- Step 2: the aberration phase ---------------------------------------------------
    eq.add(
        mm.row(mm.mi("χ"), mm.fenced(q)),
        "=",
        mm.mi("π"),
        defocus,
        lam,
        _pow(q, 2),
        "+",
        mm.frac(mm.mi("π"), mm.mn("2")),
        cs,
        _pow(lam, 3),
        _pow(q, 4),
        "+",
        mm.frac(mm.mi("π"), mm.mn("3")),
        c5,
        _pow(lam, 5),
        _pow(q, 6),
        lead=(
            "A round lens delays the wave scattered to spatial frequency q by the aberration "
            "phase (Δf < 0 is underfocus):"
        ),
    )
    eq.add(
        mm.row(mm.mi("T"), mm.fenced(q)),
        "=",
        _fn("sin", mm.row(mm.mi("χ"), mm.fenced(q))),
        mm.space(0.17),
        mm.sub(mm.mi("E"), mm.mi("t")),
        mm.fenced(q),
        mm.space(0.17),
        mm.sub(mm.mi("E"), mm.mi("s")),
        mm.fenced(q),
        mm.space(0.17),
        mm.mi("A"),
        mm.fenced(q),
        lead=(
            "For a weak phase object the image contrast at q is the phase signal times sin χ, "
            "damped by the temporal and spatial envelopes and cut by the aperture A:"
        ),
    )
    eq.add(
        defocus,
        "=",
        quantity(df, "Å", 5),
        mm.mo(","),
        mm.space(0.6),
        cs,
        "=",
        quantity(cs_a, "Å", 5),
        mm.mo(","),
        mm.space(0.6),
        c5,
        "=",
        quantity(c5_a, "Å", 5),
        lead="For this lens:",
    )
    stages.append(
        stage(
            "derivation-chi",
            "Step 2. The aberration phase and the transfer function",
            "Where sin χ is near ±1 the lens transfers that spacing with full contrast; where "
            "it crosses zero the spacing is invisible, and beyond a crossing the contrast is "
            "reversed.",
            eq,
            explanation=(
                "Defocus and Cs enter χ with different powers of q, so a chosen defocus can "
                "balance Cs over a band of frequencies (Scherzer); a corrected lens makes both "
                "small and lets C5 set the limit."
            ),
        )
    )

    # -- Step 3: envelopes ---------------------------------------------------------------
    eq.add(
        mm.row(mm.sub(mm.mi("E"), mm.mi("t")), mm.fenced(q)),
        "=",
        mm.function(
            "exp",
            mm.fenced(
                mm.row(
                    mm.mo(mm.MINUS),
                    mm.frac(mm.mn("1"), mm.mn("2")),
                    _pow(mm.mi("π"), 2),
                    _pow(lam, 2),
                    _pow(spread, 2),
                    _pow(q, 4),
                ),
                "[",
                "]",
            ),
        ),
        lead=(f"Chromatic spread smears the focus by Δ = {delta:g} Å (temporal coherence):"),
    )
    eq.add(
        mm.row(mm.sub(mm.mi("E"), mm.mi("s")), mm.fenced(q)),
        "=",
        mm.function(
            "exp",
            mm.fenced(
                mm.row(
                    mm.mo(mm.MINUS),
                    _pow(mm.mi("π"), 2),
                    _pow(mm.mi("α"), 2),
                    _pow(mm.fenced(mm.row(defocus, q, "+", cs, _pow(lam, 2), _pow(q, 3))), 2),
                ),
                "[",
                "]",
            ),
        ),
        lead=(
            f"and a beam converging over α = {alpha * 1e3:g} mrad smears the angle of incidence "
            "(spatial coherence):"
        ),
    )
    stages.append(
        stage(
            "derivation-envelopes",
            "Step 3. The coherence envelopes",
            "Both envelopes fall with q; whichever falls first sets how fine a detail can carry "
            "any contrast at all.",
            eq,
            explanation=(
                "The spatial envelope depends on defocus, so it can be made gentler by focusing; "
                "the temporal envelope cannot, which is why it usually sets the information limit."
            ),
        )
    )

    # -- Step 4: resolutions -------------------------------------------------------------
    q1 = float(ctf.first_zero_q_inv_angstrom)
    q_info = float(ctf.information_limit_q_inv_angstrom)
    if math.isfinite(q1) and q1 > 0:
        chi1 = (
            math.pi * df * wavelength * q1**2
            + 0.5 * math.pi * cs_a * wavelength**3 * q1**4
            + math.pi / 3.0 * c5_a * wavelength**5 * q1**6
        )
        eq.add(
            mm.row(mm.mi("χ"), mm.fenced(mm.sub(q, mm.mn("1")))),
            "=",
            sig(chi1, 5),
            "=",
            sig(chi1 / math.pi, 4),
            mm.mi("π"),
            mm.mo(","),
            mm.space(0.8),
            mm.sub(mm.mi("d"), mm.mi("p")),
            "=",
            mm.frac(mm.mn("1"), mm.sub(q, mm.mn("1"))),
            "=",
            mm.frac(mm.mn("1"), quantity(q1, "Å⁻¹", 5)),
            "=",
            quantity(1.0 / q1, "Å", 4),
            lead=(
                "The point resolution is the first spacing at which sin χ changes sign: up to "
                "it, every spacing is transferred with the same sign and the image can be read "
                f"directly. Here q₁ = {q1:.4f} Å⁻¹, where χ is a whole multiple of π:"
            ),
        )
    temporal_q = math.sqrt(2.0 / (math.pi * wavelength * delta)) if delta > 0 else float("nan")
    if math.isfinite(q_info) and q_info > 0:
        eq.add(
            mm.row(mm.sub(mm.mi("E"), mm.mi("t")), mm.fenced(mm.sub(q, mm.mi("i")))),
            "=",
            mm.sup(mm.mi("e"), mm.row(mm.mo(mm.MINUS), mm.mn("2"))),
            "⇒",
            mm.sub(q, mm.mi("i")),
            "=",
            _sqrt(mm.frac(mm.mn("2"), mm.row(mm.mi("π"), lam, spread))),
            "=",
            quantity(temporal_q, "Å⁻¹", 5),
            lead=(
                "The information limit is where the envelope falls to 1/e²; with the temporal "
                "envelope alone it has a closed form,"
            ),
            note=(
                f"With both envelopes the result reports qᵢ = {q_info:.4f} Å⁻¹, "
                f"dᵢ = {1.0 / q_info:.3f} Å"
                + (
                    "; the spatial envelope is negligible here."
                    if abs(q_info - temporal_q) / q_info < 0.01
                    else "; the spatial envelope pulls it in."
                )
            ),
        )
    stages.append(
        stage(
            "derivation-resolution",
            "Step 4. Point resolution and information limit",
            (f"d_p = {1.0 / q1:.3f} Å" if math.isfinite(q1) and q1 > 0 else "No zero crossing")
            + (f", d_i = {1.0 / q_info:.3f} Å." if math.isfinite(q_info) and q_info > 0 else "."),
            eq,
            metrics=tuple(
                metric
                for metric in (
                    ResultMetric("First zero q₁", q1, "Å⁻¹") if math.isfinite(q1) else None,
                    ResultMetric("Point resolution", 1.0 / q1, "Å")
                    if math.isfinite(q1) and q1 > 0
                    else None,
                    ResultMetric("Information limit", 1.0 / q_info, "Å")
                    if math.isfinite(q_info) and q_info > 0
                    else None,
                )
                if metric is not None
            ),
            explanation=(
                "Detail between the point resolution and the information limit is transferred "
                "but with alternating contrast; it can be recovered by image simulation or "
                "focal-series reconstruction, not read off the image."
            ),
        )
    )
    return tuple(stages)


def _sqrt(content: mm.Node) -> mm.Node:
    return {"tag": "msqrt", "children": [content]}
