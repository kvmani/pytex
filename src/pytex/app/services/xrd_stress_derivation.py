# ruff: noqa: RUF001
"""Step-by-step derivation of a sin²ψ residual-stress evaluation.

What it does
    Writes the stress evaluation the way a textbook derives it -- spacing to
    strain, strain to stress through the diffraction elastic constants, one
    straight line in sin²ψ per azimuth, and the tensor with its principal
    stresses -- with this measurement's numbers substituted at every step.

How the numbers are kept honest
    Every value is read from :class:`ResidualStressResult` or recomputed from
    its fields by the formula shown (σφ from a slope, the principal stresses
    from the tensor); the tests hold each to the analysis.
"""

from __future__ import annotations

import math
from typing import Any

from pytex.app import mathml as mm
from pytex.app.derivation import Equations, degrees, quantity, sig, stage
from pytex.app.results import Column, ResultMetric, ResultStage, ResultTable

__all__ = ["stress_derivation"]

_MODEL_NAMES = {
    "kroener": "Kröner",
    "reuss": "Reuss",
    "voigt": "Voigt",
    "hill": "Hill",
    "isotropic": "isotropic",
}

#: TPa⁻¹ to MPa⁻¹.
_PER_TPA_TO_PER_MPA = 1.0e-6


def _s(name: str) -> mm.Node:
    return mm.symbol(name)


def _fn(name: str, argument: mm.Node) -> mm.Node:
    return mm.row(mm.space(0.17), mm.function(name, argument))


def _fn_sq(name: str, argument: mm.Node) -> mm.Node:
    head = mm.sup(mm.mi(name, font="upright"), mm.mn("2"))
    return mm.row(mm.space(0.17), head, mm.mo("⁡"), mm.space(0.17), argument)


def _sqrt(content: mm.Node) -> mm.Node:
    return {"tag": "msqrt", "children": [content]}


def stress_derivation(*, result: Any, reflection_label: str) -> tuple[ResultStage, ...]:
    """Four steps from measured spacings to the in-plane stress tensor."""

    eq = Equations()
    stages: list[ResultStage] = []
    psi, phi = _s("stress_tilt"), _s("stress_azimuth")
    d0 = _s("d_zero")
    s1, half_s2 = _s("dec_s1"), _s("dec_half_s2")
    eps = mm.sub(mm.mi("ε"), mm.row(phi, psi))
    d_phipsi = mm.sub(mm.mi("d"), mm.row(phi, psi))
    sigma_phi = _s("sigma_phi")
    dec = result.dec
    d0_value = float(result.d0_angstrom)
    regressions = list(result.regressions)
    if not regressions:
        return ()

    # -- Step 1: strain from spacing ---------------------------------------------
    line0 = regressions[0]
    k = int(max(range(len(line0.psi_deg)), key=lambda i: abs(float(line0.psi_deg[i]))))
    d_k = float(line0.d_angstrom[k])
    psi_k = float(line0.psi_deg[k])
    eq.add(
        eps,
        "=",
        mm.frac(mm.row(d_phipsi, mm.mo(mm.MINUS), d0), d0),
        lead=(
            "Each peak position gives a spacing by Bragg's law, and the spacing measured with "
            "the specimen tilted by ψ at azimuth φ is a strain gauge along that direction:"
        ),
    )
    eq.add(
        mm.sub(mm.mi("ε"), mm.row(mm.mn(f"{line0.phi_deg:g}°"), mm.mo(","), mm.mn(f"{psi_k:g}°"))),
        "=",
        mm.frac(
            mm.row(quantity(d_k, "Å", 7), mm.mo(mm.MINUS), quantity(d0_value, "Å", 7)),
            quantity(d0_value, "Å", 7),
        ),
        "=",
        sig((d_k - d0_value) / d0_value, 4),
        lead=(
            f"For the measurement at φ = {line0.phi_deg:g}°, "
            f"ψ = {psi_k:g}°:".replace("-", "\u2212")
        ),
        note="A strain of 10⁻³ is a shift of 0.1 % in d: the reason residual stress needs "
        "peak positions to thousandths of a degree.",
    )
    stages.append(
        stage(
            "derivation-strain",
            "Step 1. From spacing to strain",
            f"d₀ = {d0_value:.6f} Å is the stress-free spacing of {reflection_label}; every "
            "measured spacing is compared with it.",
            eq,
            explanation=(
                "An error in d₀ shifts every strain by the same amount. In the biaxial "
                "evaluation it moves only the S₁ term, which is why the slope, and so σφ, is "
                "insensitive to it while σ₃₃ would not be."
            ),
        )
    )

    # -- Step 2: the elastic model -----------------------------------------------
    eq.add(
        eps,
        "=",
        half_s2,
        sigma_phi,
        _fn_sq("sin", psi),
        "+",
        s1,
        mm.fenced(mm.row(_s("sigma_11"), "+", _s("sigma_22"))),
        lead=(
            "For a biaxial surface stress, Hooke's law through the reflection's diffraction "
            "elastic constants S₁ and ½S₂ gives (Hauk 1997; Noyan & Cohen 1987)"
        ),
    )
    eq.add(
        sigma_phi,
        "=",
        _s("sigma_11"),
        _fn_sq("cos", phi),
        "+",
        _s("sigma_12"),
        _fn("sin", mm.row(mm.mn("2"), phi)),
        "+",
        _s("sigma_22"),
        _fn_sq("sin", phi),
        lead="where σφ is the normal stress along the azimuth φ in the surface,",
    )
    eq.add(
        s1,
        "=",
        quantity(dec.s1_per_tpa, "TPa⁻¹", 5),
        mm.mo(","),
        mm.space(0.8),
        half_s2,
        "=",
        quantity(dec.half_s2_per_tpa, "TPa⁻¹", 5),
        lead=f"For {reflection_label} ({_MODEL_NAMES.get(dec.model, dec.model)} model):",
        note="1 TPa⁻¹ = 10⁻⁶ MPa⁻¹. The constants belong to this reflection: a different "
        "reflection of the same material sees a different stiffness.",
    )
    stages.append(
        stage(
            "derivation-model",
            "Step 2. From strain to stress: the sin²ψ law",
            "Strain is linear in sin²ψ, and the slope is proportional to σφ. Nothing else in "
            "the equation depends on ψ.",
            eq,
            explanation=(
                "S₁ and ½S₂ are the reflection's own compliances. For an elastically anisotropic "
                "crystal they differ from reflection to reflection, which is why a stress quoted "
                "with the bulk E and ν can be off by tens of percent."
            ),
            metrics=(
                ResultMetric("S₁", float(dec.s1_per_tpa), "TPa⁻¹"),
                ResultMetric("½S₂", float(dec.half_s2_per_tpa), "TPa⁻¹"),
            ),
        )
    )

    # -- Step 3: one straight line per azimuth -------------------------------------
    m_node = mm.mi("m")
    eq.add(
        d_phipsi,
        "=",
        mm.mi("c"),
        "+",
        m_node,
        _fn_sq("sin", psi),
        mm.mo(","),
        mm.space(0.8),
        m_node,
        "=",
        d0,
        mm.space(0.17),
        half_s2,
        sigma_phi,
        lead=(
            "Multiplying by d₀, the spacings at one azimuth lie on a straight line in sin²ψ "
            "whose slope is"
        ),
        note="Fitted by weighted least squares, each spacing weighted by 1/u(d)². When tilts of "
        "both signs were measured a sin 2ψ column absorbs out-of-plane shear (ψ-splitting).",
    )
    scale = d0_value * float(dec.half_s2_per_tpa) * _PER_TPA_TO_PER_MPA
    eq.add(
        mm.sub(sigma_phi, mm.mn(f"{line0.phi_deg:g}°")),
        "=",
        mm.frac(m_node, mm.row(d0, half_s2)),
        "=",
        mm.frac(
            quantity(line0.slope_angstrom, "Å", 5),
            mm.row(
                quantity(d0_value, "Å", 7),
                mm.mo("×"),
                quantity(float(dec.half_s2_per_tpa) * _PER_TPA_TO_PER_MPA, "MPa⁻¹", 5),
            ),
        ),
        "=",
        quantity(line0.slope_angstrom / scale, "MPa", 4),
        lead=f"so the stress along φ = {line0.phi_deg:g}° is",
    )
    stages.append(
        stage(
            "derivation-lines",
            "Step 3. One line per azimuth, one stress per line",
            "; ".join(
                f"φ = {line.phi_deg:g}°: σφ = {line.sigma_phi_mpa:.0f} ± "
                f"{line.sigma_phi_uncertainty_mpa:.0f} MPa"
                for line in regressions
            )
            + ".",
            eq,
            table=ResultTable(
                columns=(
                    Column("phi", "φ", "°", numeric=True, digits=1),
                    Column("intercept", "Intercept c", "Å", numeric=True, digits=6),
                    Column("slope", "Slope m", "Å", numeric=True, digits=6),
                    Column("sigma_phi", "σφ = m/(d₀ ½S₂)", "MPa", numeric=True, digits=1),
                    Column("u", "u(σφ)", "MPa", numeric=True, digits=1),
                    Column("chi", "χ²ν", numeric=True, digits=2),
                ),
                rows=tuple(
                    {
                        "phi": float(line.phi_deg),
                        "intercept": float(line.intercept_angstrom),
                        "slope": float(line.slope_angstrom),
                        "sigma_phi": float(line.sigma_phi_mpa),
                        "u": float(line.sigma_phi_uncertainty_mpa),
                        "chi": float(line.reduced_chi_squared),
                    }
                    for line in regressions
                ),
                caption="The fitted line at every azimuth and the stress it implies.",
            ),
            explanation=(
                "u(σφ) here is the statistical part only. The quoted tensor also carries the "
                "uncertainty of d₀ and of the elastic constants, which usually dominate."
            ),
        )
    )

    # -- Step 4: the tensor and its principal stresses ----------------------------------
    fit = result.tensor
    if fit is not None and {"sigma_11", "sigma_22", "sigma_12"} <= set(fit.component_names):
        values = dict(zip(fit.component_names, (float(v) for v in fit.values_mpa), strict=True))
        s11, s22, s12 = values["sigma_11"], values["sigma_22"], values["sigma_12"]
        mean = 0.5 * (s11 + s22)
        radius = math.hypot(0.5 * (s11 - s22), s12)
        angle = 0.5 * math.degrees(math.atan2(2.0 * s12, s11 - s22))
        eq.add(
            mm.mi("σ", font="bold"),
            "=",
            mm.matrix([[s11, s12], [s12, s22]], digits=1),
            mm.space(0.2),
            mm.mi("MPa", font="upright"),
            lead=(
                "All measurements at all azimuths are fitted together for σ₁₁, σ₂₂ and σ₁₂ "
                "(Eq. 3 inside Eq. 2), giving the in-plane stress tensor"
            ),
        )
        sigma_i = mm.sub(
            mm.mi("σ"), mm.row(mm.mi("I", font="upright"), mm.mo(","), mm.mi("II", font="upright"))
        )
        eq.add(
            sigma_i,
            "=",
            mm.frac(mm.row(_s("sigma_11"), "+", _s("sigma_22")), mm.mn("2")),
            "±",
            _sqrt(
                mm.row(
                    mm.sup(
                        mm.fenced(
                            mm.frac(
                                mm.row(_s("sigma_11"), mm.mo(mm.MINUS), _s("sigma_22")), mm.mn("2")
                            )
                        ),
                        mm.mn("2"),
                    ),
                    "+",
                    mm.sup(_s("sigma_12"), mm.mn("2")),
                )
            ),
            "=",
            sig(mean, 4),
            "±",
            sig(radius, 4),
            lead="Its eigenvalues are the principal stresses,",
        )
        eq.add(
            mm.mi("α"),
            "=",
            mm.frac(mm.mn("1"), mm.mn("2")),
            mm.function(
                "atan2",
                mm.row(
                    mm.mn("2"),
                    _s("sigma_12"),
                    mm.mo(","),
                    _s("sigma_11"),
                    mm.mo(mm.MINUS),
                    _s("sigma_22"),
                ),
            ),
            "=",
            degrees(angle, 4),
            lead="and σI lies at an angle α from S1:",
        )
        stages.append(
            stage(
                "derivation-tensor",
                "Step 4. The stress tensor and its principal stresses",
                f"σI = {mean + radius:.0f} MPa and σII = {mean - radius:.0f} MPa, σI at "
                f"{angle:.0f}° from S1. Negative is compressive.",
                eq,
                explanation=(
                    "The principal stresses are the largest and smallest normal stresses in the "
                    "surface; along α there is no in-plane shear. Their uncertainties are in the "
                    "result highlights."
                ),
                metrics=(
                    ResultMetric("σI", mean + radius, "MPa"),
                    ResultMetric("σII", mean - radius, "MPa"),
                    ResultMetric("Angle of σI from S1", angle, "°"),
                ),
            )
        )
    return tuple(stages)
