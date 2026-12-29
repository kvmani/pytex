# ruff: noqa: RUF001
"""The residual-stress panel's runnable examples, in the order the panel offers them.

Private part of :mod:`pytex.app.services.xrd_stress`, which imports it.
"""

from __future__ import annotations

from pytex.app.registry import (
    REGISTRY,
    ExampleScenario,
)

REGISTRY.add_examples(
    (
        ExampleScenario(
            id="xrd.residual_stress.ferrite_shot_peened",
            title="Residual stress: ferrite (211), Cr Kα",
            panel="xrd",
            summary=(
                "A compressive biaxial stress in ferrite, measured at three azimuths and nine "
                "tilts of both signs — the textbook sin²ψ measurement, with a known answer."
            ),
            teaches=(
                "Every d against sin²ψ line falls with tilt — compressive stress — and the three "
                "slopes fix the in-plane tensor. The recovered components match the generating "
                "stress within their uncertainties, and the budget shows u(d₀) dominating "
                "σ11 and σ22 while barely touching σ12."
            ),
            operation="xrd.residual_stress",
            request={"phase": {"builtin": "fe_bcc"}, "reflection": [2, 1, 1]},
        ),
        ExampleScenario(
            id="xrd.residual_stress.psi_splitting",
            title="Residual stress: ψ-splitting from out-of-plane shear",
            panel="xrd",
            summary=(
                "The same ferrite measurement with σ13 = 60 MPa: the ψ > 0 and ψ < 0 branches "
                "separate, and the evaluation with shear components recovers it."
            ),
            teaches=(
                "Out-of-plane shear opens the d against sin²ψ line into two branches. The a₂ "
                "half-difference is a straight line in sin|2ψ| whose slope is τφ, largest at "
                "φ = 0° where τφ = σ13."
            ),
            operation="xrd.residual_stress",
            request={
                "phase": {"builtin": "fe_bcc"},
                "reflection": [2, 1, 1],
                "true_sigma_13_mpa": 60.0,
                "stress_state": "biaxial_shear",
            },
        ),
        ExampleScenario(
            id="xrd.residual_stress.outlier",
            title="Residual stress: find and exclude a bad measurement",
            panel="xrd",
            summary=(
                "The ferrite measurement with one bad point — its peak displaced by 0.25° at "
                "φ = 45°, ψ = 30° — to find in the d against sin²ψ plot and exclude by clicking."
            ),
            teaches=(
                "The bad point sits far off its line, is ringed as a suggested outlier, and "
                "drags σ12 and the strain-fit χ²ν up. Click it in the plot and press Refit: it "
                "turns into a red cross, χ²ν falls back towards one and the tensor returns to the "
                "generating stress, while the point stays on the page for review."
            ),
            operation="xrd.residual_stress",
            request={
                "phase": {"builtin": "fe_bcc"},
                "reflection": [2, 1, 1],
                "demo_bad_points": "45 30",
            },
        ),
        ExampleScenario(
            id="xrd.residual_stress.synchrotron",
            title="Residual stress: synchrotron, 0.5 Å, χ-tilting",
            panel="xrd",
            summary=(
                "The ferrite (211) measurement at a synchrotron: a monochromatic 0.5 Å (24.8 keV) "
                "beam, polarized in the orbit plane, with χ-tilting and sharp peaks."
            ),
            teaches=(
                "At 0.5 Å the reflection sits near 2θ = 25°, so the peak shifts are small, and "
                "ω-tilting to 45° would take the beam below the surface — which is why "
                "synchrotron stress work uses χ-tilting. No Kα2 line is fitted, and the stress "
                "matches the laboratory measurement of the same specimen."
            ),
            operation="xrd.residual_stress",
            request={
                "phase": {"builtin": "fe_bcc"},
                "reflection": [2, 1, 1],
                "radiation": "monochromatic",
                "wavelength_angstrom": 0.5,
                "polarization_fraction": 0.95,
                "geometry": "chi",
                "demo_fwhm_deg": 0.3,
                "expected_fwhm_deg": 0.3,
                "window_deg": 3.0,
            },
        ),
        ExampleScenario(
            id="xrd.residual_stress.nickel_cu",
            title="Residual stress: nickel (420), Cu Kα, Reuss constants",
            panel="xrd",
            summary=(
                "A tensile stress in nickel on the (420) reflection at 2θ ≈ 155° with Cu Kα, "
                "using the Reuss constants and the parabola peak location."
            ),
            teaches=(
                "Rising lines mean tension. Change the elastic-constant model to Voigt and "
                "watch every stress scale by the ratio of the ½S₂ values — the elastic "
                "constants are a systematic, not a statistical, uncertainty."
            ),
            operation="xrd.residual_stress",
            request={
                "phase": {"builtin": "ni_fcc"},
                "reflection": [4, 2, 0],
                "radiation": "cu_ka_doublet",
                "dec_model": "reuss",
                "peak_method": "parabola",
                "true_sigma_11_mpa": 250.0,
                "true_sigma_22_mpa": 120.0,
                "true_sigma_12_mpa": -40.0,
                "demo_fwhm_deg": 0.8,
                "expected_fwhm_deg": 0.8,
            },
        ),
    )
)
