# ruff: noqa: RUF001
"""The staged residual-stress report: scan, peaks, lines, tensor and uncertainty budget.

Private part of :mod:`pytex.app.services.xrd_stress`, which imports it.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from pytex.app.results import (
    ResultFigure,
    ResultMetric,
    ResultStage,
    ResultTable,
)
from pytex.app.services._xrd_stress_inputs import (
    _EXCLUDED_COLUMNS,
    _LINE_COLUMNS,
    _METHOD_LABELS,
    _MODEL_LABELS,
    _PEAK_COLUMNS,
    _SCAN_COLUMNS,
    _STATE_LABELS,
    _TENSOR_COLUMNS,
    _number,
    _phi,
)
from pytex.app.services.calculator import plane_label
from pytex.app.services.xrd_stress_report import (
    COMPONENT_LABELS,
    budget_figure,
    dec_figure,
    geometry_figure,
    mohr_figure,
    normalized_strain_residuals,
    peak_fits_figure,
    peak_quality_figure,
    peak_shift_figure,
    sigma_phi_figure,
    sin2psi_figure,
    splitting_figure,
    strain_figure,
    strain_residual_figure,
    stress_correlation_figure,
)
from pytex.diffraction.xrd import RadiationSpec
from pytex.diffraction.xrd_residual_stress import (
    ResidualStressResult,
    Sin2PsiMeasurement,
)
from pytex.properties.tensors import StiffnessTensor


def _stages(
    *,
    request: dict[str, Any],
    spec: Any,
    label: str,
    radiation: RadiationSpec,
    bragg: float,
    d0_tabulated: float,
    result: ResidualStressResult,
    measurement: Sin2PsiMeasurement | None,
    true_stress: np.ndarray | None,
    stiffness: StiffnessTensor | None,
    stiffness_note: str,
    reflection: tuple[int, int, int],
    cubic: bool,
    phase: Any,
) -> tuple[ResultStage, ...]:
    fit = result.tensor
    stages: list[ResultStage] = []

    # -- Result: the tensor ------------------------------------------------
    if fit is not None:
        index = {
            "sigma_11": (0, 0),
            "sigma_22": (1, 1),
            "sigma_12": (0, 1),
            "sigma_13": (0, 2),
            "sigma_23": (1, 2),
            "sigma_33": (2, 2),
        }
        tensor_rows = []
        for position, name in enumerate(fit.component_names):
            i, j = index[name]
            tensor_rows.append(
                {
                    "component": COMPONENT_LABELS[name],
                    "value_mpa": float(fit.values_mpa[position]),
                    "combined_mpa": float(fit.combined_uncertainty_mpa[position]),
                    "statistical_mpa": float(fit.budget_mpa["statistical"][position]),
                    "d0_mpa": (
                        float(fit.budget_mpa["d0"][position]) if "d0" in fit.budget_mpa else None
                    ),
                    "dec_mpa": (
                        float(fit.budget_mpa["elastic constants"][position])
                        if "elastic constants" in fit.budget_mpa
                        else None
                    ),
                    "monte_carlo_mpa": (
                        None
                        if fit.monte_carlo_uncertainty_mpa is None
                        else float(fit.monte_carlo_uncertainty_mpa[position])
                    ),
                    "true_mpa": None if true_stress is None else float(true_stress[i, j]),
                }
            )
        principal = fit.in_plane_principal()
        equivalent, equivalent_u = fit.von_mises()
        figures = [figure for figure in (sigma_phi_figure(result), mohr_figure(result)) if figure]
        stages.append(
            ResultStage(
                key="stress_tensor",
                title="The stress tensor",
                section="result",
                summary=(
                    f"{_STATE_LABELS[fit.stress_state]} evaluation of all {len(result.peaks)} "
                    f"positions in one weighted least-squares fit: strain-fit χ²ν = "
                    f"{fit.reduced_chi_squared:.2f} on {fit.degrees_of_freedom} degrees of "
                    "freedom."
                    + (
                        " The demonstration's generating stress is listed beside each "
                        "component, so the answer can be judged against the truth."
                        if true_stress is not None
                        else ""
                    )
                ),
                metrics=(
                    ResultMetric("σI", round(principal["sigma_I_mpa"], 2), units="MPa"),
                    ResultMetric("σII", round(principal["sigma_II_mpa"], 2), units="MPa"),
                    ResultMetric(
                        "Direction of σI from S1", round(principal["angle_deg"], 2), units="°"
                    ),
                    ResultMetric("von Mises equivalent", round(equivalent, 2), units="MPa"),
                    ResultMetric("u(von Mises)", round(equivalent_u, 2), units="MPa"),
                ),
                table=ResultTable(
                    columns=_TENSOR_COLUMNS,
                    rows=tuple(tensor_rows),
                    caption="Each free component with its standard uncertainty, source by source.",
                ),
                explanation=(
                    "The components are in the specimen frame S1 S2 S3 (S3 the surface normal), "
                    "tensile positive. The principal stresses are the eigenvalues of the in-plane "
                    "2 × 2 block, their direction ½·atan2(2σ12, σ11 − σ22) from S1; their "
                    "uncertainties are the combined covariance propagated through those "
                    "functions. The von Mises equivalent is √(3/2 s:s) of the deviator."
                ),
                figures=tuple(figures),
            )
        )
        budget = budget_figure(result)
        stages.append(
            ResultStage(
                key="uncertainty_budget",
                title="Uncertainty budget",
                section="result",
                summary=_budget_summary(result),
                metrics=tuple(
                    ResultMetric(
                        f"Largest source for {COMPONENT_LABELS[name]}",
                        _largest_source(fit.budget_mpa, k),
                    )
                    for k, name in enumerate(fit.component_names)
                ),
                explanation=(
                    "Statistical: (AᵀWA)⁻¹ from the peak-position uncertainties, multiplied by "
                    "χ²ν when that exceeds one (the Birge ratio), so unexplained scatter widens "
                    "it. d₀: the exact sensitivity of the linear solution to d₀ times u(d₀). "
                    "Elastic constants: the sensitivities to S₁ and ½S₂ times their standard "
                    "uncertainties. The sources are independent and add in quadrature (GUM). The "
                    "Monte Carlo column redraws every input from its uncertainty and refits; "
                    "agreement with the combined column confirms that the linearization holds."
                ),
                figures=(budget,) if budget is not None else (),
            )
        )
    else:
        stages.append(
            ResultStage(
                key="stress_tensor",
                title="The stress tensor",
                section="result",
                status="warning",
                summary=(
                    "No tensor was determined: "
                    + (result.tensor_unavailable_reason or "the data do not constrain it.")
                    + " The stress along each measured azimuth is still read from its slope."
                ),
            )
        )

    # -- Evidence: the measurement ------------------------------------------
    if measurement is not None:
        scan_rows = tuple(
            {
                "phi_deg": scan.phi_deg,
                "psi_deg": scan.psi_deg,
                "sin2psi": float(np.sin(np.deg2rad(scan.psi_deg)) ** 2),
                "points": len(scan.pattern),
                "two_theta_min_deg": float(scan.pattern.two_theta_deg[0]),
                "two_theta_max_deg": float(scan.pattern.two_theta_deg[-1]),
                "maximum_counts": float(np.max(scan.pattern.intensity)),
            }
            for scan in measurement.scans
        )
        stages.append(
            ResultStage(
                key="measurement",
                title="The measurement",
                section="evidence",
                status="info",
                summary=(
                    f"{len(measurement)} scans of {label} with {radiation.name} "
                    f"({measurement.geometry}-tilting): "
                    f"{len({round(s.phi_deg % 360.0, 6) for s in measurement.scans})} azimuth(s), "
                    f"{len({round(s.psi_deg, 6) for s in measurement.scans})} tilt(s). The "
                    f"stress-free reflection lies at 2θ = {bragg:.3f}°."
                ),
                table=ResultTable(
                    columns=_SCAN_COLUMNS, rows=scan_rows, caption="Each scan as measured."
                ),
                explanation=(
                    "Tilts equally spaced in sin²ψ spread the points evenly along the line whose "
                    "slope is wanted; tilts of both signs test for shear; azimuths not 180° apart "
                    "fix the in-plane tensor."
                ),
                figures=(geometry_figure(result), peak_shift_figure(measurement, result)),
            )
        )
    else:
        stages.append(
            ResultStage(
                key="measurement",
                title="The measurement",
                section="evidence",
                status="info",
                summary=(
                    f"{len(result.peaks)} supplied peak positions of {label} with "
                    f"{radiation.name}; no scans, so no profile was located here."
                    + (
                        " No position carried an uncertainty, so the stress uncertainty is "
                        "taken from the scatter alone."
                        if all(peak.uncertainty_is_nominal for peak in result.peaks)
                        else ""
                    )
                ),
                figures=(geometry_figure(result),),
            )
        )

    # -- Evidence: the peaks ------------------------------------------------
    peak_rows = tuple(
        {
            "phi_deg": peak.phi_deg,
            "psi_deg": peak.psi_deg,
            "two_theta_deg": peak.two_theta_deg,
            "two_theta_uncertainty_mdeg": 1000.0 * peak.two_theta_uncertainty_deg,
            "fwhm_deg": _number(peak.fwhm_deg),
            "height": _number(peak.height),
            "reduced_chi_squared": _number(peak.reduced_chi_squared),
            "status": "converged" if peak.converged else "check",
        }
        for peak in result.peaks
    )
    methods = {peak.method for peak in result.peaks}
    method_label = ", ".join(_METHOD_LABELS[method] for method in sorted(methods))
    u_values = np.array([peak.two_theta_uncertainty_deg for peak in result.peaks])
    peak_figures: list[ResultFigure] = []
    if measurement is not None:
        peak_figures.append(peak_fits_figure(measurement, result))
        peak_figures.append(peak_quality_figure(result))
    stages.append(
        ResultStage(
            key="peak_positions",
            title="Peak positions",
            section="evidence",
            status="ok" if all(peak.converged for peak in result.peaks) else "warning",
            summary=(
                f"{len(result.peaks)} positions by {method_label.lower()}"
                + (
                    ", after the LPA correction"
                    if any(p.lpa_corrected for p in result.peaks)
                    else ""
                )
                + (", after Kα2 stripping" if any(p.kalpha2_stripped for p in result.peaks) else "")
                + f". Median u(2θ) = {1000.0 * float(np.median(u_values)):.2f} m°."
            ),
            metrics=(
                ResultMetric(
                    "Median u(2θ)", round(1000.0 * float(np.median(u_values)), 3), units="m°"
                ),
                ResultMetric(
                    "Largest u(2θ)", round(1000.0 * float(np.max(u_values)), 3), units="m°"
                ),
                ResultMetric("Located cleanly", sum(1 for p in result.peaks if p.converged)),
            ),
            table=ResultTable(columns=_PEAK_COLUMNS, rows=peak_rows, caption="Every located peak."),
            explanation=(
                "u(2θ) is the standard uncertainty of the position: from the profile-fit "
                "covariance scaled by that window's χ²ν, or propagated from the counting "
                "statistics for the parabola and the centroid. It becomes u(d) = d·cotθ·u(θ), "
                "the weight of the point in every fit that follows. The peak-fit χ²ν judges one "
                "profile against its counts; it is a different number from the strain-fit χ²ν."
            ),
            figures=tuple(peak_figures),
        )
    )

    # -- Evidence: the sin²ψ lines ------------------------------------------
    line_rows = tuple(
        {
            "phi_deg": line.phi_deg,
            "tilts": int(line.psi_deg.size),
            "intercept_angstrom": line.intercept_angstrom,
            "slope_mangstrom": 1000.0 * line.slope_angstrom,
            "slope_uncertainty_mangstrom": 1000.0 * line.slope_uncertainty_angstrom,
            "sigma_phi_mpa": line.sigma_phi_mpa,
            "sigma_phi_uncertainty_mpa": line.sigma_phi_uncertainty_mpa,
            "tau_phi_mpa": _number(line.tau_phi_mpa),
            "tau_phi_uncertainty_mpa": _number(line.tau_phi_uncertainty_mpa),
            "curvature_t": _number(line.curvature_t),
            "reduced_chi_squared": _number(line.reduced_chi_squared),
            "r_squared": _number(line.r_squared),
        }
        for line in result.regressions
    )
    stages.append(
        ResultStage(
            key="sin2psi_lines",
            title="d against sin²ψ at each azimuth",
            section="evidence",
            summary=(
                "At every azimuth d falls on a straight line in sin²ψ whose slope is "
                "d₀·½S₂·σφ: "
                + "; ".join(
                    f"{_phi()} = {line.phi_deg:g}°: σ{_phi()} = {line.sigma_phi_mpa:.0f} ± "
                    f"{line.sigma_phi_uncertainty_mpa:.0f} MPa"
                    for line in result.regressions
                )
                + "."
            ),
            table=ResultTable(
                columns=_LINE_COLUMNS, rows=line_rows, caption="The weighted line at each azimuth."
            ),
            explanation=(
                "Weighted least squares of d = c₀ + c₁·sin²ψ (+ c₂·sin2ψ when both signs of ψ "
                "were measured), with weights 1/u(d)²; uncertainties scaled by √χ²ν when it "
                "exceeds one. σφ − σ33 = c₁/(d₀·½S₂) and τφ = c₂/(d₀·½S₂). This is the "
                "classical evaluation, independent of the joint tensor fit, and the two should "
                "agree azimuth by azimuth."
            ),
            figures=(sin2psi_figure(result), strain_figure(result)),
        )
    )

    # -- Diagnostics --------------------------------------------------------
    diagnostic_figures = [
        figure
        for figure in (strain_residual_figure(result), stress_correlation_figure(result))
        if figure is not None
    ]
    if fit is not None:
        normalized = normalized_strain_residuals(result)
        outside = int(np.sum(np.abs(normalized) > 3.0))
        stages.append(
            ResultStage(
                key="fit_residuals",
                title="Residuals and correlations of the stress fit",
                section="diagnostics",
                status=("warning" if fit.reduced_chi_squared > 3.0 or outside > 0 else "ok"),
                summary=(
                    f"Strain-fit χ²ν = {fit.reduced_chi_squared:.2f}; {outside} of "
                    f"{normalized.size} residuals beyond ±3u; root-mean-square residual "
                    f"{1e6 * float(np.sqrt(np.mean(fit.residual_strain**2))):.1f} × 10⁻⁶."
                ),
                metrics=(
                    ResultMetric("Strain-fit χ²ν", round(fit.reduced_chi_squared, 4)),
                    ResultMetric("Degrees of freedom", fit.degrees_of_freedom),
                    ResultMetric("Residuals beyond ±3u", outside),
                ),
                explanation=(
                    "Under a correct model with correct uncertainties the normalized residuals "
                    "scatter as a unit normal. The correlation matrix says which components the "
                    "chosen directions separate well; σ11 and σ22 share the d₀ and S₁ terms."
                ),
                figures=tuple(diagnostic_figures),
            )
        )
    suggested = result.suggested_outliers()
    if result.excluded_indices or suggested:
        excluded_rows = tuple(
            {
                "phi_deg": result.peaks[index].phi_deg,
                "psi_deg": result.peaks[index].psi_deg,
                "two_theta_deg": result.peaks[index].two_theta_deg,
                "normalized_residual": (
                    None
                    if result.deleted_residuals is None
                    else _number(float(result.deleted_residuals[index]))
                ),
                "state": "excluded" if not result.included_mask[index] else "suggested",
            }
            for index in (*result.excluded_indices, *suggested)
        )
        stages.append(
            ResultStage(
                key="excluded_measurements",
                title="Excluded and suspect measurements",
                section="diagnostics",
                status="warning" if suggested else "info",
                summary=(
                    (
                        f"{len(result.excluded_indices)} measurement(s) were excluded by the "
                        "analyst and entered no fit. "
                        if result.excluded_indices
                        else ""
                    )
                    + (
                        f"{len(suggested)} included measurement(s) lie more than 3.5 of their own "
                        "standard uncertainties from the tensor fitted without them: candidates "
                        "to inspect in the peak-fit figure, and to exclude "
                        "by clicking them in the d against sin²ψ plot if the peak location is "
                        "bad."
                        if suggested
                        else "No included measurement lies more than 3.5u from the tensor "
                        "fitted without it."
                    )
                ),
                table=ResultTable(
                    columns=_EXCLUDED_COLUMNS,
                    rows=excluded_rows,
                    caption=(
                        "Deleted residual: each point's strain residual against the tensor "
                        "fitted without it, in units of its standard uncertainty (Birge-scaled). "
                        "A large value confirms an exclusion and a small one questions it."
                    ),
                ),
                explanation=(
                    "Exclude a measurement when its peak was located badly — a fit that missed "
                    "the peak, a spurious reflection, a detector artefact — and say why in the "
                    "record. Do not exclude points only because they spoil a straight line: "
                    "systematic curvature or oscillation of d against sin²ψ is a stress "
                    "gradient or texture, and removing it hides the physics. The deleted "
                    "residual judges each point against a fit that never saw it, so one bad "
                    "point cannot hide itself by pulling the fit, nor make its neighbours look "
                    "bad; a good point exceeds 3.5 about once in 2000."
                ),
            )
        )
    split = splitting_figure(result)
    curved = [
        line
        for line in result.regressions
        if math.isfinite(line.curvature_t) and abs(line.curvature_t) > 3.0
    ]
    stages.append(
        ResultStage(
            key="linearity",
            title="Linearity and ψ-splitting",
            section="diagnostics",
            status="warning" if curved else "ok",
            summary=(
                (
                    "d is straight in sin²ψ at every azimuth (no sin⁴ψ term beyond 3u)."
                    if not curved
                    else "d is curved in sin²ψ at "
                    + ", ".join(f"{_phi()} = {line.phi_deg:g}°" for line in curved)
                    + ": a gradient or texture the model does not describe."
                )
                + (
                    " Tilts of both signs were measured; the branch means and half-differences "
                    "are plotted."
                    if split is not None
                    else " No tilt was measured at both signs, so shear is untested."
                )
            ),
            metrics=tuple(
                ResultMetric(
                    f"Curvature / u at {_phi()} = {line.phi_deg:g}°", _number(line.curvature_t)
                )
                for line in result.regressions
            ),
            explanation=(
                "Curvature test: the line is refitted with an added sin⁴ψ term and its "
                "coefficient compared with its own uncertainty. ψ-splitting: at each |ψ| "
                "measured at both signs, a₁ = (d₊ + d₋)/2 is shear-free and a₂ = (d₊ − d₋)/2 = "
                "d₀·½S₂·τφ·sin|2ψ| (Dölle–Hauk)."
            ),
            figures=(split,) if split is not None else (),
        )
    )

    # -- Method --------------------------------------------------------------
    stages.append(
        ResultStage(
            key="theory",
            title="Theory: from peak shift to stress",
            section="method",
            status="info",
            summary=(
                "The spacing measured along a direction is a strain gauge along that direction; "
                "the tilt orients the gauge. Hooke's law through the reflection's diffraction "
                "elastic constants turns the strains into a stress."
            ),
            explanation=(
                "1. Bragg's law gives the spacing, d = λ/(2 sinθ), and the lattice strain along "
                "the scattering vector is ε(φ,ψ) = (d − d₀)/d₀.\n"
                "2. The scattering vector in the specimen frame is m = (cosφ sinψ, sinφ sinψ, "
                "cosψ), so ε(φ,ψ) = m·ε·m = ε11 cos²φ sin²ψ + ε12 sin2φ sin²ψ + ε22 sin²φ sin²ψ "
                "+ ε33 cos²ψ + ε13 cosφ sin2ψ + ε23 sinφ sin2ψ.\n"
                "3. For a quasi-isotropic polycrystal the grains that diffract respond through "
                "two constants: ε(φ,ψ) = ½S₂·m·σ·m + S₁·tr σ (isotropic: ½S₂ = (1 + ν)/E, "
                "S₁ = −ν/E).\n"
                "4. Expanded: ε(φ,ψ) = ½S₂[(σφ − σ33) sin²ψ + τφ sin2ψ + σ33] + S₁(σ11 + σ22 + "
                "σ33), with σφ = σ11 cos²φ + σ12 sin2φ + σ22 sin²φ and τφ = σ13 cosφ + σ23 sinφ.\n"
                "5. Plane stress (σi3 = 0): d(φ,ψ) = d₀[1 + ½S₂ σφ sin²ψ + S₁(σ11 + σ22)] — "
                "linear in sin²ψ with slope d₀·½S₂·σφ.\n"
                "6. The slope is insensitive to d₀: replacing d₀ by d(ψ = 0) changes σφ by a "
                "part in 10³. The intercept is not: it carries S₁(σ11 + σ22), which is how d₀ "
                "enters the tensor."
            ),
        )
    )
    dec = result.dec
    dec_figures: list[ResultFigure] = []
    if stiffness is not None:
        candidates: list[tuple[int, int, int]] = (
            [
                (1, 1, 0),
                (2, 0, 0),
                (2, 1, 1),
                (2, 2, 0),
                (3, 1, 0),
                (2, 2, 2),
                (3, 2, 1),
                (4, 0, 0),
                (4, 2, 0),
                (3, 3, 1),
            ]
            if cubic
            else [
                (1, 0, 0),
                (0, 0, 2),
                (1, 0, 1),
                (1, 0, 2),
                (1, 1, 0),
                (1, 0, 3),
                (1, 1, 2),
                (2, 0, 1),
                (0, 0, 4),
                (2, 0, 3),
            ]
        )
        reciprocal = phase.lattice.reciprocal_basis().matrix
        dec_figures.append(
            dec_figure(
                stiffness,
                normals=[reciprocal @ np.asarray(item, dtype=float) for item in candidates],
                labels=[plane_label(item, spec=spec) for item in candidates],
                chosen_normal=reciprocal @ np.asarray(reflection, dtype=float),
                chosen_label=label,
                used=dec,
                gammas=[_gamma(item) for item in candidates] if cubic else None,
                chosen_gamma=_gamma(reflection) if cubic else None,
            )
        )
    stages.append(
        ResultStage(
            key="elastic_constants",
            title="Diffraction elastic constants",
            section="method",
            status="info",
            summary=(
                f"S₁ = {dec.s1_per_tpa:.4f} TPa⁻¹ and ½S₂ = {dec.half_s2_per_tpa:.4f} TPa⁻¹ for "
                f"{label}, from {_MODEL_LABELS[dec.model]}; {stiffness_note}. Equivalent to "
                f"E = {dec.youngs_modulus_gpa:.1f} GPa and ν = {dec.poisson_ratio:.3f} for this "
                f"reflection. Relative uncertainty {100 * dec.relative_standard_uncertainty:.1f} %."
            ),
            metrics=(
                ResultMetric("S₁", round(dec.s1_per_tpa, 5), units="TPa⁻¹"),
                ResultMetric("½S₂", round(dec.half_s2_per_tpa, 5), units="TPa⁻¹"),
                ResultMetric("E of the reflection", round(dec.youngs_modulus_gpa, 2), units="GPa"),
                ResultMetric("ν of the reflection", round(dec.poisson_ratio, 4)),
            ),
            explanation=(
                "Each grain-interaction model gives the strain of a grain per unit macroscopic "
                "stress. Reuss: the single-crystal compliance (all grains carry the same stress). "
                "Voigt: the compliance of the Voigt-averaged aggregate (all grains share the "
                "strain). Kröner: each grain an Eshelby sphere in the self-consistent effective "
                "medium, A = (C_g + C*)⁻¹(C_eff + C*), with C_eff iterated to the orientation "
                "average of C_g A. The grains that diffract have the plane normal along the "
                "scattering vector and every rotation about it; averaging over that rotation "
                "leaves S₁ (strain along the normal per unit transverse stress) and S₁ + ½S₂ "
                "(per unit stress along the normal). All the tensor algebra is done in Mandel "
                "form, where the matrix inverse is the tensor inverse."
            ),
            figures=tuple(dec_figures),
        )
    )
    stages.append(
        ResultStage(
            key="algorithm",
            title="Algorithm",
            section="method",
            status="info",
            summary="Six steps, each reported above as its own stage.",
            explanation=(
                "1. Locate the peak in every scan within the fit window about the stress-free "
                "Bragg angle: optionally divide by the LPA factor; fit a Kα1/Kα2 pseudo-Voigt "
                "with a straight background (or strip Kα2 by Rachinger's recursion and fit a "
                "parabola or take a continuous centroid); keep the position and u(2θ).\n"
                "2. Convert to d and u(d) = d·cotθ·u(θ), then to ε = (d − d₀)/d₀.\n"
                "3. At each azimuth, fit d against sin²ψ (with a sin2ψ term when both signs of ψ "
                "were measured) and test for curvature.\n"
                "4. Fit all strains at once, ε = Aσ, by weighted linear least squares for the "
                "free components of the chosen stress state (A from step 3 of the theory); "
                "with d₀ refined, fit d = d₀ + A(d₀σ), which is linear in (d₀, d₀σ).\n"
                "5. Propagate: statistical (Birge-scaled), d₀ and elastic-constant "
                "sensitivities, combined in quadrature; cross-check by Monte Carlo.\n"
                "6. Derive the principal stresses, their direction and the von Mises equivalent, "
                "with the combined covariance propagated through each."
            ),
        )
    )
    return tuple(stages)


def _largest_source(budget: Any, component: int) -> str:
    """The budget source contributing most to one component."""

    return str(max(budget, key=lambda source: float(budget[source][component])))


def _gamma(indices: tuple[int, int, int]) -> float:
    """The cubic orientation parameter (h²k² + k²l² + l²h²)/(h² + k² + l²)²."""

    first, second, third = (float(value) for value in indices)
    square = first * first + second * second + third * third
    return (
        first * first * second * second
        + second * second * third * third
        + third * third * first * first
    ) / (square * square)


def _budget_summary(result: ResidualStressResult) -> str:
    fit = result.tensor
    assert fit is not None
    total = fit.combined_uncertainty_mpa
    parts = []
    for source, values in fit.budget_mpa.items():
        share = float(np.mean(values**2 / np.maximum(total**2, 1e-30)))
        parts.append(f"{source} {100.0 * share:.0f} %")
    text = "Share of the combined variance, averaged over the components: " + ", ".join(parts)
    if fit.monte_carlo_uncertainty_mpa is not None:
        ratio = fit.monte_carlo_uncertainty_mpa / np.maximum(total, 1e-30)
        text += (
            f". The Monte Carlo standard deviations are {float(np.min(ratio)):.2f}–"
            f"{float(np.max(ratio)):.2f} times the combined uncertainties over "
            f"{fit.monte_carlo_draws} draws."
        )
    return text + "."
