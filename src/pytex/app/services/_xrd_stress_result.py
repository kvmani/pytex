# ruff: noqa: RUF001
"""The residual-stress result: headline numbers, warnings, figures and the table.

Private part of :mod:`pytex.app.services.xrd_stress`, which imports it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pytex.app.derivation import after_result
from pytex.app.results import (
    AppResult,
    ResultTable,
)
from pytex.app.services._xrd_stress_inputs import (
    _CITATION_DOELLE,
    _CITATION_GUM,
    _CITATION_HAUK,
    _CITATION_KROENER,
    _CITATION_MACHERAUCH,
    _CITATION_NOYAN_COHEN,
    _CITATION_NPL,
    _CITATION_SIMMONS,
    _CITATION_WELZEL,
    _MODEL_LABELS,
    _POINT_COLUMNS,
    _number,
    _phi,
)
from pytex.app.services._xrd_stress_stages import _stages
from pytex.app.services.xrd_stress_derivation import stress_derivation
from pytex.app.services.xrd_stress_report import (
    COMPONENT_LABELS,
    normalized_strain_residuals,
    stress_highlights,
    stress_warnings,
)
from pytex.diffraction.xrd import RadiationSpec
from pytex.diffraction.xrd_residual_stress import (
    ResidualStressResult,
    Sin2PsiMeasurement,
    strain_design_matrix,
)
from pytex.properties.tensors import StiffnessTensor


def _build_result(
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
) -> AppResult:
    fit = result.tensor
    normalized = normalized_strain_residuals(result)
    rows = []
    for index, peak in enumerate(result.peaks):
        rows.append(
            {
                "phi_deg": peak.phi_deg,
                "psi_deg": peak.psi_deg,
                "sin2psi": peak.sin2psi,
                "two_theta_deg": peak.two_theta_deg,
                "two_theta_uncertainty_mdeg": 1000.0 * peak.two_theta_uncertainty_deg,
                "d_angstrom": float(result.d_angstrom[index]),
                "d_uncertainty_angstrom": float(result.d_uncertainty_angstrom[index]),
                "strain_micro": 1e6 * float(result.strain[index]),
                "strain_uncertainty_micro": 1e6 * float(result.strain_uncertainty[index]),
                "fitted_strain_micro": (
                    None if fit is None else 1e6 * float(fit.fitted_strain[index])
                ),
                "normalized_residual": (None if fit is None else _number(float(normalized[index]))),
                "used": "yes" if bool(result.included_mask[index]) else "excluded",
            }
        )

    warnings = stress_warnings(
        result, measurement=measurement, stress_state=str(request["stress_state"])
    )
    highlights = stress_highlights(result)

    if fit is not None:
        principal = fit.in_plane_principal()
        parts = ", ".join(
            f"{COMPONENT_LABELS[name]} = {value:.0f} ± {u:.0f} MPa"
            for name, value, u in zip(
                fit.component_names, fit.values_mpa, fit.combined_uncertainty_mpa, strict=True
            )
        )
        answer = (
            f"{parts}; in-plane principal stresses σI = {principal['sigma_I_mpa']:.0f} and "
            f"σII = {principal['sigma_II_mpa']:.0f} MPa, σI at {principal['angle_deg']:.0f}° "
            f"from S1"
        )
    else:
        answer = "; ".join(
            f"σ{_phi()} = {line.sigma_phi_mpa:.0f} ± {line.sigma_phi_uncertainty_mpa:.0f} MPa at "
            f"{_phi()} = {line.phi_deg:g}°"
            for line in result.regressions
        )
    summary = (
        f"{answer}. From the {label} reflection of {spec.name} with {radiation.name} at "
        f"2θ ≈ {bragg:.1f}°: {len(result.peaks)} peak positions at "
        f"{len(result.regressions)} azimuth(s), d₀ = {result.d0_angstrom:.6f} Å"
        + (" (refined under plane stress)" if result.d0_refined else "")
        + (
            f"; {len(result.excluded_indices)} of {len(result.peaks)} measurements excluded "
            "by the analyst"
            if result.excluded_indices
            else ""
        )
        + f", elastic constants from {_MODEL_LABELS[result.dec.model].split(' (')[0]} "
        f"(½S₂ = {result.dec.half_s2_per_tpa:.3f} TPa⁻¹). The ± values are combined standard "
        "uncertainties; tensile stress is positive."
        + (
            f" {len(warnings)} check{'s' if len(warnings) != 1 else ''} below "
            f"{'need' if len(warnings) != 1 else 'needs'} attention."
            if warnings
            else " No reliability check failed."
        )
    )

    stages = after_result(_stages(
        request=request,
        spec=spec,
        label=label,
        radiation=radiation,
        bragg=bragg,
        d0_tabulated=d0_tabulated,
        result=result,
        measurement=measurement,
        true_stress=true_stress,
        stiffness=stiffness,
        stiffness_note=stiffness_note,
        reflection=reflection,
        cubic=cubic,
        phase=phase,
    ), stress_derivation(result=result, reflection_label=label))

    notes: list[str] = []
    if measurement is not None and measurement.synthetic and true_stress is not None:
        notes.append(
            "The scans were generated, not measured: the reflection of the tabulated cell "
            f"(d₀ = {d0_tabulated:.6f} Å) strained by σ11 = {true_stress[0, 0]:g}, σ22 = "
            f"{true_stress[1, 1]:g}, σ12 = {true_stress[0, 1]:g}, σ13 = {true_stress[0, 2]:g}, "
            f"σ23 = {true_stress[1, 2]:g} MPa through the same elastic constants, as a Kα1/Kα2 "
            "pseudo-Voigt doublet broadened as 1/cosψ, shaped by the LPA factor, with Poisson "
            "counting noise. Enter a different stress-free lattice parameter to see what a "
            "wrong d₀ does: the slopes barely move, σ11 + σ22 does."
        )
    notes.append(
        "This is the macroscopic stress averaged over the depth the X-rays reach (a few "
        "micrometres in steel with Cr Kα), for an untextured material. Curved or oscillating "
        "d against sin²ψ would indicate a stress gradient or texture, which this evaluation "
        "does not model."
    )
    notes.append(
        "Download the full report as Printable report (one web page with every figure, to "
        "read or print to PDF) or as Report + figures (the same report in Markdown and HTML, "
        "each figure as a separate SVG, and the complete result as JSON)."
    )

    data = _plot_data(result)
    data.update(
        {
            "describe": result.describe(),
            "library": result.to_json(),
            "reflection": label,
            "phase_name": spec.name,
            "bragg_two_theta_deg": bragg,
            "synthetic": bool(measurement is not None and measurement.synthetic),
            "warnings": list(warnings),
        }
    )
    return AppResult(
        title=f"Residual stress in {spec.name} from {label}",
        summary=summary,
        highlights=highlights,
        warnings=warnings,
        table=ResultTable(
            columns=_POINT_COLUMNS,
            rows=tuple(rows),
            caption=(
                "Every measurement: the located peak, its spacing and strain with standard "
                "uncertainties, the strain the fitted tensor predicts, and the residual in units "
                "of u."
            ),
        ),
        data=data,
        inputs={key: value for key, value in request.items() if key != "measurement"}
        | {"measurement_lines": len(str(request.get("measurement") or "").splitlines())},
        notes=tuple(notes),
        citations=(
            _CITATION_MACHERAUCH,
            _CITATION_NOYAN_COHEN,
            _CITATION_HAUK,
            _CITATION_DOELLE,
            _CITATION_WELZEL,
            _CITATION_KROENER,
            _CITATION_NPL,
            _CITATION_GUM,
            _CITATION_SIMMONS,
        ),
        stages=stages,
    )


def _plot_data(result: ResidualStressResult) -> dict[str, Any]:
    """What the workbench view draws: every measurement and the lines, per azimuth.

    Every point is sent, the excluded ones too, each with its ``included`` flag
    and its strain residual in units of u, so the view can draw what was left
    out, flag what looks like an outlier, and let the analyst change the
    selection by clicking.
    """

    normalized = normalized_strain_residuals(result)
    lines = {round(line.phi_deg % 360.0, 6): line for line in result.regressions}
    azimuths = np.round(result.phi_deg % 360.0, 6)
    series = []
    for azimuth in sorted(set(azimuths.tolist())):
        members = np.flatnonzero(azimuths == azimuth)
        order = members[np.argsort(result.psi_deg[members])]
        entry: dict[str, Any] = {
            "phi_deg": float(azimuth),
            "psi_deg": result.psi_deg[order].tolist(),
            "measured_phi_deg": result.phi_deg[order].tolist(),
            "sin2psi": result.sin2psi[order].tolist(),
            "d_angstrom": result.d_angstrom[order].tolist(),
            "d_uncertainty_angstrom": result.d_uncertainty_angstrom[order].tolist(),
            "included": result.included_mask[order].tolist(),
            "deleted_residual": (
                [None] * int(order.size)
                if result.deleted_residuals is None
                else [_number(float(value)) for value in result.deleted_residuals[order]]
            ),
            "normalized_residual": (
                [_number(float(value)) for value in normalized[order]]
                if normalized.size
                else [None] * int(order.size)
            ),
        }
        line = lines.get(float(azimuth))
        top = float(np.max(result.sin2psi[order]))
        psi_grid = np.rad2deg(np.arcsin(np.sqrt(np.linspace(0.0, top, 40))))
        entry["grid_sin2psi"] = (np.sin(np.deg2rad(psi_grid)) ** 2).tolist()
        if line is not None:
            entry.update(
                {
                    "intercept_angstrom": line.intercept_angstrom,
                    "slope_angstrom": line.slope_angstrom,
                    "sigma_phi_mpa": line.sigma_phi_mpa,
                    "sigma_phi_uncertainty_mpa": line.sigma_phi_uncertainty_mpa,
                }
            )
        if result.tensor is not None:
            design = strain_design_matrix(
                np.full_like(psi_grid, azimuth),
                psi_grid,
                s1_per_tpa=result.dec.s1_per_tpa,
                half_s2_per_tpa=result.dec.half_s2_per_tpa,
                components=result.tensor.component_names,
            )
            entry["tensor_d_angstrom"] = (
                result.d0_angstrom * (1.0 + design @ result.tensor.values_mpa)
            ).tolist()
        series.append(entry)
    payload: dict[str, Any] = {
        "plot_kind": "sin2psi",
        "series": series,
        "d0_angstrom": result.d0_angstrom,
    }
    if result.tensor is not None:
        payload["tensor"] = {
            name: {"value_mpa": float(value), "uncertainty_mpa": float(u)}
            for name, value, u in zip(
                result.tensor.component_names,
                result.tensor.values_mpa,
                result.tensor.combined_uncertainty_mpa,
                strict=True,
            )
        }
        payload["reduced_chi_squared"] = result.tensor.reduced_chi_squared
    payload["excluded"] = [
        {"phi_deg": result.peaks[index].phi_deg, "psi_deg": result.peaks[index].psi_deg}
        for index in result.excluded_indices
    ]
    payload["suggested_outliers"] = [
        {"phi_deg": result.peaks[index].phi_deg, "psi_deg": result.peaks[index].psi_deg}
        for index in result.suggested_outliers()
    ]
    return payload
