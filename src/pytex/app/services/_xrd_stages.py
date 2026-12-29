# ruff: noqa: RUF001
"""Result-stage builders of the XRD services, and the reflection labels they print.

The lattice-parameter audit trail (scan, profile, fitted peaks, assignment, fit,
quality, least squares, indexing passes, determined cell, cross-check) and the scan
and peak stages it shares with phase identification. Private helpers of
:mod:`pytex.app.services.xrd`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any, cast

import numpy as np

from pytex.app.results import (
    Column,
    ResultFigure,
    ResultMetric,
    ResultStage,
    ResultTable,
)
from pytex.app.services.calculator import plane_label
from pytex.app.services.xrd_lattice_report import (
    EXTRAPOLATION_NAMES,
    correction_figure,
    correlation_figure,
    cross_check_figure,
    indexing_figure,
    le_bail_figure,
    normalized_residual_figure,
    peak_overview_figure,
    peak_quality_figure,
    peak_windows_figure,
    residual_figure,
    scan_figure,
)
from pytex.diffraction.xrd import RadiationSpec
from pytex.diffraction.xrd_indexing import PeakIndexing
from pytex.diffraction.xrd_lattice_parameter import (
    LatticeParameterResult,
    determine_lattice_parameters,
)
from pytex.diffraction.xrd_measurement import MeasuredPowderPattern


def _powder_label(indices: tuple[int, int, int], *, spec: Any, style: str = "plain") -> str:
    """Use the conventional descending positive representative for cubic peaks.

    ``style="mathtext"`` is for figure labels, where a negative index is drawn
    overbarred as publication output requires; tables and prose keep plain text.
    """

    return plane_label(_powder_indices(indices, spec=spec), spec=spec, style=style)


def _powder_indices(indices: tuple[int, int, int], *, spec: Any) -> tuple[int, int, int]:
    """The representative a powder reflection is named by: descending positive for cubic."""

    if spec.crystal_system == "cubic":
        return cast(
            tuple[int, int, int],
            tuple(sorted((abs(int(value)) for value in indices), reverse=True)),
        )
    return cast(tuple[int, int, int], tuple(int(value) for value in indices))


_EXTRAPOLATION_LABELS = {
    "nelson_riley": "\u00bd(cos\u00b2\u03b8/sin\u03b8 + cos\u00b2\u03b8/\u03b8)",
    "cos_squared_over_sin": "cos\u00b2\u03b8 / sin\u03b8",
    "cot_theta": "cot\u03b8",
    "bradley_jay": "cos\u00b2\u03b8",
    "none": "cos\u00b2\u03b8 / sin\u03b8",
}


_METHOD_LABELS = {
    "cohen": "Cohen least squares",
    "average": "Average over reflections",
    "le_bail": "Le Bail whole-pattern decomposition",
}


_STAGE_PEAK_COLUMNS = (
    Column("two_theta_deg", "2θ", units="°", numeric=True, digits=4),
    Column(
        "sigma_mdeg",
        "σ(2θ)",
        units="m°",
        numeric=True,
        digits=2,
        help_text="Standard uncertainty of the fitted centre, from the fit covariance.",
    ),
    Column("height", "Height", numeric=True, digits=1),
    Column("integrated_intensity", "Integrated intensity", numeric=True, digits=1),
    Column("fwhm_deg", "FWHM", units="°", numeric=True, digits=4),
    Column(
        "eta",
        "η",
        numeric=True,
        digits=3,
        help_text="Lorentzian fraction of the pseudo-Voigt: 0 is Gaussian, 1 is Lorentzian.",
    ),
    Column(
        "reduced_chi_squared",
        "χ²ν",
        numeric=True,
        digits=2,
        help_text="Reduced chi-squared of this peak's profile fit; about 1 is ideal.",
    ),
    Column("converged", "Converged"),
)


_STAGE_PASS_COLUMNS = (
    Column("pass", "Pass", numeric=True),
    Column(
        "a_angstrom",
        "a",
        units="Å",
        numeric=True,
        digits=6,
        help_text=(
            "Cell edge determined from this pass's assignment. For a pass that was not taken, "
            "the cell it was indexed against."
        ),
    ),
    Column("indexed_count", "Indexed", numeric=True),
    Column("unindexed_count", "Unindexed", numeric=True),
    Column(
        "figure_of_merit_m",
        "M",
        numeric=True,
        digits=1,
        help_text=(
            "de Wolff's figure of merit for the pass: above 10 plausible, above 20 convincing."
        ),
    ),
    Column("mean_delta_mdeg", "Mean |Δ2θ|", units="m°", numeric=True, digits=1),
    Column("outcome", "Outcome"),
)


_STAGE_ASSIGNMENT_COLUMNS = (
    Column("hkl_label", "Reflection"),
    Column("two_theta_observed_deg", "2θ observed", units="°", numeric=True, digits=4),
    Column("sigma_mdeg", "σ(2θ)", units="m°", numeric=True, digits=2),
    Column(
        "two_theta_calculated_deg",
        "2θ calculated",
        units="°",
        numeric=True,
        digits=4,
        help_text="From the cell of the final indexing pass, before any systematic correction.",
    ),
    Column("delta_mdeg", "Δ2θ", units="m°", numeric=True, digits=1),
    Column("d_observed_angstrom", "d observed", units="Å", numeric=True, digits=5),
    Column("d_calculated_angstrom", "d calculated", units="Å", numeric=True, digits=5),
    Column("multiplicity", "Multiplicity", numeric=True),
    Column(
        "relative_intensity",
        "I calculated",
        numeric=True,
        digits=3,
        help_text="Calculated relative intensity; used to rank lines, never to fit the cell.",
    ),
)


_STAGE_CROSS_CHECK_COLUMNS = (
    Column("method", "Method"),
    Column("a_angstrom", "a", units="Å", numeric=True, digits=6),
    Column("sigma_angstrom", "σ(a)", units="Å", numeric=True, digits=6),
    Column(
        "difference_ppm",
        "Difference from reported a",
        units="ppm",
        numeric=True,
        digits=0,
        help_text="(a_method − a_reported) / a_reported, in parts per million.",
    ),
    Column("reduced_chi_squared", "χ²ν", numeric=True, digits=3),
)


def _scan_stage(
    *,
    request: Mapping[str, Any],
    measured: MeasuredPowderPattern,
    generated: bool,
    radiation: RadiationSpec,
    displacement: float | None,
) -> ResultStage:
    """The first stage of every scan analysis: what was read, and at what wavelength."""

    wavelength = float(radiation.wavelength_angstrom)
    axis = np.asarray(measured.two_theta_deg, dtype=float)
    step = float(np.median(np.diff(axis))) if axis.size > 1 else float("nan")
    if generated:
        source = "Generated demonstration scan"
    else:
        kind = {"file": "Pattern file", "paste": "Pasted scan"}.get(
            str(request.get("data_source")), "Measured scan"
        )
        source = f"{kind} '{measured.name}'"
    metrics = [
        ResultMetric("Points", int(axis.size)),
        ResultMetric("First 2θ", float(axis[0]), "°"),
        ResultMetric("Last 2θ", float(axis[-1]), "°"),
        ResultMetric(
            "Median step",
            step,
            "°",
            "Needs to be several times smaller than the peak width for a centre to be located "
            "to a small fraction of a step.",
        ),
        ResultMetric("Radiation", str(radiation.name)),
        ResultMetric("Wavelength λ", wavelength, "Å"),
    ]
    if displacement is not None:
        metrics.append(ResultMetric("Injected specimen displacement", displacement, "mm"))
    return ResultStage(
        key="scan",
        title="1. The scan as read",
        summary=(
            f"{source}: {axis.size} points from {axis[0]:.3f}° to {axis[-1]:.3f}° 2θ in steps "
            f"of {step:.4f}°, referred to {radiation.name} (λ = {wavelength:.6f} Å)."
        ),
        metrics=tuple(metrics),
        explanation=(
            "Every spacing below is computed from this wavelength, so the wrong radiation "
            "scales every cell edge by the ratio of the two wavelengths. The step matters "
            "because a profile fit can only place a centre to a small fraction of a step "
            "when there are at least about five points across a peak's full width at half "
            "maximum."
        ),
        status="info",
    )


def _peak_stage_rows(peaks: Any) -> tuple[dict[str, Any], ...]:
    """One row per fitted peak, in the columns of :data:`_STAGE_PEAK_COLUMNS`."""

    return tuple(
        {
            "two_theta_deg": float(peak.two_theta_deg),
            "sigma_mdeg": 1000.0 * float(peak.two_theta_standard_uncertainty_deg),
            "height": float(peak.height),
            "integrated_intensity": float(peak.integrated_intensity),
            "fwhm_deg": float(peak.fwhm_deg),
            "eta": float(peak.eta),
            "reduced_chi_squared": float(peak.reduced_chi_squared),
            "converged": bool(peak.converged),
        }
        for peak in peaks
    )


def _lattice_stages(
    *,
    request: Mapping[str, Any],
    measured: MeasuredPowderPattern,
    generated: bool,
    radiation: RadiationSpec,
    displacement: float,
    spec: Any,
    phase: Any,
    system: str,
    result: LatticeParameterResult,
    indexing: PeakIndexing | None,
    peak_table: Any,
    passes: tuple[Mapping[str, float | bool], ...],
    labels: list[str],
    sigma_mdeg: np.ndarray,
    normalized: np.ndarray | None,
    extrapolation_plot: ResultFigure | None,
) -> tuple[ResultStage, ...]:
    """Report a lattice-parameter determination as a readable, checkable report.

    The stages are returned in the order the report is read, not the order the
    computation ran: the determined cell first, then the evidence (the scan,
    the fitted peaks, the indexing), then the diagnostics (the lattice-fit
    residuals and systematic correction, the peak-fit quality, the other
    methods), then the method, then the audit trail (the indexing passes). Each
    stage names its section, carries its own numbers and figures, and says how
    to read them, because the step that went wrong is not visible from the cell
    alone.
    """

    axis = np.asarray(measured.two_theta_deg, dtype=float)
    counts = np.asarray(measured.intensity, dtype=float)
    unit = str(measured.intensity_unit)
    evidence: list[ResultStage] = [
        _lattice_scan_stage(
            request=request,
            measured=measured,
            generated=generated,
            radiation=radiation,
            displacement=displacement,
            indexing=indexing,
            peak_table=peak_table,
            axis=axis,
            counts=counts,
            unit=unit,
        )
    ]
    diagnostics: list[ResultStage] = []
    method_stages: list[ResultStage] = []
    audit: list[ResultStage] = []
    if result.method == "le_bail":
        evidence.append(_le_bail_profile_stage(request=request, result=result, labels=labels))
    else:
        assert indexing is not None
        assert peak_table is not None
        evidence.append(
            _fitted_peaks_stage(
                request=request,
                result=result,
                indexing=indexing,
                peak_table=peak_table,
                spec=spec,
                radiation=radiation,
                axis=axis,
                counts=counts,
                unit=unit,
            )
        )
        evidence.append(_peak_assignment_stage(indexing=indexing, spec=spec))
        diagnostics.append(
            _lattice_fit_stage(
                result=result,
                labels=labels,
                sigma_mdeg=sigma_mdeg,
                normalized=normalized,
                axis=axis,
            )
        )
        diagnostics.append(_peak_quality_stage(result=result, peak_table=peak_table))
        method_stages.append(
            _least_squares_stage(request=request, result=result, indexing=indexing)
        )
        audit.append(
            _indexing_passes_stage(request=request, indexing=indexing, passes=passes, spec=spec)
        )
    cell_stage = _determined_cell_stage(
        result=result, system=system, extrapolation_plot=extrapolation_plot
    )
    if indexing is not None and result.method != "le_bail":
        cross_check = _cross_check_stage(
            request=request, result=result, indexing=indexing, phase=phase, system=system
        )
        if cross_check is not None:
            diagnostics.append(cross_check)
    return (cell_stage, *evidence, *diagnostics, *method_stages, *audit)


def _lattice_scan_stage(
    *,
    request: Mapping[str, Any],
    measured: MeasuredPowderPattern,
    generated: bool,
    radiation: RadiationSpec,
    displacement: float,
    indexing: PeakIndexing | None,
    peak_table: Any,
    axis: np.ndarray,
    counts: np.ndarray,
    unit: str,
) -> ResultStage:
    """The scan, with detected and unindexed peaks marked."""

    source = (
        "Generated demonstration scan"
        if generated
        else {"file": "Pattern file", "paste": "Pasted scan"}.get(
            str(request.get("data_source")), "Measured scan"
        )
        + f" '{measured.name}'"
    )
    unindexed_angles = (
        [] if indexing is None else [float(peak.two_theta_deg) for peak in indexing.unindexed_peaks]
    )
    detected_angles = [] if peak_table is None else [float(p.two_theta_deg) for p in peak_table]
    return replace(
        _scan_stage(
            request=request,
            measured=measured,
            generated=generated,
            radiation=radiation,
            displacement=displacement if generated else None,
        ),
        title="Measured scan",
        section="evidence",
        figures=(
            scan_figure(
                axis,
                counts,
                unit=unit,
                peak_angles=detected_angles,
                unindexed_angles=unindexed_angles,
                source=source,
            ),
        ),
    )


def _le_bail_profile_stage(
    *,
    request: Mapping[str, Any],
    result: LatticeParameterResult,
    labels: list[str],
) -> ResultStage:
    """The whole-pattern (Le Bail) fit that replaces peak fitting and indexing."""

    systematic = str(request.get("systematic", "none"))
    units = {"displacement": "mm", "zero": "° 2θ"}.get(systematic)
    whole_metrics = [
        ResultMetric("Reflections modelled", int(result.reflection_count)),
        ResultMetric(
            "Profile-fit reduced χ²",
            float(result.reduced_chi_squared),
            None,
            "Calculated profile against every measured point; about 1 is ideal.",
        ),
        ResultMetric(
            "R_wp (background removed)",
            result.weighted_profile_r,
            None,
            "Computed on the background-subtracted profile, so it is systematically higher "
            "than a Rietveld program's R_wp on the raw scan and must not be compared with it.",
        ),
        ResultMetric("Systematic term refined", systematic),
    ]
    if units is not None:
        whole_metrics.append(
            ResultMetric("Refined systematic value", float(result.drift_coefficient), units)
        )
    return ResultStage(
        key="whole_pattern",
        title="Whole-pattern (Le Bail) fit",
        summary=(
            f"The Le Bail fit modelled {result.reflection_count} reflections against "
            f"every measured point and reached a profile reduced χ² of "
            f"{result.reduced_chi_squared:.3f}"
            + (
                ""
                if result.weighted_profile_r is None
                else f" with R_wp = {100.0 * result.weighted_profile_r:.2f} %"
            )
            + "."
        ),
        metrics=tuple(whole_metrics),
        explanation=(
            "No individual peak is located. The intensity of each reflection is "
            "extracted from the measured profile while the cell, the peak shapes and one "
            "systematic term are refined, so neither texture nor the atomic basis can "
            "bias the cell. The diagnostic is therefore the difference curve, not a "
            "per-reflection residual: structure left in it is structure the model did "
            "not describe."
        ),
        status="warning" if result.reduced_chi_squared > 3.0 else "ok",
        section="evidence",
        figures=(
            le_bail_figure(
                result,
                calculated_angles=[float(value) for value in result.two_theta_deg],
                calculated_labels=labels,
            ),
        ),
    )


def _fitted_peaks_stage(
    *,
    request: Mapping[str, Any],
    result: LatticeParameterResult,
    indexing: PeakIndexing,
    peak_table: Any,
    spec: Any,
    radiation: RadiationSpec,
    axis: np.ndarray,
    counts: np.ndarray,
    unit: str,
) -> ResultStage:
    """Peak positions from profile fitting, with their uncertainties."""

    peaks = list(peak_table)
    converged = int(peak_table.converged_count)
    parameter_count = len(result.free_parameter_names) + (
        0 if result.extrapolation == "none" else 1
    )
    shape = str(peak_table.settings.get("shape", "pseudo_voigt")).replace("_", "-")
    doublet = bool(peak_table.settings.get("model_doublet", False))
    sigmas = np.array([1000.0 * peak.two_theta_standard_uncertainty_deg for peak in peaks])
    widths = np.array([peak.fwhm_deg for peak in peaks])
    label_by_angle = {
        round(float(item.peak.two_theta_deg), 9): _powder_label(
            item.miller_indices, spec=spec, style="mathtext"
        )
        for item in indexing.reflections
    }
    peak_labels = [label_by_angle.get(round(float(p.two_theta_deg), 9), "") for p in peaks]
    calculated_angles = [float(item.two_theta_calculated_deg) for item in indexing.reflections]
    calculated_labels = [
        _powder_label(item.miller_indices, spec=spec, style="mathtext")
        for item in indexing.reflections
    ]
    return ResultStage(
        key="peaks",
        title="Peak positions from profile fitting",
        summary=(
            f"{len(peaks)} peaks were found and each was fitted with a {shape} profile"
            + (" including its Kα₂ partner" if doublet else "")
            + f"; {converged} of {len(peaks)} fits converged. The median uncertainty of "
            f"a peak position is {float(np.median(sigmas)):.2f} m° and the median width "
            f"{float(np.median(widths)):.4f}°."
        ),
        metrics=(
            ResultMetric("Peaks detected", len(peaks)),
            ResultMetric("Fits converged", converged),
            ResultMetric(
                "Detection threshold", float(request["prominence_sigma"]), "σ"
            ),
            ResultMetric("Expected width", float(request["expected_fwhm_deg"]), "°"),
            ResultMetric("Median σ(2θ)", float(np.median(sigmas)), "m°"),
            ResultMetric("Median FWHM", float(np.median(widths)), "°"),
        ),
        table=ResultTable(
            columns=_STAGE_PEAK_COLUMNS,
            rows=_peak_stage_rows(peaks),
            caption=(
                "Every peak kept, in ascending 2θ. χ²ν here is the peak-profile fit, "
                "not the lattice fit."
            ),
        ),
        explanation=(
            "Peaks are found by filtering the scan with a kernel matched to the expected "
            "width and keeping maxima above the threshold. Each peak is then fitted in "
            "its own window with a pseudo-Voigt profile on a straight local background. "
            "σ(2θ) is the standard uncertainty of the fitted centre; it becomes the "
            "weight of that reflection in the lattice fit, so an imprecise peak counts "
            "for little. The peak-profile χ²ν compares one profile with the counts in "
            "its window: near 1 is a good description; far above 1 flags an overlapped, "
            "asymmetric or badly backgrounded peak whose position deserves suspicion."
        ),
        status=(
            "warning"
            if converged < len(peaks) or len(peaks) <= parameter_count
            else "ok"
        ),
        section="evidence",
        figures=(
            peak_overview_figure(
                axis,
                counts,
                unit=unit,
                peaks=peaks,
                radiation=radiation,
                calculated_angles=calculated_angles,
                calculated_labels=calculated_labels,
            ),
            peak_windows_figure(
                axis, counts, peaks=peaks, labels=peak_labels, radiation=radiation
            ),
        ),
    )


def _peak_assignment_stage(*, indexing: PeakIndexing, spec: Any) -> ResultStage:
    """Which reflection each peak was assigned to, and the figures of merit."""

    calculated_angles = [float(item.two_theta_calculated_deg) for item in indexing.reflections]
    calculated_labels = [
        _powder_label(item.miller_indices, spec=spec, style="mathtext")
        for item in indexing.reflections
    ]
    merit_m, count_m = indexing.figure_of_merit_m()
    merit_f, count_f = indexing.figure_of_merit_f()
    unindexed = [float(peak.two_theta_deg) for peak in indexing.unindexed_peaks]
    residuals = indexing.delta_two_theta_deg
    same_sign = residuals.size >= 3 and bool(
        np.all(residuals > 0.0) or np.all(residuals < 0.0)
    )
    assignment_summary = (
        f"{indexing.indexed_count} of {indexing.indexed_count + len(unindexed)} peaks were "
        f"matched one-to-one to reflections of {spec.name} within "
        f"±{indexing.tolerance_deg:.3f}°. The figures of merit are de Wolff "
        f"M_{count_m} = {merit_m:.1f} and Smith–Snyder F_{count_f} = {merit_f:.1f}; the "
        f"mean |Δ2θ| is {1000.0 * indexing.mean_absolute_delta_two_theta_deg:.1f} m°."
    )
    if same_sign:
        assignment_summary += (
            " Every Δ2θ has the same sign: the signature of an uncorrected zero or "
            "displacement error, which the lattice fit corrects, rather than of a wrong cell."
        )
    if unindexed:
        assignment_summary += (
            f" {len(unindexed)} peak{'s' if len(unindexed) != 1 else ''} at "
            + ", ".join(f"{value:.3f}°" for value in unindexed)
            + " stayed unindexed; a strong one belongs to something the phase does not "
            "describe — a second phase, a Kβ or tungsten line, or the sample holder."
        )
    if indexing.unobserved_indices:
        assignment_summary += (
            f" {len(indexing.unobserved_indices)} calculated reflections above the intensity "
            "threshold were not observed."
        )
    return ResultStage(
        key="assignment",
        title="Peak indexing",
        summary=assignment_summary,
        metrics=(
            ResultMetric("Indexed fraction", 100.0 * indexing.indexed_fraction, "%"),
            ResultMetric(
                f"de Wolff M_{count_m}",
                float(merit_m),
                None,
                "Above 10 is a plausible cell, above 20 a convincing one.",
            ),
            ResultMetric(f"Smith–Snyder F_{count_f}", float(merit_f)),
            ResultMetric("Unindexed peaks", len(unindexed)),
            ResultMetric("Unobserved strong lines", len(indexing.unobserved_indices)),
        ),
        table=ResultTable(
            columns=_STAGE_ASSIGNMENT_COLUMNS,
            rows=tuple(
                {
                    "hkl_label": _powder_label(item.miller_indices, spec=spec),
                    "two_theta_observed_deg": float(item.peak.two_theta_deg),
                    "sigma_mdeg": 1000.0
                    * float(item.peak.two_theta_standard_uncertainty_deg),
                    "two_theta_calculated_deg": float(item.two_theta_calculated_deg),
                    "delta_mdeg": 1000.0 * float(item.delta_two_theta_deg),
                    "d_observed_angstrom": float(item.d_observed_angstrom),
                    "d_calculated_angstrom": float(item.d_calculated_angstrom),
                    "multiplicity": int(item.multiplicity),
                    "relative_intensity": float(item.relative_intensity_calculated),
                }
                for item in indexing.reflections
            ),
            caption="The final assignment, one row per indexed peak.",
        ),
        explanation=(
            "Δ2θ is observed minus calculated against the cell of the final indexing "
            "pass, before any systematic correction, so a smooth trend with angle is "
            "expected when a zero or displacement error is present — the lattice fit "
            "removes it. What must not appear is one reflection far off the trend: that "
            "is a misassignment. M and F both penalize a cell that fits only because it "
            "predicts many lines. Calculated intensities rank lines and are never used "
            "to fit the cell."
        ),
        status="warning" if (merit_m < 10.0 or unindexed) else "ok",
        section="evidence",
        figures=(
            indexing_figure(
                observed_angles=[
                    float(item.peak.two_theta_deg) for item in indexing.reflections
                ],
                observed_heights=[float(item.peak.height) for item in indexing.reflections],
                observed_sigma_mdeg=[
                    1000.0 * float(item.peak.two_theta_standard_uncertainty_deg)
                    for item in indexing.reflections
                ],
                calculated_angles=calculated_angles,
                calculated_intensities=[
                    float(item.relative_intensity_calculated)
                    for item in indexing.reflections
                ],
                delta_mdeg=[
                    1000.0 * float(item.delta_two_theta_deg)
                    for item in indexing.reflections
                ],
                labels=calculated_labels,
                unindexed_angles=unindexed,
                unindexed_heights=[float(p.height) for p in indexing.unindexed_peaks],
                tolerance_deg=float(indexing.tolerance_deg),
            ),
        ),
    )


def _lattice_fit_stage(
    *,
    result: LatticeParameterResult,
    labels: list[str],
    sigma_mdeg: np.ndarray,
    normalized: np.ndarray | None,
    axis: np.ndarray,
) -> ResultStage:
    """Lattice-fit residuals, the systematic correction and the parameter correlations."""

    names = result.correlation_parameter_names
    degrees = result.reflection_count - (
        1 if result.method == "average" else len(names)
    )
    chi = float(result.reduced_chi_squared)
    finite = (
        np.array([], dtype=float)
        if normalized is None
        else normalized[np.isfinite(normalized)]
    )
    within_two = int(np.count_nonzero(np.abs(finite) <= 2.0))
    beyond_three = int(np.count_nonzero(np.abs(finite) > 3.0))
    shifts = 1000.0 * np.abs(result.systematic_shift_deg)
    largest_shift = float(np.max(shifts)) if shifts.size else 0.0
    fit_figures: list[ResultFigure] = [
        residual_figure(result, sigma_mdeg, labels),
    ]
    if normalized is not None:
        fit_figures.append(normalized_residual_figure(result, normalized, labels))
    if result.method == "cohen" and result.extrapolation != "none":
        fit_figures.append(
            correction_figure(
                result,
                two_theta_range=(float(axis[0]), float(axis[-1])),
                sigma_mdeg=sigma_mdeg,
                labels=labels,
            )
        )
    correlation_plot = correlation_figure(result)
    if correlation_plot is not None:
        fit_figures.append(correlation_plot)
    quality = (
        "the residuals match the peak uncertainties"
        if 0.3 <= chi <= 3.0
        else (
            "the residuals are larger than the peak uncertainties allow"
            if chi > 3.0
            else "the residuals are smaller than the peak uncertainties suggest"
        )
    )
    return ResultStage(
        key="lattice_fit",
        title="Lattice-fit residuals and systematic correction",
        summary=(
            f"After the fit, {within_two} of {finite.size} reflections lie within ±2σ "
            f"of the calculated positions and {beyond_three} beyond ±3σ. The "
            f"lattice-fit reduced χ² is {chi:.2f} on {degrees} degrees of freedom, so "
            f"{quality}."
            + (
                f" The systematic correction moves reflections by up to "
                f"{largest_shift:.1f} m°, against a median peak uncertainty of "
                f"{float(np.median(sigma_mdeg)):.2f} m°."
                if result.method == "cohen" and result.extrapolation != "none"
                else ""
            )
        ),
        metrics=(
            ResultMetric("Reflections used", int(result.reflection_count)),
            ResultMetric("Degrees of freedom", int(degrees)),
            ResultMetric(
                "Lattice-fit reduced χ²",
                chi,
                None,
                "Σ[(2θobs − 2θcalc)/σ(2θ)]² / degrees of freedom. About 1: residuals "
                "match the position uncertainties. Much larger: an unmodelled error or a "
                "misassignment. Much smaller: overstated uncertainties.",
            ),
            ResultMetric("Within ±2σ", within_two),
            ResultMetric("Beyond ±3σ", beyond_three),
            ResultMetric(
                "RMS residual",
                float(np.sqrt(np.mean(np.square(1000.0 * result.residual_two_theta_deg))))
                if result.two_theta_deg.size
                else 0.0,
                "m°",
            ),
            ResultMetric("Largest systematic correction", largest_shift, "m°"),
        ),
        explanation=(
            "The residual is the observed position minus the position the fitted cell "
            "and systematic correction predict. Divided by its own σ(2θ) it should "
            "behave like a standard normal variable: about 95 % inside ±2, nearly all "
            "inside ±3. The systematic correction is an angle-dependent term fitted "
            "together with the cell; its form matches specimen displacement and "
            "absorption, but the fit cannot say which aberration caused it, so it is a "
            "correction, not a measured displacement. The correlation map shows how "
            "strongly the scan couples each pair of refined parameters."
        ),
        status=(
            "warning"
            if chi > 3.0 or beyond_three > 0 or degrees < 1
            else "ok"
        ),
        section="diagnostics",
        figures=tuple(fit_figures),
    )


def _peak_quality_stage(*, result: LatticeParameterResult, peak_table: Any) -> ResultStage:
    """How well each peak profile was fitted, independent of the lattice fit."""

    peaks = list(peak_table)
    converged = int(peak_table.converged_count)
    sigmas = np.array([1000.0 * peak.two_theta_standard_uncertainty_deg for peak in peaks])
    widths = np.array([peak.fwhm_deg for peak in peaks])
    used = {round(float(angle), 9) for angle in result.two_theta_deg}
    chi_peaks = np.array([float(peak.reduced_chi_squared) for peak in peaks])
    poor = int(np.count_nonzero(chi_peaks > 10.0))
    return ResultStage(
        key="peak_quality",
        title="Peak-fit quality",
        summary=(
            f"The peak-profile χ²ν ranges from {float(np.min(chi_peaks)):.2f} to "
            f"{float(np.max(chi_peaks)):.2f} (median {float(np.median(chi_peaks)):.2f})"
            + (
                f"; {poor} peak{'s are' if poor != 1 else ' is'} fitted poorly (χ²ν > 10)"
                if poor
                else ""
            )
            + f". Widths run from {float(np.min(widths)):.4f}° to "
            f"{float(np.max(widths)):.4f}°."
        ),
        metrics=(
            ResultMetric("Median peak-fit χ²ν", float(np.median(chi_peaks))),
            ResultMetric("Peaks with χ²ν > 10", poor),
            ResultMetric("Fits not converged", len(peaks) - converged),
        ),
        explanation=(
            "These χ² values judge how well a pseudo-Voigt describes each peak's counts, "
            "and are unrelated to the lattice-fit χ², which judges positions against the "
            "cell. A poorly fitted peak can still give a good position, but its σ(2θ) is "
            "then only a lower bound. Widths growing smoothly with angle are normal "
            "instrument and specimen broadening."
        ),
        status="warning" if poor or converged < len(peaks) else "ok",
        section="diagnostics",
        figures=(
            peak_quality_figure(
                angles=[float(peak.two_theta_deg) for peak in peaks],
                sigma_mdeg=sigmas,
                fwhm_deg=widths,
                reduced_chi_squared=chi_peaks,
                converged=[bool(peak.converged) for peak in peaks],
                used=[round(float(peak.two_theta_deg), 9) in used for peak in peaks],
            ),
        ),
    )


def _least_squares_stage(
    *,
    request: Mapping[str, Any],
    result: LatticeParameterResult,
    indexing: PeakIndexing,
) -> ResultStage:
    """How the cell was calculated: the weighted linear least squares and its numbers."""

    floor_value = float(request["minimum_two_theta_deg"])
    dropped = indexing.indexed_count - result.reflection_count
    names = result.correlation_parameter_names
    degrees = result.reflection_count - (
        1 if result.method == "average" else len(names)
    )
    chi = float(result.reduced_chi_squared)
    shifts = 1000.0 * np.abs(result.systematic_shift_deg)
    largest_shift = float(np.max(shifts)) if shifts.size else 0.0
    if result.method == "average":
        ls_summary = (
            f"The lattice parameter was computed separately from each of "
            f"{result.reflection_count} reflections and averaged. No systematic term can be "
            "refined this way, so any angle-dependent error stays inside the mean."
        )
        ls_metrics: tuple[ResultMetric, ...] = (
            ResultMetric("Method", _METHOD_LABELS[result.method]),
            ResultMetric("Reflections", int(result.reflection_count)),
            ResultMetric("Reduced χ²", float(result.reduced_chi_squared)),
        )
        ls_table = None
        strongest = 0.0
    else:
        significance = (
            abs(result.drift_coefficient) / result.drift_standard_uncertainty
            if result.drift_standard_uncertainty > 0.0
            else float("nan")
        )
        matrix = result.parameter_correlation
        strongest = 0.0
        if matrix is not None and matrix.shape[0] > 1:
            off = np.abs(matrix - np.eye(matrix.shape[0]))
            strongest = float(np.max(off))
        drift_text = (
            "No systematic correction was refined, so any zero, displacement or "
            "transparency error is inside the cell."
            if result.extrapolation == "none"
            else (
                f"The angle-dependent systematic correction, D·sin²θ·f(θ) with "
                f"f = {_EXTRAPOLATION_LABELS[result.extrapolation]}, refined to "
                f"D = {result.drift_coefficient:.3e} ± "
                f"{result.drift_standard_uncertainty:.1e} ({significance:.1f} σ)."
            )
        )
        ls_summary = (
            f"Weighted least squares in sin²θ solved for {len(names)} parameter"
            f"{'s' if len(names) != 1 else ''} ({', '.join(names)}) from "
            f"{result.reflection_count} reflections. {drift_text}"
        )
        ls_metrics = (
            ResultMetric("Method", _METHOD_LABELS[result.method]),
            ResultMetric("Extrapolation function", result.extrapolation),
            ResultMetric("Refined parameters", ", ".join(names)),
            ResultMetric("Observations", int(result.reflection_count)),
            ResultMetric("Degrees of freedom", int(degrees)),
            ResultMetric("Drift coefficient D", float(result.drift_coefficient)),
            ResultMetric("σ(D)", float(result.drift_standard_uncertainty)),
            ResultMetric(
                "|D| / σ(D)",
                significance,
                None,
                "Above about 2, the systematic term is significantly different from zero.",
            ),
            ResultMetric("Largest systematic correction", largest_shift, "m°"),
            ResultMetric("Lattice-fit reduced χ²", chi),
            ResultMetric("Angular floor", floor_value, "°"),
            ResultMetric("Reflections discarded by the floor", int(dropped)),
        )
        ls_table = None
        if matrix is not None:
            keys = [f"p{index}" for index in range(len(names))]
            ls_table = ResultTable(
                columns=(
                    Column("parameter", "Parameter"),
                    *(
                        Column(key, name, numeric=True, digits=3)
                        for key, name in zip(keys, names, strict=True)
                    ),
                ),
                rows=tuple(
                    {
                        "parameter": name,
                        **{
                            key: float(matrix[row, column])
                            for column, key in enumerate(keys)
                        },
                    }
                    for row, name in enumerate(names)
                ),
                caption="Correlation matrix of the refined parameters (−1 to +1).",
            )
    return ResultStage(
        key="least_squares",
        title="How the cell was calculated",
        summary=ls_summary,
        metrics=ls_metrics,
        table=ls_table,
        explanation=(
            "Bragg's law is linear in the reciprocal metric tensor G*: "
            "sin²θ = (λ²/4)·hᵀG*h. Each reflection gives one linear equation in the "
            "components the crystal system leaves free (A = a*², …), and one more "
            "column, D·sin²θ·f(θ), carries the angle-dependent systematic error through "
            "the extrapolation function f, which vanishes at θ = 90°. Each equation is "
            "weighted by 1/σ(sin²θ), propagated from the peak's σ(2θ), so the precise "
            "high-angle reflections dominate. The covariance is the inverse normal "
            "matrix multiplied by the lattice-fit reduced χ², so the quoted "
            "uncertainties grow when the residuals are larger than the peak "
            "uncertainties predict (and shrink when they are smaller)."
        ),
        status=(
            "warning"
            if result.reduced_chi_squared > 3.0 or strongest > 0.98
            else "ok"
        ),
        section="method",
    )


def _indexing_passes_stage(
    *,
    request: Mapping[str, Any],
    indexing: PeakIndexing,
    passes: tuple[Mapping[str, float | bool], ...],
    spec: Any,
) -> ResultStage:
    """The audit trail of the re-indexing passes."""

    first = int(passes[0]["indexed_count"]) if passes else indexing.indexed_count
    final = indexing.indexed_count
    recovered = final - first
    return ResultStage(
        key="passes",
        title="Indexing passes",
        summary=(
            f"{len(passes)} pass{'es' if len(passes) != 1 else ''} ran. The first "
            f"indexed {first} reflections against the tabulated cell of {spec.name}; the "
            f"final assignment holds {final}. "
            + (
                f"Re-indexing against the determined cell recovered {recovered} "
                "reflections the starting cell had placed outside the tolerance — "
                "typically the high-angle ones that carry most of the precision."
                if recovered > 0
                else "Re-indexing found nothing the first pass had missed, so the "
                "starting cell was already close enough."
            )
        ),
        metrics=(
            ResultMetric("Indexing tolerance", float(request["tolerance_deg"]), "°"),
            ResultMetric("Largest Miller index", int(request["max_index"])),
            ResultMetric("Reflections recovered by re-indexing", recovered),
        ),
        table=ResultTable(
            columns=_STAGE_PASS_COLUMNS,
            rows=tuple(
                {
                    "pass": int(item["pass"]),
                    "a_angstrom": float(item["a_angstrom"]),
                    "indexed_count": int(item["indexed_count"]),
                    "unindexed_count": int(item["unindexed_count"]),
                    "figure_of_merit_m": float(item["figure_of_merit_m"]),
                    "mean_delta_mdeg": 1000.0
                    * float(item["mean_absolute_delta_two_theta_deg"]),
                    "outcome": (
                        "taken" if item["accepted"] else "not taken: indexed no more"
                    ),
                }
                for item in passes
            ),
        ),
        explanation=(
            "A starting cell wrong by a fraction e misplaces a reflection by "
            "Δ(2θ) = 2e·tanθ, which grows towards back-reflection, so the first pass can "
            "silently drop exactly the high-angle lines that matter most. Each later "
            "pass indexes against the cell the previous one determined, and the loop "
            "stops at the first pass that indexes no more reflections than the one "
            "before it."
        ),
        section="audit",
    )


def _determined_cell_stage(
    *,
    result: LatticeParameterResult,
    system: str,
    extrapolation_plot: ResultFigure | None,
) -> ResultStage:
    """The determined cell, its precision grade and its change from the reference."""

    strain = result.strain_relative_to_reference
    cell_metrics = [
        ResultMetric("a", float(result.a), "Å"),
        ResultMetric("σ(a)", float(result.a_standard_uncertainty), "Å"),
    ]
    if system != "cubic":
        cell_metrics += [
            ResultMetric("c", float(result.c), "Å"),
            ResultMetric("σ(c)", float(result.c_standard_uncertainty), "Å"),
            ResultMetric("c/a", float(result.axial_ratio)),
        ]
    if system in {"orthorhombic", "monoclinic", "triclinic"}:
        cell_metrics += [
            ResultMetric("b", float(result.b), "Å"),
            ResultMetric("σ(b)", float(result.b_standard_uncertainty), "Å"),
        ]
    if system in {"monoclinic", "triclinic"}:
        cell_metrics += [
            ResultMetric("α", float(result.alpha_deg), "°"),
            ResultMetric("β", float(result.beta_deg), "°"),
            ResultMetric("γ", float(result.gamma_deg), "°"),
        ]
    cell_metrics.append(
        ResultMetric(
            "Relative precision σ(a)/a",
            float(result.relative_uncertainty),
            None,
            "About 1e-5 is strain-grade; 1e-4 composition-grade; 1e-3 identification-grade.",
        )
    )
    if result.reference_lattice is not None:
        cell_metrics.append(
            ResultMetric(
                "Reference a of the selected phase", float(result.reference_lattice.a), "Å"
            )
        )
    if strain is not None:
        cell_metrics.append(
            ResultMetric(
                "Change from the reference cell (a)",
                float(strain),
                None,
                "(a − a_ref)/a_ref. Not an elastic strain unless a_ref is the stress-free cell "
                "of this material measured on this instrument.",
            )
        )
    grade = (
        "strain-grade (about 1e-5)"
        if result.relative_uncertainty < 5.0e-5
        else (
            "composition-grade (about 1e-4)"
            if result.relative_uncertainty < 5.0e-4
            else "identification-grade (about 1e-3)"
        )
    )
    return ResultStage(
        key="cell",
        title="Determined cell parameters",
        summary=(
            f"a = {result.a:.6f} ± {result.a_standard_uncertainty:.6f} Å for the {system} "
            f"cell: a relative precision of {result.relative_uncertainty:.1e}, which is "
            f"{grade}."
            + (
                ""
                if strain is None
                else f" This is {strain:+.3e} relative to the tabulated cell of the selected "
                "phase — a comparison with the database value, not a measured elastic strain."
            )
        ),
        metrics=tuple(cell_metrics),
        explanation=(
            "The ± value is one standard uncertainty propagated from the fit covariance through "
            "the reciprocal-to-direct cell conversion. It is precision — how reproducible the "
            "number is on this scan — not accuracy. Accuracy needs the instrument calibrated "
            "against a certified standard such as NIST SRM 640 silicon or SRM 660 lanthanum "
            "hexaboride. The change from the reference cell includes composition, temperature "
            "and calibration differences; it becomes an elastic strain only when the reference "
            "is the stress-free cell of the same material on the same instrument, and even then "
            "a symmetric scan gives the strain normal to the surface only, not a stress."
        ),
        section="result",
        figures=() if extrapolation_plot is None else (extrapolation_plot,),
    )


def _cross_check_stage(
    *,
    request: Mapping[str, Any],
    result: LatticeParameterResult,
    indexing: PeakIndexing,
    phase: Any,
    system: str,
) -> ResultStage | None:
    """The same assignment through the other methods, or ``None`` if none applies."""

    floor_arg = float(request["minimum_two_theta_deg"]) or None
    alternatives: list[tuple[str, LatticeParameterResult]] = []
    attempts: list[tuple[str, str, str]] = [
        ("Cohen, no systematic term", "cohen", "none"),
        ("Cohen, Nelson–Riley term", "cohen", "nelson_riley"),
    ]
    if system == "cubic":
        attempts.append(("Average over reflections", "average", "none"))
    for label, alt_method, alt_extrapolation in attempts:
        if alt_method == result.method and alt_extrapolation == result.extrapolation:
            continue
        try:
            alternatives.append(
                (
                    label,
                    determine_lattice_parameters(
                        indexing,
                        phase,
                        method=cast(Any, alt_method),
                        extrapolation=cast(Any, alt_extrapolation),
                        minimum_two_theta_deg=floor_arg,
                    ),
                )
            )
        except ValueError:
            continue
    if not alternatives:
        return None
    reported = float(result.a)
    rows_cross: list[dict[str, Any]] = [
        {
            "method": (
                f"Reported: {_METHOD_LABELS[result.method]}, "
                f"{EXTRAPOLATION_NAMES[result.extrapolation]}"
            ),
            "a_angstrom": reported,
            "sigma_angstrom": float(result.a_standard_uncertainty),
            "difference_ppm": 0.0,
            "reduced_chi_squared": float(result.reduced_chi_squared),
        }
    ]
    rows_cross += [
        {
            "method": label,
            "a_angstrom": float(item.a),
            "sigma_angstrom": float(item.a_standard_uncertainty),
            "difference_ppm": 1.0e6 * (float(item.a) - reported) / reported,
            "reduced_chi_squared": float(item.reduced_chi_squared),
        }
        for label, item in alternatives
    ]
    widest = max(abs(float(row["difference_ppm"])) for row in rows_cross)
    return ResultStage(
        key="cross_check",
        title="Comparison with other methods",
        summary=(
            f"The same {indexing.indexed_count} assigned reflections through "
            f"{len(alternatives)} other method"
            f"{'s' if len(alternatives) != 1 else ''} give values of a up to "
            f"{widest:.0f} ppm from the reported one."
        ),
        metrics=(ResultMetric("Largest difference", widest, "ppm"),),
        table=ResultTable(columns=_STAGE_CROSS_CHECK_COLUMNS, rows=tuple(rows_cross)),
        explanation=(
            "These alternatives reuse this run's peaks and assignment, so every "
            "difference is due to the method alone. A large gap between the fits "
            "with and without a systematic term says the term did real work; a gap "
            "within a few σ(a) says the specimen was well aligned. The average is "
            "shown for a cubic cell as a teaching comparison: it cannot remove an "
            "angle-dependent error, so its disagreement grows with the aberration. "
            "Prefer the method whose lattice-fit χ²ν is closest to 1."
        ),
        status="info",
        section="diagnostics",
        figures=(cross_check_figure(rows_cross),),
    )
