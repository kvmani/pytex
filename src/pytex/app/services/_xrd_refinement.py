"""Background estimation and Rietveld refinement of a measured scan.

Registers ``xrd.background`` and ``xrd.rietveld``.
Private part of :mod:`pytex.app.services.xrd`, which imports it.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Literal, cast

import numpy as np

from pytex.app.errors import InvalidInputError
from pytex.app.phases import phase_from_request
from pytex.app.radiation import radiation_from_request, radiation_parameters
from pytex.app.registry import (
    REGISTRY,
    BooleanParameter,
    ChoiceParameter,
    IndicesParameter,
    IntegerParameter,
    NumberParameter,
)
from pytex.app.results import (
    AppResult,
    Column,
    ResultTable,
)
from pytex.app.services._xrd_scan import (
    _CITATION_CULLITY,
    _CITATION_RIETVELD_METHOD,
    _CITATION_SNIP_METHOD,
    _CITATION_TOBY_R,
    _decimate,
    _demonstration_notes,
    _measured_from_request,
    _scan_parameters,
)
from pytex.app.services._xrd_stages import (
    _powder_label,
)
from pytex.app.services.calculator import phase_parameter
from pytex.app.services.xrd_figures import (
    background_figure,
    rietveld_figures,
)
from pytex.diffraction.rietveld import refine_rietveld
from pytex.diffraction.xrd_background import estimate_background
from pytex.diffraction.xrd_instrument import (
    InstrumentBroadening,
)

_BACKGROUND_COLUMNS = (
    Column("two_theta_deg", "2\u03b8", units="\u00b0", numeric=True, digits=4),
    Column("observed", "Observed", numeric=True, digits=2),
    Column("background", "Background", numeric=True, digits=2),
    Column(
        "subtracted",
        "Observed \u2212 background",
        numeric=True,
        digits=2,
        help_text="Clipped at zero: where the estimate crosses above the data, the model is "
        "what went wrong, not the measurement.",
    ),
)


@REGISTRY.operation(
    "xrd.background",
    title="Background estimation",
    summary="Separate the slowly varying background of a raw scan from its Bragg intensity.",
    help_text=(
        "A raw diffractogram is Bragg intensity plus a background built from air scatter, "
        "sample fluorescence, incoherent scattering, the holder and detector noise. Every "
        "quantitative use of the scan \u2014 integrated intensities, peak widths, refinement "
        "\u2014 depends on telling the two apart, and the separation is a modelling choice "
        "rather than a measurement.\n\n"
        "SNIP clips each point against the mean of its neighbours at a growing separation, in a "
        "domain that makes the clip insensitive to count level. It assumes only that the "
        "background varies more slowly with angle than the peaks do, so it follows curved and "
        "structured backgrounds that no low-order polynomial can. Use it to see what the "
        "background is doing.\n\n"
        "The Chebyshev fit discards points lying above the current curve and refits, "
        "repeatedly. The asymmetry is deliberate: peaks are one-sided excursions, so a "
        "symmetric rejection would drag the curve up into the peak feet. It yields the "
        "coefficients a refinement carries.\n\n"
        "Neither estimator is told where the peaks are, which is what allows a background to be "
        "used to find them. Estimate a background to look at it \u2014 but do not subtract it "
        "before a refinement, which fits it jointly."
    ),
    parameters=(
        phase_parameter(
            help_text=(
                "Only used to generate the demonstration scan. A pasted scan is analysed "
                "without reference to any phase, which is the point: the background estimate "
                "must not depend on knowing what the material is."
            ),
            builtin="ni_fcc",
        ),
        *_scan_parameters(),
        ChoiceParameter(
            name="method",
            label="Estimator",
            help_text=(
                "SNIP is non-parametric and follows curved backgrounds. The Chebyshev fit is "
                "parametric and produces coefficients a refinement can carry."
            ),
            options=(
                ("snip", "SNIP peak clipping", "Non-parametric; follows structured backgrounds."),
                (
                    "chebyshev",
                    "Chebyshev polynomial",
                    "Parametric; the family used inside whole-profile refinement.",
                ),
            ),
            default="snip",
            group="Estimator",
        ),
        NumberParameter(
            name="half_window_deg",
            label="SNIP clipping window",
            help_text=(
                "Half-width of the clipping window. Set it comfortably wider than the broadest "
                "peak and comfortably narrower than the curvature of the background: too small "
                "leaves peak feet behind as background, too large flattens real background "
                "structure."
            ),
            units="\u00b0 2\u03b8",
            default=2.0,
            minimum=0.05,
            maximum=20.0,
            group="Estimator",
        ),
        IntegerParameter(
            name="degree",
            label="Chebyshev degree",
            help_text=(
                "Polynomial order. Four to eight covers most laboratory scans; a high degree "
                "will absorb genuine broad features, including an amorphous halo you may want "
                "to see."
            ),
            default=6,
            minimum=0,
            maximum=20,
            group="Estimator",
        ),
        *radiation_parameters(
            help_text="Recorded with the profile, and used to generate a demonstration scan.",
            default="cu_ka",
            advanced=True,
        ),
    ),
    returns="The estimated background and the background-subtracted profile on the measured grid.",
    panel="xrd",
    citations=(_CITATION_SNIP_METHOD, _CITATION_CULLITY),
    tags=("XRD", "background", "SNIP", "Chebyshev", "experimental data"),
)
def _background(request: dict[str, Any]) -> dict[str, Any]:
    spec, phase = phase_from_request(request["phase"])
    radiation = radiation_from_request(request)
    measured, generated = _measured_from_request(request, phase, radiation)
    method = cast(Literal["snip", "chebyshev"], request["method"])
    try:
        estimate = estimate_background(
            measured,
            method=method,
            half_window_deg=float(request["half_window_deg"]),
            degree=int(request["degree"]),
        )
    except ValueError as error:
        raise InvalidInputError(
            f"The background could not be estimated: {error}",
            field="half_window_deg" if method == "snip" else "degree",
            hint="Widen or narrow the clipping window, or lower the polynomial degree.",
        ) from error

    subtracted = estimate.subtracted_intensity()
    rows_index = _decimate(estimate.point_count)
    rows = tuple(
        {
            "two_theta_deg": float(estimate.two_theta_deg[index]),
            "observed": float(estimate.observed_intensity[index]),
            "background": float(estimate.background[index]),
            "subtracted": float(subtracted[index]),
        }
        for index in rows_index
    )
    caption = f"Background of {measured.name} by the {method} estimator."
    if rows_index.size < estimate.point_count:
        caption += (
            f" Sampled to {rows_index.size} of {estimate.point_count} points for display; the "
            "plot and the JSON export carry every point."
        )
    notes = [
        "The background is a modelling choice, not a measurement. An estimate that clips into "
        "weak reflections removes intensity a refinement will then be unable to account for.",
        "Do not subtract a background before a Rietveld refinement. The refinement fits the "
        "background jointly, and subtracting first discards the correlation between background "
        "and scale that the reported uncertainties depend on.",
    ]
    if generated:
        notes = [*_demonstration_notes(phase.lattice.a), *notes]
    result = AppResult(
        title=f"Background of {measured.name}",
        summary=(
            f"The {method} estimator assigns "
            f"{100.0 * estimate.background_fraction:.1f}% of the total measured signal to "
            f"background over {estimate.point_count} points from "
            f"{estimate.two_theta_deg[0]:.2f}\u00b0 to {estimate.two_theta_deg[-1]:.2f}\u00b0 "
            f"2\u03b8, with a level between {float(np.min(estimate.background)):.4g} and "
            f"{float(np.max(estimate.background)):.4g}."
        ),
        table=ResultTable(columns=_BACKGROUND_COLUMNS, rows=rows, caption=caption),
        data={
            "two_theta_deg": estimate.two_theta_deg.tolist(),
            "observed": estimate.observed_intensity.tolist(),
            "background": estimate.background.tolist(),
            "subtracted": subtracted.tolist(),
            "columns": [column.to_json() for column in _BACKGROUND_COLUMNS],
            "method": method,
            "background_fraction": estimate.background_fraction,
            "synthetic": generated,
            "describe": estimate.describe(),
            "phase_name": spec.name,
        },
        inputs={
            "phase": spec.to_json(),
            "data_source": request["data_source"],
            "method": method,
            "half_window_deg": float(request["half_window_deg"]),
            "degree": int(request["degree"]),
            "radiation": request["radiation"],
            "wavelength_angstrom": float(radiation.wavelength_angstrom),
            "demonstration_seed": int(request["demonstration_seed"]),
        },
        notes=tuple(notes),
        citations=(_CITATION_SNIP_METHOD,),
    )
    result = replace(
        result,
        figures=(
            background_figure(
                estimate.two_theta_deg,
                estimate.observed_intensity,
                estimate.background,
                method=method,
                fraction=float(estimate.background_fraction),
            ),
        ),
    )
    return result.to_json()


_REFINEMENT_COLUMNS = (
    Column("parameter", "Parameter"),
    Column("value", "Refined value", help_text="Uncertainty on the last quoted digits."),
    Column("initial", "Started at", numeric=True, digits=6),
    Column("shift", "Moved by", numeric=True, digits=6),
    Column("units", "Units"),
    Column("meaning", "What it means"),
)


@REGISTRY.operation(
    "xrd.rietveld",
    title="Rietveld refinement",
    summary="Fit the whole measured profile and report how well the model accounts for it.",
    help_text=(
        "Rietveld's method fits the measured profile point by point against a pattern "
        "calculated from a structural model, rather than reducing the scan to integrated "
        "intensities first. Overlapping reflections cannot be separated reliably, but they can "
        "be calculated, so the overlap never has to be resolved.\n\n"
        "Refine the detector zero alongside the cell. A zero-point error and a cell dilation "
        "both move every peak, so holding the zero at nought lets the cell silently absorb it "
        "and return a confidently wrong lattice parameter with a small uncertainty attached.\n\n"
        "Read the fit from R_wp against R_exp, not from R_wp alone: R_exp is the value R_wp "
        "would take if the only remaining misfit were counting noise, so their ratio \u2014 the "
        "goodness of fit \u2014 is what removes the flattering effect of a large background. A "
        "goodness of fit near 1 means the model explains the data down to the noise; below 1 "
        "means it is following noise. Then read the difference curve, which is the most "
        "informative single output a refinement has.\n\n"
        "This refines the profile, the cell dilation, the zero point, the peak width, the "
        "texture strength and the background against a known structure. It does not refine "
        "atomic coordinates, occupancies or anisotropic displacement parameters: those need "
        "constraints and restraints this surface does not offer, and refining them without "
        "that apparatus buys a lower R factor and a structure nobody should publish."
    ),
    parameters=(
        phase_parameter(
            help_text=(
                "The structural model to test and adjust. It needs an atomic basis for "
                "structure-sensitive intensities; without one only geometry and multiplicity "
                "contribute, and the intensity ratios will not match any real scan."
            ),
            builtin="ni_fcc",
        ),
        *_scan_parameters(),
        *radiation_parameters(
            help_text="The radiation the scan was collected with. A wrong choice moves every "
            "calculated peak and the refinement will try to absorb it into the cell.",
            default="cu_ka",
        ),
        BooleanParameter(
            name="refine_cell",
            label="Refine the cell",
            help_text=(
                "Vary an isotropic dilation of the unit cell. Symmetry-preserving in every "
                "crystal system, which is why it is the safe general cell parameter."
            ),
            default=True,
            group="What to refine",
        ),
        BooleanParameter(
            name="refine_zero_shift",
            label="Refine the detector zero",
            help_text=(
                "Vary the zero-point error. Refine it whenever you refine the cell: they are "
                "correlated, and the one held fixed is absorbed by the one that is not."
            ),
            default=True,
            group="What to refine",
        ),
        BooleanParameter(
            name="refine_width",
            label="Refine the peak width",
            help_text=(
                "Vary the angle-independent Caglioti W. A width held at the wrong value leaves "
                "a residual with the derivative shape of the peak at every reflection, which "
                "shows up in the Durbin\u2013Watson statistic long before it shows up in R_wp."
            ),
            default=True,
            group="What to refine",
        ),
        BooleanParameter(
            name="refine_width_trend",
            label="Refine the width's angular trend",
            help_text=(
                "Also vary Caglioti U and V, so the width may follow "
                "U tan\u00b2\u03b8 + V tan\u03b8 + W across the scan. Worth it on a wide "
                "scan; on a narrow one U, V and W cannot be told apart and the uncertainties "
                "will say so."
            ),
            default=False,
            group="What to refine",
        ),
        BooleanParameter(
            name="refine_texture",
            label="Refine texture strength",
            help_text=(
                "Vary a March\u2013Dollase coefficient about the stated axis. Below 1 is "
                "plate-like and enhances the preferred reflections; above 1 is needle-like and "
                "suppresses them."
            ),
            default=False,
            group="What to refine",
        ),
        IndicesParameter(
            name="texture_axis",
            label="Preferred orientation (hkl)",
            help_text=(
                "The plane whose normals cluster along the specimen axis \u2014 (001) for a "
                "basal-textured sheet, (100) for many pressed powders. A texture strength "
                "about an unstated axis has no meaning, so this is required before texture may "
                "be refined."
            ),
            default=(1, 1, 1),
            group="What to refine",
        ),
        IntegerParameter(
            name="background_degree",
            label="Background degree",
            help_text=(
                "Chebyshev order, refined jointly with everything else. Four to eight covers "
                "most laboratory scans. If the difference curve wanders slowly under the whole "
                "pattern and the Durbin\u2013Watson statistic is low while the peaks look "
                "well fitted, the background is too stiff \u2014 raise it."
            ),
            default=8,
            minimum=0,
            maximum=20,
            group="Background",
        ),
        NumberParameter(
            name="starting_fwhm_deg",
            label="Starting peak width",
            help_text="Where the width refinement begins, as a full width at half maximum.",
            units="\u00b0 2\u03b8",
            default=0.10,
            minimum=0.01,
            maximum=3.0,
            advanced=True,
            group="Background",
        ),
        IntegerParameter(
            name="max_index",
            label="Index limit",
            help_text="Largest absolute h, k or l enumerated; raise it for wide high-angle scans.",
            default=6,
            minimum=1,
            maximum=12,
            advanced=True,
        ),
    ),
    returns=(
        "One row per refinement parameter, plus the observed, calculated, background and "
        "difference profiles and the agreement indices."
    ),
    panel="xrd",
    citations=(_CITATION_RIETVELD_METHOD, _CITATION_TOBY_R, _CITATION_CULLITY),
    tags=("XRD", "Rietveld", "refinement", "lattice parameter", "R factor", "experimental data"),
)
def _rietveld(request: dict[str, Any]) -> dict[str, Any]:
    spec, phase = phase_from_request(request["phase"])
    radiation = radiation_from_request(request)
    measured, generated = _measured_from_request(request, phase, radiation)

    refine: list[str] = ["scale"]
    if bool(request["refine_cell"]):
        refine.append("lattice_scale")
    if bool(request["refine_zero_shift"]):
        refine.append("zero_shift_deg")
    if bool(request["refine_width"]):
        refine.append("caglioti_w")
    if bool(request["refine_width_trend"]):
        refine.extend(("caglioti_u", "caglioti_v"))
    texture_axis = tuple(int(value) for value in request["texture_axis"])
    if bool(request["refine_texture"]):
        refine.append("march_coefficient")

    try:
        result_object = refine_rietveld(
            measured,
            phase,
            radiation=radiation,
            instrument=InstrumentBroadening.ideal(float(request["starting_fwhm_deg"])),
            refine=tuple(refine),
            background_degree=int(request["background_degree"]),
            preferred_orientation_plane=cast(tuple[int, int, int], texture_axis),
            max_index=int(request["max_index"]),
            intensity_model="xray_tabulated",
        )
    except ValueError as error:
        raise InvalidInputError(
            f"The refinement could not be run: {error}",
            hint="Check that the phase, the radiation and the scan belong together, and that "
            "the scan covers enough reflections to constrain what is being refined.",
        ) from error

    rows = tuple(
        {
            "parameter": parameter.name,
            "value": parameter.format() if parameter.refined else f"{parameter.value:.6g}",
            "initial": float(parameter.initial_value),
            "shift": float(parameter.shift),
            "units": parameter.units or "",
            "meaning": parameter.description
            + ("" if parameter.refined else " Held fixed in this refinement."),
        }
        for parameter in result_object.parameters
    )
    profile_index = _decimate(result_object.point_count)
    notes = [
        "This refinement varies scale, cell dilation, zero point, profile width, background and "
        "texture strength only. It does not refine atomic coordinates, occupancies or "
        "anisotropic displacement parameters, so it tests and adjusts a structural model rather "
        "than determining a structure.",
        "Standard uncertainties are precision estimates conditional on the model being right. "
        "They say nothing about whether it is right, and are routinely optimistic by a factor of "
        "two or three because neighbouring profile points are correlated.",
        "A parameter reported with an enormous uncertainty is one the data cannot determine "
        "separately from another; that is the intended signal, not a numerical failure.",
    ]
    if not result_object.converged:
        notes.insert(
            0,
            "The optimizer did not converge. The values below are wherever it halted and must "
            "not be quoted.",
        )
    if generated:
        notes = [*_demonstration_notes(phase.lattice.a), *notes]
    result = AppResult(
        title=f"Rietveld refinement of {spec.name}",
        summary=(
            f"R_wp = {100.0 * result_object.weighted_profile_r_factor:.3f}% against an R_exp of "
            f"{100.0 * result_object.expected_r_factor:.3f}%, a goodness of fit of "
            f"{result_object.goodness_of_fit:.3f} and R_Bragg = "
            f"{100.0 * result_object.bragg_r_factor:.3f}%, varying "
            f"{result_object.refined_parameter_count} parameters against "
            f"{result_object.point_count} observations. Refined cell: a = "
            f"{result_object.phase.lattice.a:.5f} \u00c5."
        ),
        table=ResultTable(
            columns=_REFINEMENT_COLUMNS,
            rows=rows,
            caption=f"Refinement parameters for {spec.name}.",
        ),
        data={
            "two_theta_deg": result_object.two_theta_deg[profile_index].tolist(),
            "observed": result_object.observed_intensity[profile_index].tolist(),
            "calculated": result_object.calculated_intensity[profile_index].tolist(),
            "background": result_object.background_intensity[profile_index].tolist(),
            "residual": result_object.residual_intensity[profile_index].tolist(),
            "reflections": [
                {
                    "hkl_label": _powder_label(
                        cast(
                            tuple[int, int, int],
                            tuple(int(value) for value in reflection.miller_indices),
                        ),
                        spec=spec,
                    ),
                    "two_theta_deg": float(reflection.two_theta_deg),
                    "d_angstrom": float(reflection.d_spacing_angstrom),
                }
                for reflection in result_object.reflections
            ],
            "columns": [column.to_json() for column in _REFINEMENT_COLUMNS],
            "profile_r_factor": result_object.profile_r_factor,
            "weighted_profile_r_factor": result_object.weighted_profile_r_factor,
            "expected_r_factor": result_object.expected_r_factor,
            "bragg_r_factor": result_object.bragg_r_factor,
            "goodness_of_fit": result_object.goodness_of_fit,
            "durbin_watson": result_object.durbin_watson,
            "weight_model": result_object.weight_model,
            "converged": result_object.converged,
            "refined_lattice_a": result_object.phase.lattice.a,
            "synthetic": generated,
            "describe": result_object.describe(),
            "phase_name": spec.name,
        },
        inputs={
            "phase": spec.to_json(),
            "data_source": request["data_source"],
            "radiation": request["radiation"],
            "wavelength_angstrom": float(radiation.wavelength_angstrom),
            "refine": list(refine),
            "background_degree": int(request["background_degree"]),
            "starting_fwhm_deg": float(request["starting_fwhm_deg"]),
            "texture_axis": list(texture_axis),
            "max_index": int(request["max_index"]),
            "demonstration_seed": int(request["demonstration_seed"]),
        },
        notes=tuple(notes),
        citations=(_CITATION_RIETVELD_METHOD, _CITATION_TOBY_R),
    )
    result = replace(
        result,
        figures=rietveld_figures(
            result_object,
            labels=[
                _powder_label(
                    cast(
                        tuple[int, int, int],
                        tuple(int(value) for value in reflection.miller_indices),
                    ),
                    spec=spec,
                    style="mathtext",
                )
                for reflection in result_object.reflections
            ],
        ),
    )
    return result.to_json()
