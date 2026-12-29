"""The contrast transfer function of an aberration-corrected microscope.

Registers ``tem.ctf_calculator``. Private part of :mod:`pytex.app.services.tem_hrem`,
which imports it.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

from pytex.app.derivation import after_result
from pytex.app.registry import (
    REGISTRY,
    ChoiceParameter,
    DocumentationLink,
    NumberParameter,
)
from pytex.app.results import AppResult, Column, ResultTable
from pytex.app.services._hrem_specimen import (
    _aberrations_from_request,
    _mode_warnings,
    _residual_rows,
)
from pytex.app.services.ctf_derivation import ctf_derivation
from pytex.diffraction.hrem import (
    DoubleCorrectionMode,
)


@REGISTRY.operation(
    "tem.ctf_calculator",
    title="CTF calculator",
    summary=(
        "Calculate objective lens Contrast Transfer Function (CTF), damping envelopes, "
        "and resolution limits."
    ),
    help_text=(
        "Calculate the 1D Contrast Transfer Function and Frank partial coherence damping envelopes "
        "for high-resolution electron microscopy. Computes point resolution at the Scherzer zero "
        "crossing, temporal and spatial coherence damping, and the information limit."
    ),
    panel="tem_hrem",
    documentation=DocumentationLink("HRTEM multislice and CTF", "theory/hrem_multislice_and_ctf"),
    returns=(
        "1D CTF curves, phase shift, damping envelopes, point resolution, and information limit."
    ),
    parameters=(
        NumberParameter(
            name="beam_energy_kev",
            label="Accelerating voltage",
            default=200.0,
            minimum=20.0,
            maximum=1000.0,
            units="kV",
            row="optics_primary",
            field_width="short",
            help_text="Accelerating potential in kV.",
        ),
        ChoiceParameter(
            name="mode",
            label="Optics mode",
            options=(
                ("uncorrected", "Uncorrected TEM", "Conventional uncorrected objective lens"),
                ("cs_corrected", "Cs-corrected", "Spherical aberration corrected"),
                ("double_corrected", "Double-corrected", "Cs and Cc aberration corrected"),
                ("ncsi", "Negative Cs Imaging", "Negative Cs imaging with overfocus"),
            ),
            default="double_corrected",
            row="optics_primary",
            field_width="medium",
            help_text="Aberration correction mode.",
        ),
        NumberParameter(
            name="defocus_angstrom",
            label="Objective lens defocus",
            default=-30.0,
            units="Å",
            symbol="defocus",
            row="aberrations",
            field_width="short",
            help_text="Objective lens defocus in Angstrom.",
        ),
        NumberParameter(
            name="cs_um",
            label="Spherical aberration coefficient",
            default=0.0,
            units="µm",
            symbol="spherical_aberration",
            row="aberrations",
            field_width="short",
            help_text="Spherical aberration coefficient Cs in micrometers.",
        ),
        NumberParameter(
            name="c5_mm",
            label="Fifth-order spherical aberration",
            default=0.0,
            units="mm",
            symbol="spherical_aberration_5th",
            row="aberrations",
            field_width="short",
            help_text=(
                "Fifth-order spherical aberration C5 in millimetres. Round, so it shifts phase "
                "transfer equally at every azimuth; it is what limits a Cs-corrected lens once "
                "the third-order term is tuned out."
            ),
        ),
        NumberParameter(
            name="astigmatism_angstrom",
            label="Two-fold astigmatism",
            default=0.0,
            minimum=0.0,
            units="Å",
            symbol="astigmatism_2fold",
            row="astigmatism",
            field_width="short",
            help_text=(
                "Two-fold astigmatism amplitude C12 in Angstrom. Along its own azimuth it acts "
                "as a defocus offset of +C12 and across it as -C12, so it splits the point "
                "resolution between two orthogonal directions."
            ),
        ),
        NumberParameter(
            name="astigmatism_angle_deg",
            label="Astigmatism azimuth",
            default=0.0,
            minimum=0.0,
            maximum=180.0,
            units="°",
            symbol="astigmatism_2fold_azimuth",
            row="astigmatism",
            field_width="short",
            help_text=(
                "Azimuth phi12 of the two-fold astigmatism axis in the back focal plane. "
                "The term has period 180°, so azimuths beyond that repeat."
            ),
        ),
        NumberParameter(
            name="coma_angstrom",
            label="Axial coma",
            default=0.0,
            minimum=0.0,
            units="Å",
            symbol="axial_coma",
            row="coma",
            field_width="short",
            help_text=(
                "Axial coma amplitude C21 in Angstrom. Single-fold, so it transfers differently "
                "in opposite directions and shifts image detail asymmetrically."
            ),
        ),
        NumberParameter(
            name="coma_angle_deg",
            label="Coma azimuth",
            default=0.0,
            minimum=0.0,
            maximum=360.0,
            units="°",
            symbol="axial_coma_azimuth",
            row="coma",
            field_width="short",
            help_text="Azimuth phi21 of the axial coma axis in the back focal plane.",
        ),
        NumberParameter(
            name="trefoil_angstrom",
            label="Trefoil",
            default=0.0,
            minimum=0.0,
            units="Å",
            symbol="trefoil",
            row="trefoil",
            field_width="short",
            help_text=(
                "Three-fold astigmatism (trefoil) amplitude C23 in Angstrom. The dominant "
                "residual of many hexapole correctors."
            ),
        ),
        NumberParameter(
            name="trefoil_angle_deg",
            label="Trefoil azimuth",
            default=0.0,
            minimum=0.0,
            maximum=120.0,
            units="°",
            symbol="trefoil_azimuth",
            row="trefoil",
            field_width="short",
            help_text=(
                "Azimuth phi23 of the trefoil axis in the back focal plane. "
                "The term has period 120°, so azimuths beyond that repeat."
            ),
        ),
        NumberParameter(
            name="focal_spread_angstrom",
            label="Chromatic focal spread",
            default=10.0,
            minimum=0.0,
            maximum=100.0,
            units="Å",
            symbol="focal_spread",
            row="coherence",
            field_width="short",
            help_text="Temporal coherence 1/e focal spread in Angstrom.",
        ),
        NumberParameter(
            name="convergence_semiangle_mrad",
            label="Convergence semi-angle",
            default=0.2,
            minimum=0.0,
            maximum=5.0,
            units="mrad",
            row="coherence",
            field_width="short",
            help_text="Illumination convergence semi-angle in mrad.",
        ),
        NumberParameter(
            name="aperture_cutoff_mrad",
            label="Objective aperture cutoff",
            default=25.0,
            minimum=0.0,
            maximum=100.0,
            units="mrad",
            symbol="semiangle_cutoff",
            row="coherence",
            field_width="short",
            help_text="Objective aperture cutoff semi-angle in mrad.",
        ),
        NumberParameter(
            name="max_q_inv_angstrom",
            label="Frequency range",
            default=2.5,
            minimum=0.5,
            maximum=10.0,
            units="Å⁻¹",
            row="cut",
            field_width="short",
            help_text=(
                "Upper spatial frequency of the profile. A corrected instrument transfers well "
                "beyond the 2.5 Å⁻¹ that suits an uncorrected one."
            ),
        ),
        NumberParameter(
            name="azimuth_deg",
            label="Cut azimuth",
            default=0.0,
            minimum=0.0,
            maximum=360.0,
            units="°",
            symbol="ctf_azimuth",
            row="cut",
            field_width="short",
            help_text=(
                "Azimuth of the radial cut through the back focal plane. A round lens transfers "
                "identically at every azimuth; once a residual term is nonzero this selects one "
                "direction, and the azimuthal band shows the spread across all of them."
            ),
        ),
    ),
)
def _calculate_ctf(request: dict[str, Any]) -> dict[str, Any]:
    voltage = float(request.get("beam_energy_kev", 200.0))
    mode_str = str(request.get("mode", "double_corrected"))
    defocus = float(request.get("defocus_angstrom", -30.0))
    cs_um = float(request.get("cs_um", 0.0))
    azimuth = float(request.get("azimuth_deg", 0.0))

    mode = DoubleCorrectionMode(mode_str)
    aberr = _aberrations_from_request(
        {"focal_spread_angstrom": 10.0, "aperture_cutoff_mrad": 25.0, **request},
        voltage,
        defocus,
        cs_um,
        mode,
    )

    max_q = float(request.get("max_q_inv_angstrom", 2.5))
    ctf = aberr.evaluate_ctf_1d(max_q_inv_angstrom=max_q, num_points=500, azimuth_deg=azimuth)
    band = aberr.evaluate_ctf_azimuthal(
        max_q_inv_angstrom=max_q, num_radial=500, num_azimuthal=72
    )

    first_zero_str = (
        f"{ctf.point_resolution_angstrom:.3f}"
        if not math.isnan(ctf.point_resolution_angstrom)
        else "N/A"
    )
    info_limit_str = (
        f"{ctf.information_limit_angstrom:.3f}"
        if not math.isnan(ctf.information_limit_angstrom)
        else "N/A"
    )
    best_over_azimuth, worst_over_azimuth = band.point_resolution_range_angstrom

    table = ResultTable(
        columns=(
            Column("parameter", "Parameter", help_text="Optical characteristic"),
            Column("value", "Value", help_text="Computed value"),
            Column("units", "Units", help_text="Physical units"),
        ),
        rows=(
            {
                "parameter": "Accelerating voltage",
                "value": f"{aberr.energy_kev:.1f}",
                "units": "kV",
            },
            {
                "parameter": "Relativistic wavelength",
                "value": f"{aberr.wavelength_angstrom:.5f}",
                "units": "Å",
            },
            {
                "parameter": "Interaction parameter σ",
                "value": f"{aberr.interaction_parameter_inv_v_angstrom:.6f}",
                "units": "V⁻¹Å⁻¹",
            },
            {
                "parameter": "Objective lens defocus",
                "value": f"{aberr.defocus_angstrom:.1f}",
                "units": "Å",
            },
            {"parameter": "Spherical aberration Cs", "value": f"{aberr.cs_um:.2f}", "units": "µm"},
            {
                "parameter": "First zero crossing frequency",
                "value": f"{ctf.first_zero_q_inv_angstrom:.3f}",
                "units": "Å⁻¹",
            },
            {"parameter": "First zero point resolution", "value": first_zero_str, "units": "Å"},
            {
                "parameter": "Information limit frequency",
                "value": f"{ctf.information_limit_q_inv_angstrom:.3f}",
                "units": "Å⁻¹",
            },
            {"parameter": "Information limit d-spacing", "value": info_limit_str, "units": "Å"},
            {
                "parameter": "Scherzer defocus Δf_Sch",
                "value": f"{aberr.scherzer_defocus_angstrom:.1f}",
                "units": "Å",
            },
            {
                "parameter": "Scherzer point resolution",
                "value": f"{aberr.scherzer_resolution_angstrom:.2f}",
                "units": "Å",
            },
            *(
                {"parameter": row["metric"], "value": row["value"], "units": row["units"]}
                for row in _residual_rows(aberr)
            ),
            *(
                (
                    {
                        "parameter": "Cut azimuth θ",
                        "value": f"{ctf.azimuth_deg:.1f}",
                        "units": "°",
                    },
                    {
                        "parameter": "Point resolution over azimuth",
                        "value": f"{best_over_azimuth:.3f} – {worst_over_azimuth:.3f}",
                        "units": "Å",
                    },
                    {
                        "parameter": "Resolution anisotropy",
                        "value": f"{band.resolution_anisotropy_angstrom:.3f}",
                        "units": "Å",
                    },
                    {
                        "parameter": "Coarsest transfer azimuth",
                        "value": f"{band.worst_azimuth_deg:.1f}",
                        "units": "°",
                    },
                )
                if aberr.has_azimuthal_aberrations and not math.isnan(best_over_azimuth)
                else ()
            ),
        ),
        caption="Objective lens Contrast Transfer Function optical properties",
    )

    mode_display_labels = {
        "uncorrected": "Uncorrected TEM",
        "cs_corrected": "Cs-corrected",
        "double_corrected": "Double-corrected",
        "ncsi": "Negative Cs Imaging",
    }
    mode_label = mode_display_labels.get(mode.value, mode.value)

    summary_text = (
        f"Objective lens Contrast Transfer Function for {mode_label} optics at "
        f"{aberr.energy_kev:.1f} kV (wavelength λ = {aberr.wavelength_angstrom:.5f} Å). "
        f"Defocus Δf = {aberr.defocus_angstrom:.1f} Å and Cs = {aberr.cs_um:.2f} µm "
        f"produce a point resolution of {first_zero_str} Å and an information limit "
        f"of {info_limit_str} Å."
    )
    if aberr.has_azimuthal_aberrations:
        residual_written = ", ".join(
            f"{symbol} = {amplitude:.1f} Å at {angle:.1f}°"
            for _key, symbol, amplitude, angle in aberr.residual_aberration_terms()
        )
        summary_text += (
            f" That figure is the cut at azimuth θ = {ctf.azimuth_deg:.1f}°, not the whole lens: "
            f"the residual non-round aberrations {residual_written} make phase transfer depend on "
            "direction."
        )
        if not math.isnan(best_over_azimuth):
            summary_text += (
                f" Across azimuth the point resolution runs from {best_over_azimuth:.2f} Å to "
                f"{worst_over_azimuth:.2f} Å, an anisotropy of "
                f"{band.resolution_anisotropy_angstrom:.2f} Å, coarsest at "
                f"{band.worst_azimuth_deg:.1f}°."
            )

    app_res = AppResult(
        title=f"CTF: {aberr.energy_kev:.0f} kV ({mode_label})",
        summary=summary_text,
        table=table,
        data={
            "spatial_frequencies": ctf.spatial_frequencies_inv_angstrom.tolist(),
            "transfer_function": ctf.transfer_function.tolist(),
            "undamped_ctf": ctf.ctf_undamped.tolist(),
            "total_envelope": ctf.total_envelope.tolist(),
            "temporal_envelope": ctf.temporal_envelope.tolist(),
            "spatial_envelope": ctf.spatial_envelope.tolist(),
            "point_resolution_angstrom": ctf.point_resolution_angstrom,
            "information_limit_angstrom": ctf.information_limit_angstrom,
            "azimuth_deg": ctf.azimuth_deg,
            "has_azimuthal_aberrations": aberr.has_azimuthal_aberrations,
            "azimuthal_transfer_min": band.transfer_min.tolist(),
            "azimuthal_transfer_max": band.transfer_max.tolist(),
            "azimuthal_point_resolution_best_angstrom": best_over_azimuth,
            "azimuthal_point_resolution_worst_angstrom": worst_over_azimuth,
            "resolution_anisotropy_angstrom": band.resolution_anisotropy_angstrom,
            "worst_azimuth_deg": band.worst_azimuth_deg,
            "azimuths_deg": band.azimuths_deg.tolist(),
            "azimuthal_point_resolution_angstrom": [
                None if math.isnan(value) else float(value)
                for value in band.point_resolution_angstrom
            ],
            "residual_aberrations": [
                {
                    "key": key,
                    "symbol": symbol,
                    "amplitude_angstrom": amplitude,
                    "azimuth_deg": angle,
                }
                for key, symbol, amplitude, angle in aberr.residual_aberration_terms()
            ],
            "description": ctf.describe(),
            "azimuthal_description": band.describe(),
        },
        inputs=dict(request),
        notes=(
            "Temporal coherence envelope modelled via Frank's Gaussian focal spread approximation.",
            "Spatial coherence envelope modelled via convergence angle illumination integration.",
            (
                "Frank's envelopes are isotropic, so the azimuthal spread reported here is that "
                "of the transfer oscillation, not of the coherence damping."
            ),
        ),
        citations=(
            "Frank (1973), An envelope for the transfer function, Optik 38, 519-536.",
            "Scherzer (1949), The theoretical resolution limit, J. Appl. Phys. 20, 20-29.",
            "Kirkland (2010), Advanced Computing in Electron Microscopy, 2nd ed.",
        ),
    )
    app_res = replace(
        app_res,
        stages=after_result(
            tuple(app_res.stages), ctf_derivation(aberrations=aberr, ctf=ctf)
        ),
    )
    return replace(
        app_res, warnings=(*app_res.warnings, *_mode_warnings(mode, cs_um))
    ).to_json()
