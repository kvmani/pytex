"""Crystallite size and microstrain from peak broadening.

Registers ``xrd.size_strain``.
Private part of :mod:`pytex.app.services.xrd`, which imports it.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Literal, cast

import numpy as np

from pytex.app.errors import InvalidInputError
from pytex.app.mathml import MINUS
from pytex.app.registry import (
    REGISTRY,
    ChoiceParameter,
    NumberParameter,
    TextParameter,
)
from pytex.app.results import (
    AppResult,
    Column,
    ResultTable,
)
from pytex.app.services._xrd_scan import _CITATION_CAGLIOTI_UVW, _CITATION_WH
from pytex.app.services.xrd_derivation import size_strain_derivation
from pytex.app.services.xrd_figures import (
    size_strain_figures,
    size_strain_highlights,
    williamson_hall_uncertainties,
)
from pytex.diffraction.xrd_instrument import (
    calibrate_instrument_broadening,
    deconvolve_instrument_width,
    scherrer_size_nm,
    signed_term,
    williamson_hall,
)

_SIZE_STRAIN_COLUMNS = (
    Column("two_theta_deg", "2\u03b8", units="\u00b0", numeric=True, digits=4),
    Column("observed_fwhm_deg", "Measured FWHM", units="\u00b0", numeric=True, digits=5),
    Column("instrument_fwhm_deg", "Instrument FWHM", units="\u00b0", numeric=True, digits=5),
    Column(
        "sample_fwhm_deg",
        "Sample FWHM",
        units="\u00b0",
        numeric=True,
        digits=5,
        help_text="What remains after the instrumental width is deconvolved; the only width a "
        "size or strain may be quoted from.",
    ),
    Column(
        "scherrer_size_nm",
        "Scherrer size",
        units="nm",
        numeric=True,
        digits=3,
        help_text="Attributes all remaining broadening to size, so it is a lower bound whenever "
        "strain is present.",
    ),
    Column("abscissa", "4 sin\u03b8", numeric=True, digits=5),
    Column("ordinate", "\u03b2 cos\u03b8", units="rad", numeric=True, digits=6),
)


@REGISTRY.operation(
    "xrd.size_strain",
    title="Crystallite size and microstrain",
    summary="Calibrate the instrumental width from a standard, then separate size from strain.",
    help_text=(
        "A measured peak is wider than the sample makes it. Until the instrumental contribution "
        "is removed, a crystallite size read off a width is not an underestimate of the truth "
        "\u2014 it is a measurement of the diffractometer.\n\n"
        "So this takes two lists of widths. The first is from a line-profile standard (NIST SRM "
        "660 LaB\u2086, SRM 640 silicon, or any specimen whose own broadening is negligible), "
        "and fits the Caglioti resolution function U tan\u00b2\u03b8 + V tan\u03b8 + W to it. "
        "That fit is exactly linear in U, V and W, so it needs no starting values and cannot "
        "fail to converge. The second is from your specimen, and is deconvolved against that "
        "calibration.\n\n"
        "What is left contains size and strain together, and one peak cannot separate them "
        "because both widen it. Their angular dependences differ \u2014 size broadening as "
        "1/cos\u03b8, strain as tan\u03b8 \u2014 so several peaks can: fitting "
        "\u03b2 cos\u03b8 = K\u03bb/D + 4\u03b5 sin\u03b8 puts the size in the intercept "
        "and the strain in the slope.\n\n"
        "Watch the R\u00b2. A poor straight line means the uniform-deformation assumption does "
        "not hold for this specimen \u2014 most often anisotropic broadening \u2014 and the "
        "size and strain should not then be quoted."
    ),
    parameters=(
        TextParameter(
            name="standard_peaks",
            label="Standard peak widths",
            help_text=(
                "Two numbers per line: 2\u03b8 in degrees, then the measured FWHM in degrees, "
                "for a line-profile standard. At least three peaks, spanning as wide an "
                "angular range as possible \u2014 three peaks within ten degrees of each other "
                "determine the parabola no better than one does.\n\n"
                "These are the LaB\u2086 lines at Cu K\u03b1, at the widths a representative "
                "Bragg\u2013Brentano instrument gives them, paired below with a specimen "
                "whose answer is known in advance: the untouched form returns exactly "
                "25 nm and 0.2% microstrain. Replace both columns with your own."
            ),
            multiline=True,
            default=(
                "21.36  0.0757\n30.38  0.0754\n37.44  0.0754\n43.51  0.0756\n48.96  0.0760\n5"
                "3.99  0.0764\n63.22  0.0777\n67.55  0.0785\n71.75  0.0794\n75.84  0.0806\n79"
                ".87  0.0818\n83.85  0.0833\n87.79  0.0850"
            ),
            placeholder="21.36  0.0784",
            group="Standard",
        ),
        TextParameter(
            name="sample_peaks",
            label="Sample peak widths",
            help_text=(
                "Two numbers per line: 2\u03b8 in degrees, then the measured FWHM in degrees, "
                "for the specimen under study, measured the same way as the standard's. At "
                "least two peaks, and in practice at least four across a wide range: the "
                "intercept of a line fitted over a narrow range is almost unconstrained."
            ),
            multiline=True,
            default=(
                "21.36  0.4167\n30.38  0.4600\n37.44  0.4966\n43.51  0.5305\n48.96  0.5630\n5"
                "3.99  0.5950\n63.22  0.6598\n67.55  0.6933\n71.75  0.7280\n75.84  0.7642\n79"
                ".87  0.8023\n83.85  0.8428\n87.79  0.8861"
            ),
            placeholder="21.36  0.4167",
            group="Specimen",
        ),
        NumberParameter(
            name="wavelength_angstrom",
            label="Wavelength",
            help_text="The radiation the widths were measured at.",
            units="\u00c5",
            default=1.5406,
            minimum=0.1,
            maximum=10.0,
            group="Specimen",
            symbol="wavelength",
        ),
        ChoiceParameter(
            name="mode",
            label="Deconvolution model",
            help_text=(
                "How the instrumental width is removed, which depends on peak shape. Gaussian "
                "subtracts in quadrature and suits a well-behaved laboratory instrument; "
                "Lorentzian subtracts directly and suits size-dominated broadening, which is "
                "Lorentzian-like; pseudo-Voigt separates the two components and treats each in "
                "its own algebra."
            ),
            options=(
                ("gaussian", "Gaussian", "Widths subtract in quadrature."),
                ("lorentzian", "Lorentzian", "Widths subtract directly."),
                ("pseudo_voigt", "Pseudo-Voigt", "Components separated, then recombined."),
            ),
            default="gaussian",
            group="Specimen",
        ),
        NumberParameter(
            name="shape_factor",
            label="Scherrer shape factor K",
            help_text=(
                "0.9 by convention for roughly spherical crystallites measured by FWHM. Every "
                "reported Scherrer size assumes a value of K, and most do not say which."
            ),
            default=0.9,
            minimum=0.5,
            maximum=1.5,
            advanced=True,
            group="Specimen",
        ),
    ),
    returns=(
        "One row per specimen reflection with its measured, instrumental and sample-only "
        "widths, plus the fitted crystallite size and microstrain."
    ),
    panel="xrd",
    citations=(_CITATION_WH, _CITATION_CAGLIOTI_UVW),
    tags=("XRD", "crystallite size", "microstrain", "Williamson-Hall", "Scherrer", "broadening"),
)
def _size_strain(request: dict[str, Any]) -> dict[str, Any]:
    def _peaks(text: str, field: str) -> tuple[np.ndarray, np.ndarray]:
        angles: list[float] = []
        widths: list[float] = []
        for number, line in enumerate(str(text).splitlines(), start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            fields = stripped.replace(",", " ").split()
            if len(fields) < 2:
                raise InvalidInputError(
                    f"Line {number} needs an angle and a width.",
                    field=field,
                    hint="Two numbers per line: 2\u03b8 in degrees, then FWHM in degrees.",
                )
            try:
                angles.append(float(fields[0]))
                widths.append(float(fields[1]))
            except ValueError as error:
                raise InvalidInputError(
                    f"Line {number} is not two numbers: {stripped!r}.",
                    field=field,
                    hint="Remove any header row, or comment it out with a leading `#`.",
                ) from error
        return np.asarray(angles, dtype=float), np.asarray(widths, dtype=float)

    standard_angles, standard_widths = _peaks(request["standard_peaks"], "standard_peaks")
    sample_angles, sample_widths = _peaks(request["sample_peaks"], "sample_peaks")
    wavelength = float(request["wavelength_angstrom"])
    shape_factor = float(request["shape_factor"])
    mode = cast(Literal["gaussian", "lorentzian", "pseudo_voigt"], request["mode"])

    try:
        instrument = calibrate_instrument_broadening(
            standard_angles, standard_widths, name="calibrated from the pasted standard"
        )
    except ValueError as error:
        raise InvalidInputError(
            f"The instrumental resolution function could not be fitted: {error}",
            field="standard_peaks",
            hint="Give at least three standard peaks spanning a wide angular range.",
        ) from error
    try:
        sample_only = deconvolve_instrument_width(
            sample_widths, instrument, sample_angles, mode=mode
        )
        analysis = williamson_hall(
            sample_angles,
            sample_only,
            wavelength_angstrom=wavelength,
            shape_factor=shape_factor,
        )
    except ValueError as error:
        raise InvalidInputError(
            f"Size and strain could not be separated: {error}",
            field="sample_peaks",
            hint="Specimen peaks must be wider than the instrument's own width at the same "
            "angle, and must span enough range to constrain the intercept.",
        ) from error

    instrument_widths = np.asarray(instrument.fwhm_deg(analysis.two_theta_deg), dtype=float)
    scherrer = scherrer_size_nm(
        analysis.sample_fwhm_deg,
        analysis.two_theta_deg,
        wavelength_angstrom=wavelength,
        shape_factor=shape_factor,
    )
    observed_sorted = np.asarray(
        [
            float(sample_widths[int(np.argmin(np.abs(sample_angles - angle)))])
            for angle in analysis.two_theta_deg
        ]
    )
    rows = tuple(
        {
            "two_theta_deg": float(analysis.two_theta_deg[index]),
            "observed_fwhm_deg": float(observed_sorted[index]),
            "instrument_fwhm_deg": float(instrument_widths[index]),
            "sample_fwhm_deg": float(analysis.sample_fwhm_deg[index]),
            "scherrer_size_nm": float(scherrer[index]),
            "abscissa": float(analysis.abscissa[index]),
            "ordinate": float(analysis.ordinate[index]),
        }
        for index in range(analysis.reflection_count)
    )
    notes = [
        "The instrumental width is a property of the diffractometer and its slits. A "
        "calibration only applies to widths measured in the same configuration and read the "
        "same way as the standard's.",
        "Scherrer sizes are quoted per reflection because their disagreement is informative: "
        "when they fall systematically with angle, the extra broadening is strain and the "
        "Williamson-Hall line is the answer to read.",
    ]
    if analysis.r_squared < 0.8:
        notes.insert(
            0,
            "The straight-line fit is poor, so the uniform-deformation assumption is not "
            "supported by these reflections and the size and strain should not be quoted.",
        )
    if analysis.microstrain < 0.0:
        notes.insert(
            0,
            "The fitted strain is negative, which the model cannot mean physically. Usually the "
            "instrumental width has been over-subtracted, or size broadening dominates and the "
            "slope is fitting noise.",
        )
    result = AppResult(
        title="Crystallite size and microstrain",
        summary=(
            f"D = {analysis.crystallite_size_nm:.4g} nm and \u03b5 = "
            f"{analysis.microstrain:.4g} ({100.0 * analysis.microstrain:.3g}%) from "
            f"{analysis.reflection_count} reflections, R\u00b2 = {analysis.r_squared:.5f}. "
            f"The instrument contributes FWHM\u00b2 = {instrument.caglioti_u:.6g} "
            f"tan\u00b2\u03b8{signed_term(instrument.caglioti_v, minus=MINUS)} tan\u03b8"
            f"{signed_term(instrument.caglioti_w, minus=MINUS)} deg\u00b2."
        ),
        table=ResultTable(
            columns=_SIZE_STRAIN_COLUMNS,
            rows=rows,
            caption="Specimen reflections, their widths at each stage, and the Williamson-Hall "
            "coordinates.",
        ),
        data={
            "abscissa": analysis.abscissa.tolist(),
            "ordinate": analysis.ordinate.tolist(),
            "slope": analysis.slope,
            "intercept": analysis.intercept,
            "r_squared": analysis.r_squared,
            "crystallite_size_nm": analysis.crystallite_size_nm,
            "microstrain": analysis.microstrain,
            "shape_factor": shape_factor,
            "wavelength_angstrom": wavelength,
            "caglioti_u": instrument.caglioti_u,
            "caglioti_v": instrument.caglioti_v,
            "caglioti_w": instrument.caglioti_w,
            "columns": [column.to_json() for column in _SIZE_STRAIN_COLUMNS],
            "describe": analysis.describe(),
            "instrument_describe": instrument.describe(),
        },
        inputs={
            "standard_peaks": request["standard_peaks"],
            "sample_peaks": request["sample_peaks"],
            "wavelength_angstrom": wavelength,
            "mode": mode,
            "shape_factor": shape_factor,
        },
        notes=tuple(notes),
        citations=(_CITATION_WH, _CITATION_CAGLIOTI_UVW),
    )
    statistics = williamson_hall_uncertainties(
        analysis.abscissa,
        analysis.ordinate,
        wavelength_angstrom=wavelength,
        shape_factor=shape_factor,
    )
    result = replace(
        result,
        highlights=size_strain_highlights(statistics, float(analysis.r_squared)),
        stages=size_strain_derivation(
            standard_angles=standard_angles,
            standard_widths=standard_widths,
            instrument=instrument,
            two_theta=np.asarray(analysis.two_theta_deg, dtype=float),
            observed=observed_sorted,
            instrumental=instrument_widths,
            sample=np.asarray(analysis.sample_fwhm_deg, dtype=float),
            abscissa=np.asarray(analysis.abscissa, dtype=float),
            ordinate=np.asarray(analysis.ordinate, dtype=float),
            slope=float(analysis.slope),
            intercept=float(analysis.intercept),
            r_squared=float(analysis.r_squared),
            wavelength=wavelength,
            shape_factor=shape_factor,
            mode=mode,
            statistics=statistics,
            scherrer_nm=np.asarray(scherrer, dtype=float),
        ),
        figures=size_strain_figures(
            standard_angles=standard_angles,
            standard_widths=standard_widths,
            instrument=instrument,
            sample_angles=np.asarray(analysis.two_theta_deg, dtype=float),
            observed_widths=observed_sorted,
            sample_widths=np.asarray(analysis.sample_fwhm_deg, dtype=float),
            abscissa=np.asarray(analysis.abscissa, dtype=float),
            ordinate=np.asarray(analysis.ordinate, dtype=float),
            scherrer_nm=np.asarray(scherrer, dtype=float),
            statistics=statistics,
        ),
    )
    return result.to_json()
