# ruff: noqa: RUF001
"""Measured scans: their upload, their demonstration stand-in and the citations they share.

Private part of :mod:`pytex.app.services.xrd`, which imports it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from pytex.app.errors import InvalidInputError
from pytex.app.logbook import APP_LOG
from pytex.app.radiation import MONOCHROMATIC
from pytex.app.registry import (
    ChoiceParameter,
    IntegerParameter,
    ObjectParameter,
    TextParameter,
)
from pytex.app.uploads import READER_FAILURES, uploaded_file
from pytex.diffraction.rietveld import _scaled_phase
from pytex.diffraction.xrd import RadiationSpec, generate_xrd_pattern
from pytex.diffraction.xrd_measurement import MeasuredPowderPattern, read_powder_pattern

_CITATION_CULLITY = "Cullity & Stock, Elements of X-Ray Diffraction, 3rd ed., Chs. 3–4."


_CITATION_BEARDEN = "Bearden, Rev. Mod. Phys. 39 (1967) 78, doi:10.1103/RevModPhys.39.78."


# ---------------------------------------------------------------------------
# Quantitative analysis: background, refinement, and size/strain.
#
# These three operations work on a *measured* profile, which the simulation
# operation above does not. Where the scan comes from is therefore the first
# question each of them has to answer, and it is answered by one shared control
# rather than three, so a scan pasted into one view means the same thing in the
# next.
# ---------------------------------------------------------------------------

_CITATION_RIETVELD_METHOD = (
    "Rietveld, J. Appl. Crystallogr. 2 (1969) 65, doi:10.1107/S0021889869006558."
)


_CITATION_TOBY_R = "Toby, Powder Diffr. 21 (2006) 67, doi:10.1154/1.2179804."


_CITATION_SNIP_METHOD = (
    "Ryan et al., Nucl. Instrum. Methods B 34 (1988) 396, doi:10.1016/0168-583X(88)90063-8."
)


_CITATION_CAGLIOTI_UVW = (
    "Caglioti, Paoletti & Ricci, Nucl. Instrum. 3 (1958) 223, doi:10.1016/0369-643X(58)90029-X."
)


_CITATION_WH = "Williamson & Hall, Acta Metall. 1 (1953) 22, doi:10.1016/0001-6160(53)90006-6."


#: How a demonstration scan departs from the ideal. These are stated here, used
#: by the synthesizer, and quoted back in every result that uses it, so a
#: simulated measurement can never be mistaken for a real one or its answer
#: mistaken for a discovery.
_DEMO_LATTICE_SCALE = 1.003


_DEMO_ZERO_SHIFT_DEG = 0.05


_DEMO_FWHM_DEG = 0.14


_DEMO_PEAK_COUNTS = 20000.0


_DEMO_BACKGROUND_COUNTS = 150.0


#: The most rows any profile table carries. The full curve always travels in
#: `data` for the plot; the table is what a reader scrolls and what the CSV
#: export writes, and thirty thousand rows serves neither.
_MAX_PROFILE_ROWS = 1200


PATTERN_FILE_SUFFIXES: tuple[str, ...] = (".xy", ".xrdml", ".csv", ".dat", ".txt")


def _scan_parameters(*, group: str = "Measurement") -> tuple[Any, ...]:
    """Return the shared "where does the scan come from" controls.

    One declaration, used by every analysis operation, so the meaning of an
    experimental scan cannot drift between views.
    """

    return (
        ChoiceParameter(
            name="data_source",
            label="Scan source",
            help_text=(
                "Where the measured profile comes from. A demonstration scan is generated from "
                "the selected phase with a deliberate cell dilation, zero-point error, peak "
                "width and curved background, then given Poisson counting noise. An experimental "
                "pattern file (.xy, .xrdml, .csv, .dat) can be opened and loaded directly."
            ),
            options=(
                (
                    "demonstration",
                    "Generate a demonstration scan",
                    "Synthetic, with known answers, for learning and method development.",
                ),
                (
                    "file",
                    "Use an experimental pattern file",
                    "An experimental powder diffractogram (.xy, .xrdml, .csv, .dat).",
                ),
                (
                    "paste",
                    "Use the pasted scan",
                    "Two columns of your own data: 2θ and intensity (legacy fallback).",
                ),
            ),
            default="demonstration",
            group=group,
        ),
        ObjectParameter(
            name="scan_file",
            label="Pattern file",
            help_text=(
                "An experimental powder diffraction pattern (.xy, .xrdml, .csv, .dat). "
                "Opened through **Open a pattern file** in the workbench rail."
            ),
            required=False,
            group=group,
        ),
        TextParameter(
            name="scan",
            label="Pasted scan",
            help_text=(
                "Two numbers per line: 2θ in degrees, then intensity. Blank lines and "
                "lines beginning with `#` are ignored, and commas count as separators so a "
                "pasted `.xy` or CSV export works unchanged.\n\n"
                "Paste the **raw** scan. Do not subtract a background first: the refinement "
                "fits the background jointly with everything else, and subtracting beforehand "
                "discards the correlation between background and scale that the reported "
                "uncertainties depend on."
            ),
            multiline=True,
            required=False,
            default="",
            placeholder="30.00  152\n30.02  148\n30.04  157",
            advanced=True,
            group=group,
        ),
        IntegerParameter(
            name="demonstration_seed",
            label="Demonstration noise seed",
            help_text=(
                "Seed for the counting noise of the demonstration scan, so a result is "
                "reproducible. Ignored when an experimental pattern is used."
            ),
            default=20260905,
            minimum=0,
            maximum=2**31 - 1,
            advanced=True,
            group=group,
            field_width="short",
        ),
    )


def _parse_scan(text: str) -> tuple[np.ndarray, np.ndarray]:
    """Read a pasted two-column scan into angles and intensities."""

    angles: list[float] = []
    intensities: list[float] = []
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        fields = stripped.replace(",", " ").split()
        if len(fields) < 2:
            raise InvalidInputError(
                f"Line {number} of the pasted scan has only one number.",
                field="scan",
                hint="Each line needs a 2θ value and an intensity, separated by "
                "whitespace or a comma.",
            )
        try:
            angle, intensity = float(fields[0]), float(fields[1])
        except ValueError as error:
            raise InvalidInputError(
                f"Line {number} of the pasted scan is not two numbers: {stripped!r}.",
                field="scan",
                hint="Remove header text, or comment it out with a leading `#`.",
            ) from error
        angles.append(angle)
        intensities.append(intensity)
    if len(angles) < 20:
        raise InvalidInputError(
            f"The pasted scan holds {len(angles)} points; at least 20 are needed to analyse a "
            "profile.",
            field="scan",
            hint="Paste the whole scan, not a summary of its peaks.",
        )
    return np.asarray(angles, dtype=float), np.asarray(intensities, dtype=float)


def _measured_from_request(
    request: dict[str, Any], phase: Any, radiation: RadiationSpec
) -> tuple[MeasuredPowderPattern, bool]:
    """Return the profile to analyse, and whether it was generated rather than measured."""

    data_source = str(request.get("data_source", "demonstration"))
    scan_file = request.get("scan_file")

    if data_source == "file" or scan_file:
        if not scan_file:
            raise InvalidInputError(
                "No experimental pattern file was provided.",
                field="scan_file",
                hint=(
                    "Choose an experimental pattern file (.xy, .xrdml, .csv, .dat) using the "
                    "pattern loader, or switch the scan source back to the demonstration scan."
                ),
            )
        with uploaded_file(scan_file, field="scan_file", suffixes=PATTERN_FILE_SUFFIXES) as (
            path,
            name,
        ):
            try:
                pattern = read_powder_pattern(path, name=name, radiation=radiation)
            except READER_FAILURES as error:
                raise InvalidInputError(
                    f"The pattern file {name} could not be read: {error}",
                    field="scan_file",
                    hint=(
                        "Verify that the file is a valid 2-column .xy/.csv or a PANalytical .xrdml "
                        "powder scan with increasing 2θ angles."
                    ),
                ) from error
        APP_LOG.info(
            f"Loaded experimental pattern '{pattern.name}' ({len(pattern)} points).",
            source="xrd",
            detail={
                "points": len(pattern),
                "two_theta_min": float(pattern.two_theta_deg[0]),
                "two_theta_max": float(pattern.two_theta_deg[-1]),
            },
        )
        return pattern, False

    if data_source == "paste":
        text = str(request.get("scan") or "")
        if not text.strip():
            raise InvalidInputError(
                "No scan was pasted.",
                field="scan",
                hint="Paste two columns of data, or switch the scan source back to the "
                "demonstration scan.",
            )
        angles, intensities = _parse_scan(text)
        try:
            return (
                MeasuredPowderPattern(
                    name="pasted scan",
                    two_theta_deg=angles,
                    intensity=intensities,
                    radiation=radiation,
                ),
                False,
            )
        except ValueError as error:
            raise InvalidInputError(
                f"The pasted scan could not be read as a profile: {error}",
                field="scan",
                hint="Angles must increase strictly down the column and intensities must be "
                "finite and non-negative.",
            ) from error

    dilated = _scaled_phase(phase, _DEMO_LATTICE_SCALE)
    low, high = _demonstration_range_deg(request, radiation)
    try:
        ideal = generate_xrd_pattern(
            dilated,
            radiation=radiation,
            two_theta_range_deg=(low, high),
            resolution_deg=0.02,
            broadening_fwhm_deg=_DEMO_FWHM_DEG,
            intensity_model="xray_tabulated",
        )
    except ValueError as error:
        raise InvalidInputError(
            f"A demonstration scan could not be generated for this phase: {error}",
            field="phase",
            hint="Choose a phase with an atomic basis, or open an experimental pattern instead.",
        ) from error
    angles = ideal.two_theta_grid_deg + _DEMO_ZERO_SHIFT_DEG
    # The curved background hump sits where it does on the Cu scan (34 degrees, 6 wide),
    # scaled with the window; for a tube line that is exactly the old hump.
    hump_centre = low + 0.04 * (high - low)
    hump_width = 0.06 * (high - low)
    noiseless = (
        _DEMO_PEAK_COUNTS * ideal.intensity_grid
        + _DEMO_BACKGROUND_COUNTS
        + 400.0 * np.exp(-0.5 * ((angles - hump_centre) / hump_width) ** 2)
    )
    generator = np.random.default_rng(int(request["demonstration_seed"]))
    return (
        MeasuredPowderPattern(
            name="demonstration scan (synthetic)",
            two_theta_deg=angles,
            intensity=generator.poisson(noiseless).astype(float),
            radiation=radiation,
            synthetic=True,
        ),
        True,
    )


#: The copper K-alpha1 wavelength the laboratory demonstration range is stated for.
_DEMO_REFERENCE_WAVELENGTH = 1.5406


def _demonstration_range_deg(
    request: Mapping[str, Any], radiation: RadiationSpec
) -> tuple[float, float]:
    """The 2theta window of a demonstration scan: fixed for a tube, scaled otherwise.

    A monochromatic (synchrotron) beam at a short wavelength puts every
    reflection at low angle; scanning 30-130 degrees there would record only
    high-index lines. The window is therefore the one covering the same
    spacings as 30-130 degrees of Cu K-alpha1, ``sin(theta) ~ lambda``, capped
    at 160 degrees. The tube lines keep the fixed window, so their demonstration
    scans are unchanged.
    """

    if str(request.get("radiation")) != MONOCHROMATIC:
        return 30.0, 130.0
    ratio = radiation.wavelength_angstrom / _DEMO_REFERENCE_WAVELENGTH
    ceiling = float(np.sin(np.deg2rad(80.0)))
    low = 2.0 * np.rad2deg(np.arcsin(min(np.sin(np.deg2rad(15.0)) * ratio, ceiling)))
    high = 2.0 * np.rad2deg(np.arcsin(min(np.sin(np.deg2rad(65.0)) * ratio, ceiling)))
    if high - low < 10.0:
        low = max(5.0, high - 60.0)
    return float(low), float(high)


def _demonstration_notes(phase_a: float) -> tuple[str, ...]:
    """Return the notes every result built on a generated scan must carry."""

    return (
        "This scan was generated, not measured. It is a synthetic profile of the selected phase "
        f"with the cell dilated by {_DEMO_LATTICE_SCALE:g} (a = "
        f"{phase_a * _DEMO_LATTICE_SCALE:.5f} \u00c5 against a tabulated "
        f"{phase_a:.5f} \u00c5), a {_DEMO_ZERO_SHIFT_DEG:g}\u00b0 detector zero error, a "
        f"{_DEMO_FWHM_DEG:g}\u00b0 peak width and a curved background, then Poisson counting "
        "noise.",
        "Because those departures are known, the numbers below can be checked rather than "
        "believed. That is what the demonstration scan is for; switch the scan source to a "
        "pasted scan to analyse real data.",
    )


def _decimate(count: int) -> np.ndarray:
    """Return row indices for a table that stays readable on a long scan."""

    if count <= _MAX_PROFILE_ROWS:
        return np.arange(count)
    return np.unique(np.linspace(0, count - 1, _MAX_PROFILE_ROWS).round().astype(int))
