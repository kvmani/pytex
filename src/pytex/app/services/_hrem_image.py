"""One simulated HRTEM image.

Registers ``tem.simulate_hrem``. Private part of :mod:`pytex.app.services.tem_hrem`,
which imports it.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from pytex.adapters.abtem import is_abtem_available, simulate_hrem
from pytex.app.errors import InvalidInputError
from pytex.app.phases import phase_from_request
from pytex.app.rasters import (
    tiff_raster,
)
from pytex.app.registry import (
    REGISTRY,
    DocumentationLink,
)
from pytex.app.results import AppResult, Column, ResultTable
from pytex.app.services._hrem_multislice import (
    _ENGINE_LABELS,
    _MULTISLICE_PARAMETERS,
    _SIMULATE_PARAMETERS,
    _STRUCTURE_FILE_PARAMETER,
    _engine_note,
    _multislice_rows,
    _run_multislice,
    _sampling_note,
)
from pytex.app.services._hrem_specimen import (
    _aberrations_from_request,
    _mode_warnings,
    _residual_rows,
    _specimen_from_request,
)
from pytex.app.services.tem_figures import (
    hrem_spectrum_figure,
)
from pytex.diffraction.hrem import (
    DoubleCorrectionMode,
)
from pytex.diffraction.multislice import (
    HREMEngine,
    MultisliceExitWave,
    TemporalCoherence,
    multislice_summary,
)


@REGISTRY.operation(
    "tem.simulate_hrem",
    title="HRTEM simulation",
    summary="Simulate high-resolution TEM phase-contrast micrographs and Thon-ring power spectra.",
    help_text=(
        "Simulate high-resolution transmission electron microscopy micrographs using multislice "
        "potential slicing or pure-Python phase-object transmission. Supports double-corrected "
        "electron optics, spherical and chromatic aberration damping, and specimen models "
        "including oriented crystal slabs, atomic vacancies, dislocation cores, "
        "and amorphous films."
    ),
    panel="tem_hrem",
    documentation=DocumentationLink("HRTEM multislice and CTF", "theory/hrem_multislice_and_ctf"),
    returns=(
        "Micrograph intensity array, base64 PNG preview, Thon rings FFT power spectrum, "
        "contrast metrics, and explainable optics report."
    ),
    parameters=(
        *_SIMULATE_PARAMETERS,
        *_MULTISLICE_PARAMETERS,
        _STRUCTURE_FILE_PARAMETER,
    ),
)
def _simulate_hrem(request: dict[str, Any]) -> dict[str, Any]:
    _phase_spec, phase = phase_from_request(request["phase"])
    voltage = float(request.get("beam_energy_kev", 200.0))
    mode_str = str(request.get("mode", "double_corrected"))
    defocus = float(request.get("defocus_angstrom", -30.0))
    cs_um = float(request.get("cs_um", 0.0))
    sampling = float(request.get("sampling_angstrom", 0.1))

    snap, specimen = _specimen_from_request(request, phase)
    imported = specimen["sample_type"] == "imported"
    slab_thickness = float(specimen["slab_thickness_angstrom"])
    repeats = specimen["unit_cell_repeats"]

    mode = DoubleCorrectionMode(mode_str)
    aberr = _aberrations_from_request(request, voltage, defocus, cs_um, mode)

    engine = HREMEngine(str(request.get("engine", "multislice")))
    coherence = TemporalCoherence(str(request.get("temporal_coherence", "quasi_coherent")))
    exit_wave: MultisliceExitWave | None = None
    if engine is HREMEngine.MULTISLICE:
        exit_wave = _run_multislice(snap, voltage, request)
        result = exit_wave.hrem_result(aberr, temporal_coherence=coherence)
    elif engine is HREMEngine.ABTEM:
        if not is_abtem_available():
            raise InvalidInputError(
                "abTEM is not installed on this server.",
                field="engine",
                hint="Choose the PyTex multislice, which implements the same algorithm.",
            )
        result = simulate_hrem(
            snap,
            aberr,
            sampling_angstrom=sampling,
            slice_thickness_angstrom=float(request.get("slice_thickness_angstrom", 1.5)),
            engine=HREMEngine.ABTEM,
        )
    else:
        result = simulate_hrem(
            snap, aberr, sampling_angstrom=sampling, engine=HREMEngine.PHASE_OBJECT
        )

    table = ResultTable(
        columns=(
            Column("metric", "Metric", help_text="Physical or contrast diagnostic parameter"),
            Column("value", "Value", help_text="Measured numerical value"),
            Column("units", "Units", help_text="Dimensional units of the quantity"),
        ),
        rows=(
            {
                "metric": "Relativistic wavelength",
                "value": f"{aberr.wavelength_angstrom:.5f}",
                "units": "Å",
            },
            {"metric": "Accelerating voltage", "value": f"{aberr.energy_kev:.1f}", "units": "kV"},
            {
                "metric": "Objective lens defocus",
                "value": f"{aberr.defocus_angstrom:.1f}",
                "units": "Å",
            },
            {"metric": "Spherical aberration Cs", "value": f"{aberr.cs_um:.2f}", "units": "µm"},
            *_residual_rows(aberr),
            {
                "metric": "Specimen source",
                "value": (
                    specimen["structure_file"]["name"] if imported else str(specimen["sample_type"])
                ),
                "units": "",
            },
            {
                "metric": (
                    "Specimen thickness (atom-centre span along the beam)"
                    if imported
                    else "Specimen thickness along the beam"
                ),
                "value": f"{slab_thickness:.2f}",
                "units": "Å",
            },
            *(
                ()
                if repeats is None
                else (
                    {
                        "metric": (
                            "Unit-cell repeats along a × b × c"
                            if specimen["zone_axis_cell"] is None
                            else "Periodic-cell repeats across × across × along the beam"
                        ),
                        "value": " × ".join(str(value) for value in repeats),
                        "units": "",
                    },
                )
            ),
            {"metric": "Atoms in the specimen", "value": str(snap.natoms), "units": ""},
            {"metric": "Simulation engine", "value": _ENGINE_LABELS[engine.value], "units": ""},
            *_multislice_rows(exit_wave),
            {
                "metric": "First zero point resolution",
                "value": f"{result.point_resolution_angstrom:.3f}",
                "units": "Å",
            },
            {
                "metric": "Information limit (1/e²)",
                "value": f"{result.information_limit_angstrom:.3f}",
                "units": "Å",
            },
            {
                "metric": "Michelson contrast",
                "value": f"{result.michelson_contrast * 100.0:.1f}",
                "units": "%",
            },
            {
                "metric": "Weber contrast",
                "value": f"{result.weber_contrast * 100.0:.1f}",
                "units": "%",
            },
            {
                "metric": "Micrograph field of view",
                "value": f"{result.extent_angstrom[0]:.1f} × {result.extent_angstrom[1]:.1f}",
                "units": "Å",
            },
            {
                "metric": "Image grid dimensions",
                "value": f"{result.image.shape[1]} × {result.image.shape[0]}",
                "units": "px",
            },
        ),
        caption="High-resolution electron microscopy imaging and optical performance metrics",
    )

    engine_note = _engine_note(engine, exit_wave)

    mode_display_labels = {
        "uncorrected": "Uncorrected TEM",
        "cs_corrected": "Cs-corrected",
        "double_corrected": "Double-corrected",
        "ncsi": "Negative Cs Imaging",
    }
    mode_label = mode_display_labels.get(mode.value, mode.value)

    summary_text = (
        f"Simulated HRTEM micrograph for {snap.label} under {mode_label} electron optics at "
        f"{aberr.energy_kev:.1f} kV (wavelength λ = {aberr.wavelength_angstrom:.5f} Å). "
        f"With defocus Δf = {aberr.defocus_angstrom:.1f} Å and Cs = {aberr.cs_um:.2f} µm, "
        f"the point resolution is {result.point_resolution_angstrom:.2f} Å and the information "
        f"limit is {result.information_limit_angstrom:.2f} Å. The simulated image exhibits a "
        f"Michelson contrast of {result.michelson_contrast * 100.0:.1f}% across a field of view of "
        f"{result.extent_angstrom[0]:.1f} × {result.extent_angstrom[1]:.1f} Å."
    )
    if imported:
        summary_text += (
            f" The specimen is the {snap.natoms}-atom structure read from "
            f"{specimen['structure_file']['name']}, whose atom centres span "
            f"{slab_thickness:.1f} Å along the beam; the thickness control does not apply to it."
        )
    elif repeats is not None:
        summary_text += (
            f" The slab is {slab_thickness:.1f} Å thick along the beam "
            f"({' × '.join(str(value) for value in repeats)} "
            f"{'unit' if specimen['zone_axis_cell'] is None else 'periodic'} cells, "
            f"{snap.natoms} atoms), "
            f"the nearest whole number of repeats at or above the "
            f"{specimen['requested_thickness_angstrom']:.1f} Å requested."
        )
    else:
        summary_text += (
            f" The amorphous foil is {slab_thickness:.1f} Å thick ({snap.natoms} atoms)."
        )
    if aberr.has_azimuthal_aberrations:
        residual_written = ", ".join(
            f"{symbol} = {amplitude:.1f} Å at {angle:.1f}°"
            for _key, symbol, amplitude, angle in aberr.residual_aberration_terms()
        )
        summary_text += (
            f" Residual non-round aberrations {residual_written} entered the wave aberration, so "
            "the image is not resolved equally in every direction; the CTF view reports the "
            "azimuthal spread."
        )

    image_rows, image_columns = result.image.shape
    notes: list[str] = [engine_note, *_sampling_note(exit_wave)]
    if specimen["zone_axis_cell"]:
        notes.append(str(specimen["zone_axis_cell"]))
    inputs = dict(request)
    if imported:
        # The provenance of the file, not its text: a saved result names what was
        # read without carrying a second copy of a possibly large structure.
        inputs["structure_file"] = specimen["structure_file"]

    app_res = AppResult(
        title=f"HRTEM Simulation: {snap.label}",
        summary=summary_text,
        table=table,
        data={
            # One PNG pixel per simulation pixel, row 0 at the bottom, so zooming
            # in the viewer shows the real sampling rather than a resampling.
            "image_png": result.to_png_base64(native_resolution=True),
            "power_spectrum_png": result.to_power_spectrum_base64(native_resolution=True),
            # The computed numbers, not a colour map of them: what a user measures
            # or compares with an experimental image.
            "image_tiff": tiff_raster(
                result.image, name="micrograph", stem="pytex-hrtem-micrograph",
                quantity="intensity",
            ),
            "power_spectrum_tiff": tiff_raster(
                result.power_spectrum,
                name="power spectrum",
                stem="pytex-hrtem-power-spectrum",
                quantity="log10(1 + |FFT|²)",
            ),
            "image_shape_px": [int(image_rows), int(image_columns)],
            "nyquist_inv_angstrom": [
                0.5 * image_columns / float(result.extent_angstrom[0]),
                0.5 * image_rows / float(result.extent_angstrom[1]),
            ],
            "specimen_thickness_angstrom": slab_thickness,
            "requested_thickness_angstrom": float(specimen["requested_thickness_angstrom"]),
            "unit_cell_repeats": repeats,
            "structure_file": specimen["structure_file"],
            "michelson_contrast": result.michelson_contrast,
            "weber_contrast": result.weber_contrast,
            "point_resolution_angstrom": result.point_resolution_angstrom,
            "information_limit_angstrom": result.information_limit_angstrom,
            "pixel_size_angstrom": result.pixel_size_angstrom,
            "extent_angstrom": list(result.extent_angstrom),
            "natoms": snap.natoms,
            "sample_label": snap.label,
            "has_azimuthal_aberrations": aberr.has_azimuthal_aberrations,
            "residual_aberrations": [
                {
                    "key": key,
                    "symbol": symbol,
                    "amplitude_angstrom": amplitude,
                    "azimuth_deg": angle,
                }
                for key, symbol, amplitude, angle in aberr.residual_aberration_terms()
            ],
            "engine": engine.value,
            "multislice": None if exit_wave is None else multislice_summary(exit_wave),
            "description": result.describe()
            + ("" if exit_wave is None else " " + exit_wave.describe()),
        },
        inputs=inputs,
        notes=tuple(notes),
        citations=(
            "Kirkland (2010), Advanced Computing in Electron Microscopy, 2nd ed.",
            "Cowley & Moodie (1957), Acta Crystallogr. 10, 609-619.",
            "Madsen et al. (2021), abTEM: An open-source framework, ChemPhysChem 22, 1-13.",
        ),
    )
    app_res = replace(
        app_res,
        figures=(
            hrem_spectrum_figure(
                power_spectrum=np.asarray(result.power_spectrum, dtype=float),
                pixel_size_angstrom=float(result.pixel_size_angstrom),
                frequencies=np.asarray(result.ctf.spatial_frequencies_inv_angstrom, dtype=float),
                transfer=np.asarray(result.ctf.transfer_function, dtype=float),
                envelope=np.asarray(result.ctf.total_envelope, dtype=float),
                point_resolution=result.point_resolution_angstrom,
                information_limit=result.information_limit_angstrom,
            ),
        ),
    )
    return replace(
        app_res, warnings=(*app_res.warnings, *_mode_warnings(mode, cs_um))
    ).to_json()
