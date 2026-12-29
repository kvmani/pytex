"""A focal or thickness series of HRTEM images, with its downloads.

Registers ``tem.hrtem_series``. Private part of :mod:`pytex.app.services.tem_hrem`,
which imports it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np

from pytex.app.errors import InvalidInputError
from pytex.app.phases import phase_from_request
from pytex.app.rasters import (
    PNG_TYPE,
    ZIP_TYPE,
    float_tiff_bytes,
    gray_png_bytes,
    montage,
    raster,
    rgb_png_bytes,
    zip_bytes,
)
from pytex.app.registry import (
    REGISTRY,
    DocumentationLink,
    IntegerParameter,
    NumberParameter,
    Parameter,
)
from pytex.app.results import AppResult, Column, ResultTable
from pytex.app.services._hrem_multislice import (
    _MULTISLICE_PARAMETERS,
    _SIMULATE_PARAMETERS,
    _STRUCTURE_FILE_PARAMETER,
    _engine_note,
    _run_multislice,
    _sampling_note,
)
from pytex.app.services._hrem_specimen import (
    _aberrations_from_request,
    _mode_warnings,
    _specimen_from_request,
)
from pytex.app.services.calculator import plane_label
from pytex.app.services.tem_figures import (
    beam_thickness_figure,
    focal_contrast_figure,
    hrtem_tableau_figure,
)
from pytex.diffraction.hrem import (
    DoubleCorrectionMode,
    _array_png_data_url,
)
from pytex.diffraction.multislice import (
    HREMEngine,
    MultisliceExitWave,
    TemporalCoherence,
    multislice_summary,
)

#: A series is refused beyond this many defoci or this many images in all.
MAX_SERIES_DEFOCI = 25


MAX_SERIES_IMAGES = 96


#: Depths at which the beam intensities are sampled for the thickness plot.
_BEAM_CURVE_DEPTHS = 48


_SERIES_PARAMETERS: tuple[Parameter, ...] = (
    NumberParameter(
        name="defocus_start_angstrom",
        label="Defocus from",
        default=-150.0,
        minimum=-5000.0,
        maximum=5000.0,
        units="Å",
        row="focal_range",
        field_width="short",
        help_text="First defocus of the series; negative is underfocus.",
    ),
    NumberParameter(
        name="defocus_stop_angstrom",
        label="Defocus to",
        default=150.0,
        minimum=-5000.0,
        maximum=5000.0,
        units="Å",
        row="focal_range",
        field_width="short",
        help_text="Last defocus of the series, at or above the first.",
    ),
    NumberParameter(
        name="defocus_step_angstrom",
        label="Defocus step",
        default=50.0,
        minimum=1.0,
        maximum=2000.0,
        units="Å",
        row="focal_range",
        field_width="short",
        help_text=f"Spacing of the defoci; at most {MAX_SERIES_DEFOCI} images per thickness.",
    ),
    IntegerParameter(
        name="thickness_steps",
        label="Thickness rows",
        default=3,
        minimum=1,
        maximum=8,
        field_width="tiny",
        help_text=(
            "Number of thicknesses in the tableau, evenly spaced up to the specimen thickness. "
            "One gives a single focal series at the full thickness."
        ),
    ),
)


def _beam_curves(
    exit_wave: MultisliceExitWave,
    specimen: Mapping[str, Any],
    spec: Any,
) -> tuple[list[dict[str, Any]], list[tuple[str, list[float]]]]:
    """The transmitted beam and the four strongest diffracted beams against thickness.

    Only a crystal in a periodic zone-axis box has Bragg beams on the grid, at
    Fourier indices that are multiples of the lateral repeats. Each is labelled
    by its Miller indices, recovered through the box's rotation.
    """

    cell = specimen.get("_zone_axis_cell")
    repeats = specimen.get("unit_cell_repeats")
    if cell is None or repeats is None:
        return [], []
    m1, m2 = int(repeats[0]), int(repeats[1])
    ny, nx = exit_wave.grid.shape
    spectra = np.fft.fft2(exit_wave.waves, norm="forward")
    intensity = np.mean(np.abs(spectra) ** 2, axis=0)  # (depths, ny, nx)
    rows = np.arange(0, ny, m2)
    cols = np.arange(0, nx, m1)
    lattice = intensity[:, rows][:, :, cols]
    strongest = np.max(lattice, axis=0)
    strongest[0, 0] = -1.0
    picks = [(0, 0)] + [
        tuple(int(v) for v in np.unravel_index(int(i), strongest.shape))
        for i in np.argsort(strongest, axis=None)[::-1][:4]
    ]
    t1, t2, _ = cell.lengths_angstrom
    basis = spec.to_phase().lattice.direct_basis()
    direct = np.vstack([basis.vector(0), basis.vector(1), basis.vector(2)])
    beams: list[dict[str, Any]] = []
    curves: list[tuple[str, list[float]]] = []
    for r, c in picks:
        i = c if c <= len(cols) // 2 else c - len(cols)
        j = r if r <= len(rows) // 2 else r - len(rows)
        g_box = np.array([i / t1, j / t2, 0.0])
        hkl = np.rint(direct @ (cell.rotation.T @ g_box)).astype(int)
        plain = plane_label(hkl, spec=spec, style="plain")
        values = [float(v) for v in lattice[:, r, c]]
        beams.append({"label": plain, "intensity": values})
        curves.append((plane_label(hkl, spec=spec, style="mathtext"), values))
    return beams, curves


@REGISTRY.operation(
    "tem.hrtem_series",
    title="HRTEM focal and thickness series",
    summary=(
        "A focal series, or a defocus-thickness tableau, of HRTEM images from one multislice "
        "run, with the beam intensities against thickness."
    ),
    help_text=(
        "Propagate the wave once through the specimen with the PyTex multislice, keep the exit "
        "wave at several thicknesses, and image each through the objective lens at every "
        "defocus of the series. The exit wave does not depend on the lens, so a focal series "
        "costs one multislice run. One thickness row gives a focal series; several give the "
        "defocus-thickness tableau used to match experimental images."
    ),
    panel="tem_hrem",
    documentation=DocumentationLink("Multislice HRTEM", "algorithms/multislice_hrtem"),
    returns=(
        "Images per thickness and defocus as PNGs, their RMS contrast, the beam intensities "
        "against thickness for a crystal, and the multislice diagnostics."
    ),
    parameters=(
        *(
            parameter
            for parameter in _SIMULATE_PARAMETERS
            if parameter.name not in {"defocus_angstrom"}
        ),
        # A series always runs the PyTex multislice, so the engine choice is
        # absent and the scattering factors no longer share its row.
        *(
            replace(parameter, row=None) if parameter.name == "parametrization" else parameter
            for parameter in _MULTISLICE_PARAMETERS
            if parameter.name != "engine"
        ),
        *_SERIES_PARAMETERS,
        _STRUCTURE_FILE_PARAMETER,
    ),
)
def _hrtem_series(request: dict[str, Any]) -> dict[str, Any]:
    spec, phase = phase_from_request(request["phase"])
    voltage = float(request.get("beam_energy_kev", 200.0))
    mode = DoubleCorrectionMode(str(request.get("mode", "double_corrected")))
    cs_um = float(request.get("cs_um", 0.0))
    start = float(request.get("defocus_start_angstrom", -150.0))
    stop = float(request.get("defocus_stop_angstrom", 150.0))
    step = float(request.get("defocus_step_angstrom", 50.0))
    if stop < start:
        raise InvalidInputError(
            "The last defocus is below the first.",
            field="defocus_stop_angstrom",
            hint="Give the series from its most negative (underfocus) value upwards.",
        )
    defoci = np.arange(start, stop + 0.5 * step, step)
    if defoci.size > MAX_SERIES_DEFOCI:
        raise InvalidInputError(
            f"The series asks for {defoci.size} defoci, more than {MAX_SERIES_DEFOCI}.",
            field="defocus_step_angstrom",
            hint="Increase the step or narrow the range.",
        )
    rows = int(request.get("thickness_steps", 3))
    if rows * defoci.size > MAX_SERIES_IMAGES:
        raise InvalidInputError(
            f"{rows} thicknesses by {defoci.size} defoci is more than {MAX_SERIES_IMAGES} images.",
            field="thickness_steps",
            hint="Use fewer thickness rows or fewer defoci.",
        )

    snap, specimen = _specimen_from_request(request, phase)
    aberr = _aberrations_from_request(request, voltage, 0.0, cs_um, mode)
    coherence = TemporalCoherence(str(request.get("temporal_coherence", "quasi_coherent")))
    depth = float(snap.cell[2, 2])
    tableau_depths = depth * np.arange(1, rows + 1) / rows
    curve_depths = depth * np.arange(1, _BEAM_CURVE_DEPTHS + 1) / _BEAM_CURVE_DEPTHS
    exit_wave = _run_multislice(
        snap, voltage, request, exit_depths_angstrom=np.concatenate([tableau_depths, curve_depths])
    )
    indices = sorted({exit_wave.depth_index(float(t)) for t in tableau_depths})
    thicknesses = [float(exit_wave.depths_angstrom[i]) for i in indices]
    series = [
        exit_wave.focal_series(aberr, defoci, depth_index=i, temporal_coherence=coherence)
        for i in indices
    ]
    images = np.stack([s.images for s in series])
    contrasts = np.array([s.contrasts for s in series])
    beams, curves = _beam_curves(exit_wave, specimen, spec)

    tiles = [
        {
            "thickness_angstrom": thicknesses[i],
            "defocus_angstrom": float(defoci[j]),
            "contrast": float(contrasts[i, j]),
            "png": _array_png_data_url(images[i, j], "gray"),
        }
        for i in range(len(thicknesses))
        for j in range(defoci.size)
    ]
    best = np.unravel_index(int(np.argmax(contrasts)), contrasts.shape)
    kind = "Focal series" if len(thicknesses) == 1 else "Defocus-thickness tableau"
    summary = (
        f"{kind} of {snap.label}: {len(thicknesses)} thickness"
        f"{'es' if len(thicknesses) != 1 else ''} "
        f"({', '.join(f'{t:.1f}' for t in thicknesses)} Å) by {defoci.size} defoci from "
        f"{defoci[0]:.0f} to {defoci[-1]:.0f} Å at {aberr.energy_kev:.0f} kV "
        f"(Cs = {aberr.cs_um:.1f} µm), all from one multislice run of {exit_wave.num_slices} "
        f"slices. The strongest RMS contrast, {contrasts[best] * 100:.1f} %, is at "
        f"t = {thicknesses[best[0]]:.1f} Å and Δf = {defoci[best[1]]:.0f} Å."
    )
    table = ResultTable(
        columns=(
            Column("thickness", "Thickness", units="Å", help_text="Exit-surface depth"),
            Column("defocus", "Defocus", units="Å", help_text="Objective defocus"),
            Column("contrast", "RMS contrast", units="%", help_text="Standard deviation / mean"),
            Column("mean", "Mean intensity", help_text="Mean of the image"),
        ),
        rows=tuple(
            {
                "thickness": f"{thicknesses[i]:.1f}",
                "defocus": f"{defoci[j]:.0f}",
                "contrast": f"{contrasts[i, j] * 100:.2f}",
                "mean": f"{float(np.mean(images[i, j])):.4f}",
            }
            for i in range(len(thicknesses))
            for j in range(defoci.size)
        ),
        caption="Every image of the series and its contrast",
    )
    figures = [
        hrtem_tableau_figure(
            images=images,
            defoci_angstrom=[float(d) for d in defoci],
            thicknesses_angstrom=thicknesses,
            extent_angstrom=exit_wave.grid.extent_angstrom,
        ),
        focal_contrast_figure(
            defoci_angstrom=[float(d) for d in defoci],
            thicknesses_angstrom=thicknesses,
            contrasts=contrasts,
        ),
    ]
    if curves:
        figures.append(
            beam_thickness_figure(
                thickness_angstrom=[float(t) for t in exit_wave.depths_angstrom],
                beams=curves,
            )
        )
    notes = [
        _engine_note(HREMEngine.MULTISLICE, exit_wave),
        (
            "Every image shares one exit wave, so the series differs only through the objective "
            "lens; each tile is scaled to its own grey range."
        ),
        *_sampling_note(exit_wave),
    ]
    if specimen.get("zone_axis_cell"):
        notes.append(str(specimen["zone_axis_cell"]))
    ny, nx = exit_wave.grid.shape
    app_res = AppResult(
        title=f"HRTEM {kind.lower()}: {snap.label}",
        summary=summary,
        table=table,
        data={
            "tiles": tiles,
            "defoci_angstrom": [float(d) for d in defoci],
            "thicknesses_angstrom": thicknesses,
            "contrasts": contrasts.tolist(),
            "extent_angstrom": list(exit_wave.grid.extent_angstrom),
            "image_shape_px": [int(ny), int(nx)],
            "pixel_size_angstrom": float(exit_wave.grid.sampling_angstrom[0]),
            "beam_thickness_angstrom": [float(t) for t in exit_wave.depths_angstrom],
            "beams": beams,
            "multislice": multislice_summary(exit_wave),
            "downloads": _series_downloads(
                images, thicknesses, defoci, contrasts, exit_wave, snap.label
            ),
            "unit_cell_repeats": specimen["unit_cell_repeats"],
            "natoms": snap.natoms,
            "sample_label": snap.label,
            "description": exit_wave.describe() + " " + series[-1].describe(),
        },
        inputs=_inputs_for_report(request, specimen),
        notes=tuple(notes),
        citations=(
            "Cowley & Moodie (1957), Acta Crystallogr. 10, 609-619.",
            "Kirkland (2010), Advanced Computing in Electron Microscopy, 2nd ed.",
            "Madsen & Susi (2021), The abTEM code, Open Research Europe 1, 24.",
            "Coene et al. (1992), Phys. Rev. Lett. 69, 3743-3746.",
            "O'Keefe & Kilaas (1988), Scanning Microscopy Suppl. 2, 225-244.",
        ),
    )
    return replace(
        app_res,
        figures=tuple(figures),
        warnings=(*app_res.warnings, *_mode_warnings(mode, cs_um)),
    ).to_json()


def _series_downloads(
    images: np.ndarray,
    thicknesses: list[float],
    defoci: np.ndarray,
    contrasts: np.ndarray,
    exit_wave: MultisliceExitWave,
    label: str,
) -> list[dict[str, Any]]:
    """The tableau at native pixels, and every image of it as PNG and 32-bit TIFF.

    The ZIP names each image by its thickness and defocus, and carries an index
    (`series.csv`) and a README stating orientation, pixel size and units, so the
    archive can be read without the workbench.
    """

    rows, columns, ny, nx = images.shape
    tableau = rgb_png_bytes(montage(images), top_down=True)
    files: dict[str, bytes] = {"tableau.png": tableau}
    index = ["row,column,thickness_angstrom,defocus_angstrom,rms_contrast,mean_intensity,file"]
    for i in range(rows):
        for j in range(columns):
            stem = f"t{thicknesses[i]:.1f}A_df{defoci[j]:+.0f}A"
            files[f"{stem}.png"] = gray_png_bytes(images[i, j])
            files[f"{stem}.tif"] = float_tiff_bytes(images[i, j])
            index.append(
                f"{i + 1},{j + 1},{thicknesses[i]:.4f},{defoci[j]:.4f},"
                f"{contrasts[i, j]:.6f},{float(np.mean(images[i, j])):.6f},{stem}.tif"
            )
    files["series.csv"] = ("\n".join(index) + "\n").encode("utf-8")
    dx, dy = exit_wave.grid.sampling_angstrom
    files["README.txt"] = (
        f"HRTEM series of {label}, simulated by PyTex multislice.\n\n"
        f"Images: {nx} x {ny} px, pixel {dx:.5f} x {dy:.5f} Angstrom, field "
        f"{exit_wave.grid.extent_angstrom[0]:.3f} x {exit_wave.grid.extent_angstrom[1]:.3f} "
        "Angstrom.\n"
        "Orientation: the first image row is the top of the specimen (largest y); x increases "
        "to the right.\n"
        "*.tif: 32-bit float image intensity as computed (incident beam intensity = 1).\n"
        "*.png: 8-bit grey, each image scaled to its own range, as the workbench draws it.\n"
        "tableau.png: every image at its native pixels, thickness increasing downwards and "
        "defocus to the right (negative defocus is underfocus).\n"
        "series.csv: thickness, defocus, RMS contrast and mean intensity of every image.\n\n"
        f"{exit_wave.describe()}\n"
    ).encode()
    montage_height = rows * ny + (rows - 1) * 4
    montage_width = columns * nx + (columns - 1) * 4
    return [
        raster(
            f"Download PNG (tableau at native pixels, {montage_width} × {montage_height} px)",
            tableau,
            PNG_TYPE,
            f"pytex-hrtem-tableau-{montage_width}x{montage_height}px.png",
            (montage_height, montage_width),
        ),
        raster(
            f"Download ZIP (all {rows * columns} images as PNG and 32-bit TIFF, {nx} × {ny} px "
            "each)",
            zip_bytes(files),
            ZIP_TYPE,
            f"pytex-hrtem-series-{rows}x{columns}-images.zip",
            (ny, nx),
        ),
    ]


def _inputs_for_report(request: Mapping[str, Any], specimen: Mapping[str, Any]) -> dict[str, Any]:
    inputs = dict(request)
    if specimen["sample_type"] == "imported":
        # The provenance of the file, not its text: a saved result names what was
        # read without carrying a second copy of a possibly large structure.
        inputs["structure_file"] = specimen["structure_file"]
    return inputs
