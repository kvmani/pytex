"""The HRTEM parameters and the multislice engines behind them.

Private part of :mod:`pytex.app.services.tem_hrem`, which imports it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from pytex.app.errors import InvalidInputError
from pytex.app.registry import (
    ChoiceParameter,
    IndicesParameter,
    IntegerParameter,
    NumberParameter,
    ObjectParameter,
    Parameter,
)
from pytex.app.services.calculator import phase_parameter
from pytex.diffraction.hrem import (
    AtomicSnapshot,
)
from pytex.diffraction.multislice import (
    HREMEngine,
    MultisliceExitWave,
    MultisliceGrid,
    PotentialParametrization,
    multislice,
)

_SIMULATE_PARAMETERS: tuple[Parameter, ...] = (
    phase_parameter(
        builtin="si_diamond",
        help_text="Crystal structure for oriented crystalline slabs or defect lattices.",
    ),
    ChoiceParameter(
        name="sample_type",
        label="Sample morphology",
        options=(
            (
                "crystalline",
                "Perfect Crystal",
                "Ideal periodic crystal slab oriented along zone axis",
            ),
            ("vacancy", "Point Defect Vacancy", "Crystal slab containing atomic vacancies"),
            (
                "dislocation",
                "Edge Dislocation Core",
                "Crystal slab with Volterra displacement field",
            ),
            (
                "amorphous",
                "Amorphous Carbon Foil",
                "Dense random packing for Thon rings and envelope calibration",
            ),
            (
                "imported",
                "Imported structure (.xyz)",
                "Atomic coordinates from a simulation, opened as an .xyz file in the rail",
            ),
        ),
        default="crystalline",
        row="specimen",
        field_width="medium",
        help_text=(
            "Specimen microstructure morphology. Choose the imported structure to simulate "
            "atomic coordinates from a molecular-dynamics, DFT or structure-building code, "
            "opened as an .xyz file; the crystal phase then serves only the other specimen "
            "types."
        ),
    ),
    IndicesParameter(
        name="zone_axis",
        label="Zone axis [uvw]",
        default=[0, 0, 1],
        row="specimen",
        help_text="Incident electron beam direction in direct crystal basis.",
    ),
    IntegerParameter(
        name="supercell_xy",
        label="Supercell size",
        default=2,
        minimum=1,
        maximum=10,
        row="specimen_size",
        field_width="tiny",
        help_text="Number of unit-cell repeats along transverse x and y directions.",
    ),
    NumberParameter(
        name="thickness_angstrom",
        label="Specimen thickness",
        default=10.0,
        minimum=2.0,
        maximum=500.0,
        units="Å",
        symbol="foil_thickness",
        row="specimen_size",
        field_width="short",
        help_text=(
            "Thickness of the specimen along the beam. A crystal slab is built from whole "
            "unit-cell repeats along the lattice vector closest to the beam, so the "
            "thickness simulated is the nearest whole number of repeats at or above this "
            "value, and the result reports it. For the amorphous foil it is the foil depth. "
            "An imported structure keeps the thickness of its own coordinates. In the "
            "multislice engine a thicker specimen propagates the wave through more slices; "
            "the pure-Python phase-object fallback projects every atom into one plane, so "
            "there thickness only strengthens the projected potential."
        ),
    ),
    NumberParameter(
        name="beam_energy_kev",
        label="Accelerating voltage",
        default=200.0,
        minimum=20.0,
        maximum=1000.0,
        units="kV",
        row="optics_primary",
        field_width="short",
        help_text="Accelerating potential defining relativistic electron wavelength.",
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
        help_text="Aberration correction regime.",
    ),
    NumberParameter(
        name="defocus_angstrom",
        label="Objective lens defocus",
        default=-30.0,
        units="Å",
        symbol="defocus",
        row="aberrations",
        field_width="short",
        help_text="Objective lens defocus in Angstrom (underfocus is negative).",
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
        default=0.0,
        minimum=0.0,
        maximum=100.0,
        units="mrad",
        symbol="semiangle_cutoff",
        row="coherence",
        field_width="short",
        help_text=(
            "Objective aperture cutoff semi-angle in mrad. Zero means no aperture is "
            "inserted and transfer is limited by coherence alone."
        ),
    ),
    NumberParameter(
        name="sampling_angstrom",
        label="Pixel sampling pitch",
        default=0.1,
        minimum=0.02,
        maximum=0.5,
        units="Å/px",
        row="sampling",
        field_width="short",
        help_text=(
            "Real-space pixel pitch. The multislice band limit is a third of its inverse, so "
            "0.2 Å represents scattering to about 40 mrad at 200 kV and 0.05 Å to about 170 mrad; "
            "a strongly scattering specimen needs the finer pitch."
        ),
    ),
)


_STRUCTURE_FILE_PARAMETER = ObjectParameter(
    name="structure_file",
    label="Structure file",
    help_text=(
        "An atomic structure written by a simulation, as .xyz or extended .xyz. Each "
        "atom line is an element symbol and Cartesian x, y, z in ångströms, with the "
        "beam along +z. An extended-XYZ comment line may carry "
        "`Lattice=\"ax ay az bx by bz cx cy cz\"`, which sets an orthogonal periodic box, "
        "and `Properties=species:S:1:pos:R:3:...`, which locates the columns. Without a "
        "lattice a box is fitted around the atoms with a 1 Å margin. Opened through "
        "**Open a structure file** in the workbench rail; used when the sample morphology "
        "is the imported structure."
    ),
    required=False,
)


#: A workbench multislice is refused beyond this many lateral grid points ...
MAX_WORKBENCH_GRID_POINTS = 1024 * 1024


#: ... and beyond this much work, counted as grid points x slices x frozen-phonon
#: configurations: about a minute of FFTs, after which a request is better run
#: from Python than from a browser tab waiting on it.
MAX_WORKBENCH_WORK = 400_000_000


_ENGINE_LABELS = {
    "multislice": "PyTex multislice",
    "phase_object": "single phase object",
    "abtem": "abTEM multislice",
}


#: The multislice controls shared by the micrograph and the series operations.
#: `slice_thickness_angstrom` follows `sampling_angstrom` so the two share a row.
_MULTISLICE_PARAMETERS: tuple[Parameter, ...] = (
    NumberParameter(
        name="slice_thickness_angstrom",
        label="Slice thickness",
        default=1.5,
        minimum=0.2,
        maximum=10.0,
        units="Å",
        symbol="slice_thickness",
        row="sampling",
        field_width="short",
        help_text=(
            "Thickness Δz of each multislice slice along the beam. The splitting error grows "
            "with it, so 1-2 Å is usual; a value that divides the crystal period along the beam "
            "makes every period's slices identical, and they are then built only once."
        ),
    ),
    ChoiceParameter(
        name="engine",
        label="Simulation engine",
        options=(
            (
                "multislice",
                "PyTex multislice",
                "abTEM's algorithm in PyTex: dynamical scattering through every slice",
            ),
            (
                "phase_object",
                "Single phase object",
                "Every atom projected into one plane; valid only for a very thin, weak specimen",
            ),
            ("abtem", "abTEM", "abTEM itself, when it is installed on this server"),
        ),
        default="multislice",
        row="engine",
        field_width="medium",
        help_text=(
            "How the exit wave is computed. The PyTex multislice propagates the wave through the "
            "specimen slice by slice, so thickness, channelling and dynamical scattering are all "
            "present; the phase object projects the whole specimen into one plane."
        ),
    ),
    ChoiceParameter(
        name="parametrization",
        label="Scattering factors",
        options=(
            ("lobato", "Lobato & Van Dyck", "Lobato & Van Dyck (2014), abTEM's default"),
            ("kirkland", "Kirkland", "Kirkland (2010), Appendix C"),
            ("mott_bethe", "Mott-Bethe", "PyTex's X-ray table through the Mott-Bethe relation"),
        ),
        default="lobato",
        row="engine",
        field_width="medium",
        help_text=(
            "The independent-atom electron scattering factor the projected potential is built "
            "from. The three agree within a few percent; Mott-Bethe is the one the Bloch-wave "
            "(CBED) solver uses."
        ),
    ),
    ChoiceParameter(
        name="temporal_coherence",
        label="Focal spread treatment",
        options=(
            (
                "quasi_coherent",
                "Frank envelope",
                "Damp the wave transfer by Frank's envelope: exact for linear image terms only",
            ),
            (
                "focal_integration",
                "Focal integration",
                "Average images over the defocus spread: exact, slower",
            ),
        ),
        default="quasi_coherent",
        advanced=True,
        field_width="medium",
        help_text=(
            "The focal spread can damp the transferred wave (Frank's envelope, fast, exact for a "
            "weak object) or be integrated exactly as an average of images over defocus, which "
            "keeps the non-linear interference of equivalent beams that the envelope suppresses."
        ),
    ),
    NumberParameter(
        name="tilt_x_mrad",
        label="Beam tilt along x",
        default=0.0,
        minimum=-50.0,
        maximum=50.0,
        units="mrad",
        row="tilt",
        advanced=True,
        field_width="short",
        help_text="Tilt of the incident beam from the zone axis towards +x, in mrad.",
    ),
    NumberParameter(
        name="tilt_y_mrad",
        label="Beam tilt along y",
        default=0.0,
        minimum=-50.0,
        maximum=50.0,
        units="mrad",
        row="tilt",
        advanced=True,
        field_width="short",
        help_text="Tilt of the incident beam from the zone axis towards +y, in mrad.",
    ),
    IntegerParameter(
        name="frozen_phonons",
        label="Frozen-phonon configurations",
        default=1,
        minimum=1,
        maximum=32,
        row="phonons",
        advanced=True,
        field_width="tiny",
        help_text=(
            "Number of thermally displaced configurations whose images are averaged. One means "
            "a static lattice; eight or more give thermal diffuse scattering."
        ),
    ),
    NumberParameter(
        name="thermal_rms_angstrom",
        label="Thermal RMS displacement",
        default=0.08,
        minimum=0.0,
        maximum=0.3,
        units="Å",
        symbol="thermal_displacement",
        row="phonons",
        advanced=True,
        field_width="short",
        help_text=(
            "One-axis RMS displacement of every atom in the frozen-phonon ensemble, "
            "sqrt(B / 8π²); about 0.076 Å for silicon at room temperature."
        ),
    ),
)


def _multislice_options(request: Mapping[str, Any]) -> dict[str, Any]:
    configurations = int(request.get("frozen_phonons", 1))
    rms = float(request.get("thermal_rms_angstrom", 0.08))
    thermal = configurations > 1 and rms > 0.0
    return {
        "parametrization": PotentialParametrization(str(request.get("parametrization", "lobato"))),
        "tilt_mrad": (
            float(request.get("tilt_x_mrad", 0.0)),
            float(request.get("tilt_y_mrad", 0.0)),
        ),
        "frozen_phonon_sigma_angstrom": rms if thermal else None,
        "frozen_phonon_configurations": configurations if thermal else 1,
        "seed": 0,
    }


def _run_multislice(
    snapshot: AtomicSnapshot,
    energy_kev: float,
    request: Mapping[str, Any],
    exit_depths_angstrom: Any = None,
) -> MultisliceExitWave:
    """Run the PyTex multislice for a workbench request, refusing what would not finish."""

    sampling = float(request.get("sampling_angstrom", 0.1))
    slice_thickness = float(request.get("slice_thickness_angstrom", 1.5))
    options = _multislice_options(request)
    grid = MultisliceGrid.from_sampling(
        (float(snapshot.cell[0, 0]), float(snapshot.cell[1, 1])), sampling
    )
    ny, nx = grid.shape
    if ny * nx > MAX_WORKBENCH_GRID_POINTS:
        raise InvalidInputError(
            f"A {nx} × {ny} grid is more than the workbench computes.",
            field="sampling_angstrom",
            hint="Coarsen the sampling or reduce the supercell size.",
        )
    slices = math.ceil(float(snapshot.cell[2, 2]) / slice_thickness)
    work = ny * nx * slices * int(options["frozen_phonon_configurations"])
    if work > MAX_WORKBENCH_WORK:
        raise InvalidInputError(
            f"{slices} slices on a {nx} × {ny} grid"
            + (
                f" for {options['frozen_phonon_configurations']} configurations"
                if options["frozen_phonon_configurations"] > 1
                else ""
            )
            + " is more than the workbench computes.",
            field="slice_thickness_angstrom",
            hint=(
                "Use thicker slices, fewer frozen-phonon configurations, a coarser sampling, "
                "a smaller supercell or a thinner specimen."
            ),
        )
    try:
        return multislice(
            snapshot,
            energy_kev,
            grid=grid,
            slice_thickness_angstrom=slice_thickness,
            exit_depths_angstrom=exit_depths_angstrom,
            **options,
        )
    except ValueError as error:
        raise InvalidInputError(
            f"The multislice could not run: {error}",
            field="parametrization",
            hint="Every species needs tabulated scattering factors in the chosen table.",
        ) from error


def _engine_note(engine: HREMEngine, exit_wave: MultisliceExitWave | None) -> str:
    if engine is HREMEngine.MULTISLICE and exit_wave is not None:
        return (
            "Simulated by PyTex multislice (the algorithm of abTEM, validated against it and "
            f"against Bloch waves): {exit_wave.parametrization.value} potentials projected into "
            f"{exit_wave.num_slices} slices of {exit_wave.slice_thickness_angstrom:.2f} Å, "
            "band-limited transmission and Fresnel propagation."
        )
    if engine is HREMEngine.ABTEM:
        return "Simulated by abTEM multislice through the PyTex adapter."
    return (
        "Simulated as a single phase object: every atom is projected into one plane, so no "
        "propagation of the wave within the specimen is modelled. Valid only for a very thin, "
        "weakly scattering specimen; choose the PyTex multislice for anything thicker."
    )


def _multislice_rows(exit_wave: MultisliceExitWave | None) -> tuple[dict[str, str], ...]:
    if exit_wave is None:
        return ()
    ny, nx = exit_wave.grid.shape
    rows = [
        {
            "metric": "Slices (distinct potentials)",
            "value": f"{exit_wave.num_slices} ({exit_wave.unique_slices})",
            "units": "",
        },
        {
            "metric": "Slice thickness Δz",
            "value": f"{exit_wave.slice_thickness_angstrom:.3f}",
            "units": "Å",
        },
        {
            "metric": "Band limit (largest scattering angle)",
            "value": (
                f"{exit_wave.grid.antialias_cutoff_inv_angstrom:.2f} Å⁻¹ "
                f"({exit_wave.grid.max_scattering_angle_mrad(exit_wave.energy_kev):.0f} mrad)"
            ),
            "units": "",
        },
        {
            "metric": "Retained intensity at the exit surface",
            "value": f"{float(exit_wave.retained_intensity[-1]):.4f}",
            "units": "",
        },
        {"metric": "Scattering factors", "value": exit_wave.parametrization.value, "units": ""},
    ]
    if exit_wave.configurations > 1:
        rows.append(
            {
                "metric": "Frozen-phonon configurations",
                "value": str(exit_wave.configurations),
                "units": "",
            }
        )
    if any(exit_wave.tilt_mrad):
        rows.append(
            {
                "metric": "Beam tilt (x, y)",
                "value": f"{exit_wave.tilt_mrad[0]:.2f}, {exit_wave.tilt_mrad[1]:.2f}",
                "units": "mrad",
            }
        )
    del ny, nx
    return tuple(rows)


def _sampling_note(exit_wave: MultisliceExitWave | None) -> tuple[str, ...]:
    if exit_wave is None or float(exit_wave.retained_intensity[-1]) >= 0.95:
        return ()
    return (
        f"Only {float(exit_wave.retained_intensity[-1]) * 100:.1f} % of the beam intensity "
        "remains inside the band limit at the exit surface; the rest was scattered beyond "
        f"{exit_wave.grid.max_scattering_angle_mrad(exit_wave.energy_kev):.0f} mrad. Refine the "
        "sampling before trusting fine detail.",
    )
