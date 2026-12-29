"""The specimen, the aberrations and the residual rows an HRTEM request describes.

Private part of :mod:`pytex.app.services.tem_hrem`, which imports it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np

from pytex.app.errors import InvalidInputError
from pytex.app.uploads import describe_upload, uploaded_name_and_text
from pytex.core._chemistry import atomic_number
from pytex.diffraction.hrem import (
    AtomicSnapshot,
    DoubleCorrectionMode,
    MicroscopeAberrations,
)
from pytex.diffraction.multislice import (
    periodic_slab,
)

#: File kinds the imported-structure specimen reads.
STRUCTURE_FILE_SUFFIXES = (".xyz", ".extxyz")


#: The largest specimen the workbench simulates. The phase-object fallback
#: places atoms one at a time, and a request that would run for many minutes
#: is refused with a hint rather than left to time out.
MAX_SPECIMEN_ATOMS = 20000


def _require_element_species(snapshot: AtomicSnapshot, name: str) -> None:
    """Every species of an imported structure is an element symbol."""

    unknown = []
    for species in sorted(set(snapshot.species)):
        try:
            atomic_number(species)
        except ValueError:
            unknown.append(species)
    if unknown:
        raise InvalidInputError(
            f"{name} names species that are not elements: {', '.join(unknown)}.",
            field="structure_file",
            hint=(
                "Write element symbols in the first column. A molecular-dynamics dump that "
                "numbers atom types needs them mapped to elements before export."
            ),
        )


def _imported_specimen(request: Mapping[str, Any], info: dict[str, Any]) -> AtomicSnapshot:
    """An uploaded XYZ structure, prepared for imaging; records the file in ``info``."""

    name, text = uploaded_name_and_text(
        request.get("structure_file"), field="structure_file", suffixes=STRUCTURE_FILE_SUFFIXES
    )
    lines = text.splitlines()
    if len(lines) < 3:
        raise InvalidInputError(
            f"{name} is too short to be an XYZ structure.",
            field="structure_file",
            hint="An XYZ file holds an atom count, a comment line, then one line per atom.",
        )
    try:
        # Rejoined with newlines so the reader always receives content: a
        # single-line upload must never be mistaken for a path on the server.
        snapshot = AtomicSnapshot.from_xyz("\n".join(lines) + "\n").prepared_for_imaging(
            periodic_xy="lattice=" in lines[1].lower()
        )
    except ValueError as error:
        raise InvalidInputError(
            f"{name} could not be read as an XYZ structure: {error}",
            field="structure_file",
            hint=(
                "Check the atom count on the first line, one 'element x y z' line per atom, "
                "and an orthogonal Lattice entry if the comment line carries one."
            ),
        ) from error
    _require_element_species(snapshot, name)
    label = snapshot.label if snapshot.label != "Imported XYZ snapshot" else ""
    snapshot = replace(snapshot, label=f"{name}: {label}" if label else name)
    info["structure_file"] = describe_upload(name, text)
    info["slab_thickness_angstrom"] = float(np.ptp(snapshot.positions[:, 2]))
    return snapshot


def _with_central_vacancy(snapshot: AtomicSnapshot) -> AtomicSnapshot:
    """The slab without the atom nearest its centre."""

    centre = 0.5 * np.diag(snapshot.cell)
    nearest = int(np.argmin(np.linalg.norm(snapshot.positions - centre, axis=1)))
    keep = np.arange(snapshot.natoms) != nearest
    return replace(
        snapshot,
        species=tuple(s for s, k in zip(snapshot.species, keep, strict=True) if k),
        positions=snapshot.positions[keep],
        label=f"{snapshot.label} with one vacancy",
    )


def _crystal_specimen(
    phase: Any,
    *,
    sample_type: str,
    zone_axis: tuple[int, int, int],
    lateral: int,
    thickness: float,
    info: dict[str, Any],
) -> AtomicSnapshot:
    """A lattice-periodic slab: perfect, with a vacancy, or with an edge dislocation.

    Records the repeats, the delivered thickness and (except for the dislocation) the
    zone-axis cell in ``info``.
    """

    # A crystal is built in an exact lattice-periodic box: the multislice
    # grid is periodic, and a box that is not a lattice period puts a seam at
    # every edge and a forbidden reflection in every pattern.
    slab_axis = (0, 0, 1) if sample_type == "dislocation" else zone_axis
    try:
        if sample_type == "dislocation":
            repeats_abc, slab = AtomicSnapshot.repeats_for_thickness(
                phase, slab_axis, thickness, lateral
            )
            snapshot = AtomicSnapshot.crystalline_with_dislocation(
                phase, supercell=repeats_abc, dislocation_type="edge"
            )
            repeats: tuple[int, ...] = repeats_abc
        else:
            snapshot, cell, repeats = periodic_slab(
                phase, zone_axis, (lateral, lateral), thickness_angstrom=thickness
            )
            slab = float(snapshot.cell[2, 2])
            info["zone_axis_cell"] = cell.describe()
            info["_zone_axis_cell"] = cell
            if sample_type == "vacancy":
                snapshot = _with_central_vacancy(snapshot)
    except ValueError as error:
        raise InvalidInputError(
            f"The specimen could not be built: {error}",
            field="zone_axis",
            hint=(
                "Give a non-zero, low-index zone axis and a positive thickness. A zone axis "
                "with no perpendicular lattice vectors cannot be put in a periodic box."
            ),
        ) from error
    info["unit_cell_repeats"] = list(repeats)
    info["slab_thickness_angstrom"] = slab
    return snapshot


def _specimen_from_request(
    request: Mapping[str, Any], phase: Any
) -> tuple[AtomicSnapshot, dict[str, Any]]:
    """Build the specimen a simulation request describes, and say how it was built.

    Returns the snapshot and a record of the specimen for the report: where it
    came from, the thickness asked for, the thickness delivered and the repeats
    used. A crystal slab is a whole number of unit cells, so the delivered
    thickness is generally a little more than the request, and the report says
    so rather than quoting the request as though it were exact.
    """

    sample_type = str(request.get("sample_type", "crystalline"))
    raw_zone = [int(x) for x in request.get("zone_axis", [0, 0, 1])]
    zone_axis = (raw_zone[0], raw_zone[1], raw_zone[2]) if len(raw_zone) >= 3 else (0, 0, 1)
    lateral = int(request.get("supercell_xy", 2))
    thickness = float(request.get("thickness_angstrom", 10.0))
    info: dict[str, Any] = {
        "sample_type": sample_type,
        "requested_thickness_angstrom": thickness,
        "unit_cell_repeats": None,
        "structure_file": None,
        "zone_axis_cell": None,
        "_zone_axis_cell": None,
    }

    if sample_type == "imported":
        snapshot = _imported_specimen(request, info)
    elif sample_type == "amorphous":
        snapshot = AtomicSnapshot.amorphous_sample(
            species="C",
            density_g_cm3=1.8,
            dimensions_angstrom=(16.0, 16.0, thickness),
            seed=42,
        )
        info["slab_thickness_angstrom"] = thickness
    else:
        snapshot = _crystal_specimen(
            phase,
            sample_type=sample_type,
            zone_axis=zone_axis,
            lateral=lateral,
            thickness=thickness,
            info=info,
        )

    if snapshot.natoms > MAX_SPECIMEN_ATOMS:
        imported = sample_type == "imported"
        raise InvalidInputError(
            f"The specimen holds {snapshot.natoms} atoms, more than the {MAX_SPECIMEN_ATOMS} the "
            "workbench simulates.",
            field="structure_file" if imported else "thickness_angstrom",
            hint=(
                "Crop the structure to a smaller region before exporting it."
                if imported
                else "Reduce the thickness or the supercell size."
            ),
        )
    info["atom_count"] = snapshot.natoms
    return snapshot, info


def _mode_warnings(mode: DoubleCorrectionMode, cs_um: float) -> tuple[str, ...]:
    """A warning when the optics mode and the spherical aberration disagree.

    The mode chooses a label and a default focal spread; it does not set Cs,
    which is its own input. A conventional objective has Cs of 0.5 to 2 mm, a
    corrected one a few micrometres, and negative-Cs imaging a negative Cs of
    tens of micrometres (Williams & Carter, ch. 28; Urban et al. 2008). A
    request that pairs a mode with a Cs of the wrong kind computes a perfectly
    good transfer function for a *different* microscope, so it is flagged.
    """

    if mode == DoubleCorrectionMode.UNCORRECTED and abs(cs_um) < 100.0:
        return (
            f"The optics mode says uncorrected, but Cs = {cs_um:g} µm is a corrected lens's "
            "value; a conventional objective has Cs of about 500–2000 µm. The transfer "
            "function shown is for the Cs entered, not for an uncorrected microscope.",
        )
    if (
        mode in {DoubleCorrectionMode.CS_CORRECTED, DoubleCorrectionMode.DOUBLE_CORRECTED}
        and abs(cs_um) > 100.0
    ):
        return (
            f"The optics mode says corrected, but Cs = {cs_um:g} µm is an uncorrected lens's "
            "value; a corrector brings Cs down to a few micrometres.",
        )
    if mode == DoubleCorrectionMode.NCSI and cs_um >= 0.0:
        return (
            f"Negative-Cs imaging uses a negative Cs (typically −10 to −40 µm) with overfocus, "
            f"but Cs = {cs_um:g} µm was entered.",
        )
    return ()


def _aberrations_from_request(
    request: dict[str, Any],
    voltage: float,
    defocus: float,
    cs_um: float,
    mode: DoubleCorrectionMode,
) -> MicroscopeAberrations:
    """Build the lens state from a workbench request.

    Both HRTEM operations declare the same aberration controls, so both read them
    the same way: a residual term the user leaves at zero simply does not enter the
    wave aberration. The coherence defaults preserve the behaviour the simulation
    operation had before those terms were exposed — a tighter focal spread under
    double correction — so an existing request without them is unchanged.
    """
    default_focal_spread = 5.0 if mode == DoubleCorrectionMode.DOUBLE_CORRECTED else 25.0
    aperture = float(request.get("aperture_cutoff_mrad", 0.0) or 0.0)
    return MicroscopeAberrations(
        energy_kev=voltage,
        defocus_angstrom=defocus,
        cs_mm=cs_um * 1e-3,
        c5_mm=float(request.get("c5_mm", 0.0)),
        astigmatism_angstrom=float(request.get("astigmatism_angstrom", 0.0)),
        astigmatism_angle_deg=float(request.get("astigmatism_angle_deg", 0.0)),
        coma_angstrom=float(request.get("coma_angstrom", 0.0)),
        coma_angle_deg=float(request.get("coma_angle_deg", 0.0)),
        trefoil_angstrom=float(request.get("trefoil_angstrom", 0.0)),
        trefoil_angle_deg=float(request.get("trefoil_angle_deg", 0.0)),
        focal_spread_angstrom=float(
            request.get("focal_spread_angstrom", default_focal_spread) or default_focal_spread
        ),
        convergence_semiangle_mrad=float(request.get("convergence_semiangle_mrad", 0.2)),
        aperture_cutoff_mrad=aperture if aperture > 0.0 else None,
        mode=mode,
    )


def _residual_rows(aberrations: MicroscopeAberrations) -> tuple[dict[str, str], ...]:
    """Result-table rows for the aberrations that actually shaped this result.

    A term the user left at zero is omitted rather than printed as a zero: the table
    should say what limited the image, not recite the whole coefficient list.
    """
    rows: list[dict[str, str]] = []
    if aberrations.c5_mm != 0.0:
        rows.append(
            {
                "metric": "Fifth-order spherical aberration C₅",
                "value": f"{aberrations.c5_mm:.4f}",
                "units": "mm",
            }
        )
    labels = {
        "astigmatism_2fold": "Two-fold astigmatism C₁₂",
        "axial_coma": "Axial coma C₂₁",
        "trefoil": "Trefoil C₂₃",
    }
    for key, _symbol, amplitude, angle in aberrations.residual_aberration_terms():
        rows.append({"metric": labels[key], "value": f"{amplitude:.1f}", "units": "Å"})
        rows.append({"metric": f"{labels[key]} azimuth", "value": f"{angle:.1f}", "units": "°"})
    return tuple(rows)
