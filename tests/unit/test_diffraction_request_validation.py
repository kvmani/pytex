"""The refusals of the diffraction simulators and solvers that no other test reaches.

Each entry point checks its request before it computes anything, so a wrong request fails
with a message naming the quantity at fault: the powder simulator's profile, the stress and
lattice-parameter determinations, the SAED and Kikuchi simulators, a spot table read back
from JSON, the multislice propagator and the SAED solver.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from pytex.app.phases import builtin_phase
from pytex.core.frame_catalog import (
    CRYSTAL_FRAME,
    DETECTOR_FRAME,
    LABORATORY_FRAME,
    SPECIMEN_FRAME,
)
from pytex.core.frames import ReferenceFrame
from pytex.core.lattice import Phase, ZoneAxis
from pytex.core.orientation import Orientation
from pytex.diffraction.hrem import AtomicSnapshot
from pytex.diffraction.kikuchi import simulate_kikuchi_pattern
from pytex.diffraction.kinematic import (
    KinematicSimulationConfig,
    SpotTable,
    simulate_zone_axis_spots,
)
from pytex.diffraction.models import DiffractionGeometry
from pytex.diffraction.multislice import multislice
from pytex.diffraction.saed import generate_saed_pattern
from pytex.diffraction.solving import solve_saed_pattern
from pytex.diffraction.xrd import generate_xrd_pattern
from pytex.diffraction.xrd_indexing import index_peaks
from pytex.diffraction.xrd_instrument import InstrumentBroadening
from pytex.diffraction.xrd_lattice_parameter import determine_lattice_parameters
from pytex.diffraction.xrd_peaks import detect_and_fit_peaks
from pytex.diffraction.xrd_residual_stress import (
    DiffractionElasticConstants,
    StressPeak,
    determine_residual_stress,
)
from pytex.plotting.diffraction import plot_kikuchi_pattern
from tests.unit.test_saed_solving import _pattern_from_simulation
from tests.unit.test_xrd_lattice_parameter import FWHM, _scan


def _nickel() -> Phase:
    return builtin_phase("ni_fcc").to_phase()


# -- powder pattern ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"resolution_deg": 0.0}, r"resolution_deg must be strictly positive"),
        ({"broadening_fwhm_deg": 0.0}, r"broadening_fwhm_deg must be strictly positive"),
        ({"profile": "lorentzian"}, r"profile must be 'gaussian' or 'pseudo_voigt'"),
        ({"profile": "pseudo_voigt", "pseudo_voigt_eta": 1.5}, r"pseudo_voigt_eta must lie in"),
        ({"caglioti_uvw": (0.01, 0.0)}, r"caglioti_uvw must provide \(U, V, W\)"),
    ],
)
def test_the_powder_simulator_refuses_a_profile(changes: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate_xrd_pattern(_nickel(), max_index=2, **changes)


def test_the_powder_simulator_reports_the_step_before_the_profile() -> None:
    with pytest.raises(ValueError, match="resolution_deg"):
        generate_xrd_pattern(_nickel(), max_index=2, resolution_deg=-1.0, profile="lorentzian")


# -- residual stress and lattice parameters ------------------------------------------------


def _peaks(count: int = 3) -> list[StressPeak]:
    return [
        StressPeak(
            phi_deg=0.0,
            psi_deg=float(psi),
            two_theta_deg=156.0,
            two_theta_uncertainty_deg=1e-3,
            method="given",
        )
        for psi in np.linspace(0.0, 45.0, count)
    ]


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"stress_state": "hydrostatic"}, r"stress_state must be one of"),
        ({"d0_angstrom": 0.0}, r"d0 and the wavelength must be positive"),
        ({"wavelength_angstrom": -1.0}, r"d0 and the wavelength must be positive"),
        ({"d0_uncertainty_angstrom": -1e-4}, r"u\(d0\) must be non-negative"),
    ],
)
def test_the_stress_determination_refuses(changes: dict[str, Any], match: str) -> None:
    request: dict[str, Any] = {
        "wavelength_angstrom": 2.2897,
        "d0_angstrom": 1.1702,
        "dec": DiffractionElasticConstants.isotropic(210.0, 0.28),
    }
    request.update(changes)
    with pytest.raises(ValueError, match=match):
        determine_residual_stress(_peaks(), **request)


def test_the_stress_determination_reports_the_state_before_the_peak_count() -> None:
    with pytest.raises(ValueError, match="stress_state must be one of"):
        determine_residual_stress(
            [],
            wavelength_angstrom=2.2897,
            d0_angstrom=1.1702,
            dec=DiffractionElasticConstants.isotropic(210.0, 0.28),
            stress_state="hydrostatic",  # type: ignore[arg-type]
        )


def test_the_lattice_determination_needs_the_radiation_of_the_indexing() -> None:
    phase = _nickel()
    table = detect_and_fit_peaks(_scan("ni_fcc"), instrument=InstrumentBroadening.ideal(FWHM))
    indexing = replace(index_peaks(table, phase, phase_name="Ni"), radiation=None)
    with pytest.raises(ValueError, match="needs the indexing to carry a radiation"):
        determine_lattice_parameters(indexing, phase)


# -- SAED ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"camera_constant_mm_angstrom": 0.0}, r"camera_constant_mm_angstrom must be strictly"),
        ({"max_index": 0}, r"max_index must be strictly positive"),
        ({"max_g_inv_angstrom": 0.0}, r"max_g_inv_angstrom must be strictly positive"),
        ({"zone_tolerance_inv_angstrom": -1e-6}, r"zone_tolerance_inv_angstrom must be non"),
    ],
)
def test_the_saed_simulator_refuses(changes: dict[str, Any], match: str) -> None:
    phase = _nickel()
    with pytest.raises(ValueError, match=match):
        generate_saed_pattern(phase, ZoneAxis([0, 0, 1], phase=phase), **changes)


def test_the_saed_simulator_refuses_a_zone_axis_of_another_phase() -> None:
    nickel = _nickel()
    iron = builtin_phase("fe_bcc").to_phase()
    with pytest.raises(ValueError, match=r"zone_axis\.phase must match phase"):
        generate_saed_pattern(nickel, ZoneAxis([0, 0, 1], phase=iron), max_index=0)


# -- Kikuchi -------------------------------------------------------------------------------


def _geometry() -> DiffractionGeometry:
    return DiffractionGeometry(
        detector_frame=DETECTOR_FRAME,
        specimen_frame=SPECIMEN_FRAME,
        laboratory_frame=LABORATORY_FRAME,
        beam_energy_kev=20.0,
        camera_length_mm=15.0,
        pattern_center=np.array([0.5, 0.5, 0.6]),
        detector_pixel_size_um=(50.0, 50.0),
        detector_shape=(48, 64),
    )


def _orientation(phase: Phase) -> Orientation:
    return Orientation.from_euler(0.0, 0.0, 0.0, specimen_frame=SPECIMEN_FRAME, phase=phase)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"zone_axis_max_index": -1}, r"zone_axis_max_index must be non-negative"),
        ({"min_relative_intensity": 1.5}, r"min_relative_intensity must lie in \[0, 1\]"),
        ({"max_bands": 0}, r"max_bands must be strictly positive when provided"),
        ({"min_d_spacing_angstrom": 0.0}, r"min_d_spacing_angstrom must be strictly positive"),
        (
            {"min_d_spacing_angstrom": 100.0},
            r"No lattice plane satisfies the Bragg condition at this wavelength",
        ),
    ],
)
def test_the_kikuchi_simulator_refuses(changes: dict[str, Any], match: str) -> None:
    phase = _nickel()
    with pytest.raises(ValueError, match=match):
        simulate_kikuchi_pattern(_geometry(), phase, _orientation(phase), max_index=2, **changes)


def test_the_kikuchi_simulator_refuses_an_orientation_from_another_crystal_frame() -> None:
    phase = _nickel()
    other_crystal = ReferenceFrame(
        name="other crystal",
        domain=CRYSTAL_FRAME.domain,
        axes=CRYSTAL_FRAME.axes,
        handedness=CRYSTAL_FRAME.handedness,
    )
    orientation = Orientation.from_euler(
        0.0, 0.0, 0.0, crystal_frame=other_crystal, specimen_frame=SPECIMEN_FRAME
    )
    with pytest.raises(ValueError, match=r"orientation\.crystal_frame must match phase"):
        simulate_kikuchi_pattern(_geometry(), phase, orientation, max_index=2)


def test_the_kikuchi_simulator_refuses_an_orientation_into_another_specimen_frame() -> None:
    phase = _nickel()
    geometry = _geometry()
    other_specimen = ReferenceFrame(
        name="other specimen",
        domain=geometry.specimen_frame.domain,
        axes=geometry.specimen_frame.axes,
        handedness=geometry.specimen_frame.handedness,
    )
    orientation = replace(_orientation(phase), specimen_frame=other_specimen)
    with pytest.raises(ValueError, match=r"orientation\.specimen_frame must match geometry"):
        simulate_kikuchi_pattern(geometry, phase, orientation, max_index=2)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"coordinates": "pixel"}, r"coordinates must be either 'gnomonic' or 'detector'"),
        ({"samples": 1}, r"samples must be at least two"),
        ({"max_bands": 0}, r"max_bands must be strictly positive when provided"),
    ],
)
def test_the_kikuchi_plot_refuses(changes: dict[str, Any], match: str) -> None:
    phase = _nickel()
    pattern = simulate_kikuchi_pattern(_geometry(), phase, _orientation(phase), max_index=1)
    with pytest.raises(ValueError, match=match):
        plot_kikuchi_pattern(pattern, **changes)


# -- spot table ----------------------------------------------------------------------------


def _spot_fields() -> dict[str, Any]:
    phase = _nickel()
    table = simulate_zone_axis_spots(
        phase, ZoneAxis([0, 0, 1], phase=phase), config=KinematicSimulationConfig(max_index=2)
    )
    names = (
        "phase", "zone_axis", "basis", "config", "hkl", "g_crystal", "g_detector_inv_angstrom",
        "detector_mm", "d_spacing_angstrom", "structure_factor_amplitude", "intensity",
        "excitation_error_inv_angstrom",
    )
    return {name: getattr(table, name) for name in names}


def _spoiled(fields: dict[str, Any], name: str, value: float) -> dict[str, Any]:
    array = np.array(fields[name], dtype=np.float64)
    array.reshape(-1)[0] = value
    return {**fields, name: array}


@pytest.mark.parametrize(
    ("name", "value", "match"),
    [
        ("g_crystal", np.nan, r"SpotTable coordinate arrays must be finite"),
        ("detector_mm", np.inf, r"SpotTable coordinate arrays must be finite"),
        ("d_spacing_angstrom", 0.0, r"d_spacing_angstrom must be finite and positive"),
        ("intensity", -1.0, r"SpotTable.intensity must be finite and non-negative"),
        ("structure_factor_amplitude", np.nan, r"structure_factor_amplitude must be finite"),
        ("excitation_error_inv_angstrom", np.inf, r"excitation_error_inv_angstrom must be"),
    ],
)
def test_a_spot_table_refuses_a_non_physical_spot(name: str, value: float, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        SpotTable(**_spoiled(_spot_fields(), name, value))


def test_a_spot_table_with_flags_and_no_parents_has_zero_parents() -> None:
    fields = _spot_fields()
    count = int(np.asarray(fields["hkl"]).shape[0])
    table = SpotTable(**fields, is_double_diffraction=np.zeros(count, dtype=bool))
    assert table.double_diffraction_parents.shape == (count, 2, 3)
    assert not np.any(table.double_diffraction_parents)


# -- multislice and the SAED solver --------------------------------------------------------


def _empty_specimen() -> AtomicSnapshot:
    return AtomicSnapshot(species=(), positions=np.zeros((0, 3)), cell=np.diag([6.0, 6.0, 20.0]))


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"sampling_angstrom": None}, r"Give either a sampling or a grid"),
        ({"frozen_phonon_configurations": 0}, r"At least one configuration is needed, got 0"),
        ({"exit_depths_angstrom": [5.0, -1.0]}, r"Exit depths must be positive"),
        ({"exit_depths_angstrom": []}, r"Exit depths must be positive"),
    ],
)
def test_multislice_refuses(changes: dict[str, Any], match: str) -> None:
    request: dict[str, Any] = {"sampling_angstrom": 0.5, "slice_thickness_angstrom": 5.0}
    request.update(changes)
    with pytest.raises(ValueError, match=match):
        multislice(_empty_specimen(), 200.0, **request)


def test_the_saed_solver_refuses_an_index_bound_below_one() -> None:
    phase = _nickel()
    pattern, _ = _pattern_from_simulation(phase, (0, 0, 1))
    with pytest.raises(ValueError, match="max_index must be at least 1"):
        solve_saed_pattern(pattern, [phase], max_index=0)
