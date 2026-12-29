"""Powder-diffraction results and display transforms refuse what they cannot honestly represent.

A determined cell with a zero edge, a fitted profile missing one of its three arrays, a d-spacing
axis at 2*theta = 0 or a Rietveld window with almost no points would each produce a number that
looks like a result and is not one. These are the refusals the main suites
(``test_xrd_lattice_parameter.py``, ``test_xrd_corrections.py``, ``test_xrd_rietveld.py``) did
not reach; each test names the one check it trips.
"""

from __future__ import annotations

import dataclasses
from functools import cache
from typing import Any

import numpy as np
import pytest

from pytex.app.phases import builtin_phase
from pytex.diffraction.rietveld import refine_rietveld
from pytex.diffraction.xrd import RadiationSpec, generate_xrd_pattern
from pytex.diffraction.xrd_corrections import profile_view
from pytex.diffraction.xrd_instrument import InstrumentBroadening
from pytex.diffraction.xrd_lattice_parameter import (
    LatticeParameterResult,
    determine_lattice_parameters_from_pattern,
    determine_lattice_parameters_le_bail,
)
from pytex.diffraction.xrd_measurement import MeasuredPowderPattern

FWHM = 0.12


def _nickel_scan(radiation: RadiationSpec) -> MeasuredPowderPattern:
    """A noise-free nickel scan on ``radiation``, with a flat background."""

    pattern = generate_xrd_pattern(
        builtin_phase("ni_fcc").to_phase(),
        radiation=radiation,
        two_theta_range_deg=(35.0, 125.0),
        resolution_deg=0.01,
        broadening_fwhm_deg=FWHM,
        profile="pseudo_voigt",
        max_index=6,
    )
    profile = np.asarray(pattern.intensity_grid, dtype=float)
    return MeasuredPowderPattern(
        name="Ni synthetic",
        two_theta_deg=np.asarray(pattern.two_theta_grid_deg, dtype=float),
        intensity=profile / profile.max() * 30000.0 + 150.0,
        radiation=radiation,
        synthetic=True,
    )


@cache
def _cohen_result() -> LatticeParameterResult:
    result, _ = determine_lattice_parameters_from_pattern(
        _nickel_scan(RadiationSpec.cu_ka_doublet()),
        builtin_phase("ni_fcc").to_phase(),
        instrument=InstrumentBroadening.ideal(FWHM),
        phase_name="ni_fcc",
    )
    return result


# ------------------------------------------------------------------ LatticeParameterResult


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"method": "guess"}, r"^LatticeParameterResult\.method must be one of"),
        ({"extrapolation": "taylor"}, r"^LatticeParameterResult\.extrapolation must be one of"),
        ({"a": 0.0}, r"^Determined cell edge 'a' must be strictly positive"),
        ({"c": -1.0}, r"^Determined cell edge 'c' must be strictly positive"),
        ({"beta_deg": 180.0}, r"^Determined cell angle 'beta_deg' must lie in \(0, 180\)"),
        ({"reflection_count": 0}, r"^A determination needs at least one reflection"),
    ],
)
def test_a_result_refuses_an_impossible_cell(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        dataclasses.replace(_cohen_result(), **changes)


def test_a_correlation_matrix_must_be_square_in_its_named_parameters() -> None:
    with pytest.raises(ValueError, match=r"^parameter_correlation must be square and labelled"):
        dataclasses.replace(
            _cohen_result(),
            parameter_correlation=np.eye(2),
            correlation_parameter_names=("a", "c", "drift"),
        )


def test_named_correlations_need_their_matrix() -> None:
    with pytest.raises(ValueError, match=r"^correlation_parameter_names needs a parameter"):
        dataclasses.replace(
            _cohen_result(), parameter_correlation=None, correlation_parameter_names=("a",)
        )


def test_a_fitted_profile_comes_with_all_three_arrays_or_none() -> None:
    angles = np.linspace(40.0, 50.0, 11)
    with pytest.raises(ValueError, match=r"^A fitted profile needs all three of its arrays"):
        dataclasses.replace(
            _cohen_result(), profile_two_theta_deg=angles, profile_observed=angles
        )


def test_a_fitted_profile_has_one_shape() -> None:
    angles = np.linspace(40.0, 50.0, 11)
    with pytest.raises(ValueError, match=r"^The fitted profile arrays must all have the same"):
        dataclasses.replace(
            _cohen_result(),
            profile_two_theta_deg=angles,
            profile_observed=angles,
            profile_calculated=angles[:-1],
        )


def test_le_bail_on_a_single_wavelength_scan_models_no_alpha2_partner() -> None:
    """Without a K-alpha2 line the whole-pattern model is one line per reflection.

    A pure K-alpha1 scan is what a primary-beam monochromator gives; modelling a partner that is
    not there would put intensity where the data has none and bias the cell.
    """

    phase = builtin_phase("ni_fcc").to_phase()
    result = determine_lattice_parameters_le_bail(
        _nickel_scan(RadiationSpec.cu_ka()), phase, systematic="none", cycles=10
    )
    assert result.a == pytest.approx(phase.lattice.a, rel=5.0e-6)
    assert result.profile_calculated is not None
    assert result.profile_observed is not None
    assert result.reduced_chi_squared < 1.0e-3 * float(np.max(result.profile_observed))


# ----------------------------------------------------------------------------- profile_view


def _flat_pattern(
    two_theta_deg: np.ndarray, intensity: np.ndarray, radiation: RadiationSpec | None
) -> MeasuredPowderPattern:
    return MeasuredPowderPattern(
        name="flat",
        two_theta_deg=two_theta_deg,
        intensity=intensity,
        radiation=radiation,
        synthetic=True,
    )


@pytest.mark.parametrize("abscissa", ["d_angstrom", "q_inv_angstrom"])
def test_a_spacing_abscissa_needs_a_wavelength(abscissa: str) -> None:
    pattern = _flat_pattern(np.linspace(20.0, 60.0, 41), np.ones(41), radiation=None)
    with pytest.raises(ValueError, match=rf"^The '{abscissa}' abscissa needs a wavelength"):
        profile_view(pattern, abscissa=abscissa)  # type: ignore[arg-type]


def test_the_call_can_supply_the_wavelength_the_pattern_lacks() -> None:
    pattern = _flat_pattern(np.linspace(20.0, 60.0, 41), np.ones(41), radiation=None)
    view = profile_view(pattern, abscissa="d_angstrom", radiation=RadiationSpec.cu_ka())
    sine = np.sin(np.deg2rad(0.5 * np.linspace(20.0, 60.0, 41)))
    assert np.allclose(view.abscissa, RadiationSpec.cu_ka().wavelength_angstrom / (2.0 * sine))


def test_a_spacing_abscissa_is_undefined_at_zero_scattering_angle() -> None:
    pattern = _flat_pattern(np.linspace(0.0, 40.0, 41), np.ones(41), RadiationSpec.cu_ka())
    with pytest.raises(ValueError, match=r"undefined at 2\*theta = 0"):
        profile_view(pattern, abscissa="q_inv_angstrom")


def test_a_measured_pattern_is_never_all_zero_so_every_scale_is_defined() -> None:
    """The maximum, area and logarithm of a measured pattern always exist.

    The pattern refuses all-zero intensity when it is made, which is why ``profile_view`` can
    normalize and take logarithms; its own all-zero checks stay as a second line of defence.
    """

    with pytest.raises(ValueError, match=r"cannot contain only zero intensity"):
        _flat_pattern(np.linspace(20.0, 60.0, 41), np.zeros(41), RadiationSpec.cu_ka())
    spike = np.zeros(41)
    spike[20] = 5.0
    pattern = _flat_pattern(np.linspace(20.0, 60.0, 41), spike, RadiationSpec.cu_ka())
    assert float(profile_view(pattern, normalization="maximum").ordinate.max()) == 1.0
    assert float(profile_view(pattern, scale="log10").ordinate.max()) == pytest.approx(
        np.log10(5.0)
    )


# --------------------------------------------------------------------------- refine_rietveld


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"two_theta_range_deg": (60.0, 50.0)}, r"^two_theta_range_deg must satisfy min < max"),
        ({"two_theta_range_deg": (50.0, 50.05)}, r"^A refinement needs at least ten measured"),
        ({"background_degree": -1}, r"^background_degree must be non-negative"),
    ],
)
def test_a_rietveld_refinement_refuses_an_unusable_window(
    settings: dict[str, Any], message: str
) -> None:
    measured = _nickel_scan(RadiationSpec.cu_ka())
    with pytest.raises(ValueError, match=message):
        refine_rietveld(measured, builtin_phase("ni_fcc").to_phase(), **settings)
