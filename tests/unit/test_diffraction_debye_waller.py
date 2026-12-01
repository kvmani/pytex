"""The Debye-Waller factor is exp(-B s²) with s = sin θ/λ = 1/(2d), everywhere.

PyTex's reciprocal lattice is the crystallographic one, ``|g| = 1/d``. The
thermal attenuation of a structure-factor amplitude is ``exp(-B sin²θ/λ²)``
(International Tables C, 6.1.1.3), and since ``sin θ/λ = 1/(2d) = |g|/2``
that is ``exp(-B |g|²/4)``. Writing ``exp(-B |g|²/16π²)`` instead is the
same formula for the physics convention ``|g| = 2π/d``; applied to a 1/d
lattice it shrinks the exponent by 4π² ≈ 39.5 and makes any B value from a
CIF all but ineffective. These tests pin every structure-factor path to the
textbook number for a one-atom cell, where the attenuation is the whole
answer.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pytex.core.conventions import FrameDomain, Handedness
from pytex.core.frames import ReferenceFrame
from pytex.core.lattice import AtomicSite, Lattice, Phase, UnitCell
from pytex.core.symmetry import SymmetrySpec

B_ISO = 0.8  # Å², a typical room-temperature value for a metal
A = 3.0  # Å


def _phase(b_iso: float) -> Phase:
    crystal = ReferenceFrame("crystal", FrameDomain.CRYSTAL, ("a", "b", "c"), Handedness.RIGHT)
    lattice = Lattice(A, A, A, 90.0, 90.0, 90.0, crystal_frame=crystal)
    site = AtomicSite(
        label="Ni1", species="Ni", fractional_coordinates=np.array([0.0, 0.0, 0.0]), b_iso=b_iso
    )
    return Phase(
        "one atom",
        lattice=lattice,
        symmetry=SymmetrySpec.from_point_group("m-3m", reference_frame=crystal),
        crystal_frame=crystal,
        unit_cell=UnitCell(lattice=lattice, sites=(site,)),
    )


def _expected(hkl: tuple[int, int, int]) -> float:
    d = A / math.sqrt(sum(value * value for value in hkl))
    return math.exp(-B_ISO / (4.0 * d * d))


HKLS = [(1, 0, 0), (2, 0, 0), (3, 1, 1)]


@pytest.mark.parametrize("hkl", HKLS)
def test_xray_structure_factor(hkl: tuple[int, int, int]) -> None:
    from pytex.diffraction.xrd import _structure_factors_xray

    damped = abs(_structure_factors_xray(_phase(B_ISO), np.array([hkl]))[0])
    bare = abs(_structure_factors_xray(_phase(0.0), np.array([hkl]))[0])
    assert damped / bare == pytest.approx(_expected(hkl), rel=1e-12)


@pytest.mark.parametrize("hkl", HKLS)
def test_tabulated_xray_structure_factor(hkl: tuple[int, int, int]) -> None:
    from pytex.diffraction.xrd import _structure_factors_xray

    damped = abs(_structure_factors_xray(_phase(B_ISO), np.array([hkl]), tabulated=True)[0])
    bare = abs(_structure_factors_xray(_phase(0.0), np.array([hkl]), tabulated=True)[0])
    assert damped / bare == pytest.approx(_expected(hkl), rel=1e-12)


@pytest.mark.parametrize("hkl", HKLS)
def test_kinematic_electron_structure_factor(hkl: tuple[int, int, int]) -> None:
    from pytex.diffraction.kinematic import electron_structure_factors

    g = np.array([math.sqrt(sum(v * v for v in hkl)) / A])
    damped = abs(electron_structure_factors(_phase(B_ISO), np.array([hkl]), g)[0])
    bare = abs(electron_structure_factors(_phase(0.0), np.array([hkl]), g)[0])
    assert damped / bare == pytest.approx(_expected(hkl), rel=1e-12)


@pytest.mark.parametrize("hkl", HKLS)
def test_saed_structure_factor(hkl: tuple[int, int, int]) -> None:
    from pytex.diffraction.saed import _structure_factor_electron

    damped = abs(_structure_factor_electron(_phase(B_ISO), np.array(hkl)))
    bare = abs(_structure_factor_electron(_phase(0.0), np.array(hkl)))
    assert damped / bare == pytest.approx(_expected(hkl), rel=1e-12)


@pytest.mark.parametrize("hkl", HKLS)
def test_structure_factor_record(hkl: tuple[int, int, int]) -> None:
    from pytex.diffraction.physics import StructureFactor

    damped = StructureFactor.from_phase_hkl(_phase(B_ISO), hkl).amplitude
    bare = StructureFactor.from_phase_hkl(_phase(0.0), hkl).amplitude
    assert damped / bare == pytest.approx(_expected(hkl), rel=1e-12)


@pytest.mark.parametrize("hkl", HKLS)
def test_absolute_electron_structure_factor_agrees(hkl: tuple[int, int, int]) -> None:
    """The absolute-scale path was already right; it is the reference the others now match."""

    from pytex.diffraction.scattering import electron_structure_factor_angstrom

    damped = abs(
        electron_structure_factor_angstrom(_phase(B_ISO), np.array([hkl]), beam_energy_kev=200.0)[0]
    )
    bare = abs(
        electron_structure_factor_angstrom(_phase(0.0), np.array([hkl]), beam_energy_kev=200.0)[0]
    )
    assert damped / bare == pytest.approx(_expected(hkl), rel=1e-12)
