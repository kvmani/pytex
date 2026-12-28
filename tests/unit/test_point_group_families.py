"""Crystallographic families are point-group orbits, mirrors included.

``SymmetrySpec.operators`` holds rotations, which is what orientation algebra
needs. A family ``{hkl}`` is a different object: the set of planes physically
equivalent in the crystal, and a mirror relates equivalent planes as surely as
a rotation does. For the ten point groups whose improper operations are not
just inversion (``m``, ``mm2``, ``4mm``, ``-4``, ``-42m``, ``3m``, ``-6``,
``6mm``, ``-6m2``, ``-43m``) the rotation orbit is half the family, and a pole
figure of ``{120}`` from a sphalerite or wurtzite crystal built from it plots
half the poles a diffractometer measures. With Friedel's law a reflection
family is the orbit under the Laue class (International Tables for
Crystallography Vol. A, section 10.1; MTEX ``symmetrise`` with the
``antipodal`` option).
"""

from __future__ import annotations

import numpy as np
import pytest

from pytex.core import (
    FrameDomain,
    Handedness,
    Lattice,
    OrientationSet,
    Phase,
    ReferenceFrame,
    SymmetrySpec,
)
from pytex.core.lattice import CrystalPlane, MillerIndex
from pytex.core.miller import MillerPlane
from pytex.core.point_groups import PointGroup, all_point_group_symbols
from pytex.texture import PoleFigure

_CRYSTAL = ReferenceFrame("crystal", FrameDomain.CRYSTAL, ("a", "b", "c"), Handedness.RIGHT)
_SPECIMEN = ReferenceFrame("specimen", FrameDomain.SPECIMEN, ("x", "y", "z"), Handedness.RIGHT)


def _cubic(point_group: str) -> Phase:
    lattice = Lattice(5.65, 5.65, 5.65, 90.0, 90.0, 90.0, crystal_frame=_CRYSTAL)
    symmetry = SymmetrySpec.from_point_group(point_group, reference_frame=_CRYSTAL)
    return Phase(point_group, lattice=lattice, symmetry=symmetry, crystal_frame=_CRYSTAL)


def _rows(matrices: np.ndarray) -> set[tuple[float, ...]]:
    return {tuple(np.round(m, 8).ravel() + 0.0) for m in np.asarray(matrices)}


@pytest.mark.parametrize("symbol", all_point_group_symbols())
def test_point_group_operators_are_the_whole_point_group(symbol: str) -> None:
    symmetry = SymmetrySpec.from_point_group(symbol)
    operators = symmetry.point_group_operators
    assert _rows(operators) == _rows(PointGroup.from_symbol(symbol).operators)
    assert _rows(symmetry.operators) <= _rows(operators)
    proper = np.linalg.det(operators) > 0.0
    assert _rows(operators[proper]) == _rows(symmetry.operators)


def _plane_family(phase: Phase, hkl: tuple[int, int, int]) -> set[tuple[int, int, int]]:
    members = MillerPlane(indices=np.array(hkl), phase=phase).symmetry_equivalents()
    return {tuple(int(v) for v in row) for row in np.asarray(members.indices)}


def test_a_plane_family_is_the_same_in_a_group_and_its_laue_class() -> None:
    """``{120}`` has twelve planes in ``-43m`` as in ``m-3m``, and six in ``23``."""

    sphalerite = _plane_family(_cubic("-43m"), (1, 2, 0))
    rock_salt = _plane_family(_cubic("m-3m"), (1, 2, 0))
    tetartoid = _plane_family(_cubic("23"), (1, 2, 0))
    assert sphalerite == rock_salt
    assert len(rock_salt) == 12
    assert len(tetartoid) == 6
    assert tetartoid < sphalerite


def test_a_direction_family_with_sense_includes_the_inversion_of_a_centrosymmetric_group() -> None:
    """``<123>`` of ``m-3m`` has 48 members with sense, not the 24 rotations give."""

    symmetry = _cubic("m-3m").symmetry
    assert len(symmetry.family_vectors(np.array([1.0, 2.0, 3.0]))) == 48
    assert len(symmetry.equivalent_vectors(np.array([1.0, 2.0, 3.0]))) == 24
    polar = SymmetrySpec.from_point_group("6mm")
    # 6mm has no inversion: the family with sense stays in the upper half.
    family = polar.family_vectors(np.array([1.0, 0.3, 0.5]))
    assert len(family) == 12
    assert np.all(family[:, 2] > 0.0)


def test_a_sphalerite_pole_figure_is_the_pole_figure_of_its_laue_class() -> None:
    """The diffractometer cannot tell ``-43m`` from ``m-3m`` in a ``{120}`` figure."""

    rng = np.random.default_rng(11)
    euler = rng.uniform([0.0, 0.0, 0.0], [360.0, 180.0, 360.0], size=(5, 3))
    figures = {}
    for symbol in ("-43m", "m-3m", "23"):
        phase = _cubic(symbol)
        orientations = OrientationSet.from_euler_angles(
            euler,
            crystal_frame=_CRYSTAL,
            specimen_frame=_SPECIMEN,
            symmetry=phase.symmetry,
            phase=phase,
            convention="bunge",
            degrees=True,
        )
        pole = CrystalPlane(miller=MillerIndex([1, 2, 0], phase=phase), phase=phase)
        figure = PoleFigure.from_orientations(orientations, pole)
        figures[symbol] = {
            tuple(np.round(v, 8) + 0.0) for v in np.asarray(figure.sample_directions)
        }
    assert figures["-43m"] == figures["m-3m"]
    assert len(figures["23"]) == len(figures["m-3m"]) // 2
