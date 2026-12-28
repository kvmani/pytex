"""Powder reflection families and multiplicities follow the Laue class.

A powder line is the sum over a family of symmetry-equivalent reflections, and
its multiplicity is the order of the family under the Laue group (the point
group with the inversion Friedel's law adds). The cases below are the ones a
shortcut gets wrong: a lower Laue class such as ``4/m`` or ``m-3`` splits a
family that ``4/mmm`` or ``m-3m`` keeps whole into two families at the same
``d``, and a non-centrosymmetric group such as ``4mm`` must still take the
multiplicity of its Laue class ``4/mmm``. Values from International Tables for
Crystallography Vol. A, the general and special positions of the Laue classes.
"""

from __future__ import annotations

import numpy as np
import pytest

from pytex.core import (
    FrameDomain,
    Handedness,
    Lattice,
    Phase,
    ReferenceFrame,
    SymmetrySpec,
)
from pytex.diffraction.xrd import (
    _equivalent_hkls,
    _reflection_multiplicity,
    generate_powder_reflections,
)


def _phase(point_group: str, a: float, c: float) -> Phase:
    crystal = ReferenceFrame("crystal", FrameDomain.CRYSTAL, ("a", "b", "c"), Handedness.RIGHT)
    lattice = Lattice(a, a, c, 90.0, 90.0, 90.0, crystal_frame=crystal)
    symmetry = SymmetrySpec.from_point_group(point_group, reference_frame=crystal)
    return Phase(
        f"P {point_group}", lattice=lattice, symmetry=symmetry, crystal_frame=crystal
    )


def _multiplicities(phase: Phase) -> dict[tuple[int, int, int], int]:
    reflections = generate_powder_reflections(
        phase, two_theta_range_deg=(5.0, 150.0), max_index=4, intensity_model="unit"
    )
    return {
        (int(r.miller_indices[0]), int(r.miller_indices[1]), int(r.miller_indices[2])): int(
            r.multiplicity
        )
        for r in reflections
    }


@pytest.mark.parametrize(
    ("point_group", "a", "c", "expected"),
    [
        # 4/m: (hk0) and (kh0) are different families of four at the same d.
        ("4/m", 5.0, 11.0, {(1, 3, 0): 4, (3, 1, 0): 4, (1, 0, 0): 4, (0, 0, 1): 2, (1, 2, 3): 8}),
        # 4/mmm keeps them as one family of eight; 4mm takes its Laue class.
        ("4/mmm", 5.0, 11.0, {(1, 3, 0): 8, (1, 0, 0): 4, (1, 1, 0): 4, (1, 2, 3): 16}),
        ("4mm", 5.0, 11.0, {(1, 3, 0): 8, (1, 0, 0): 4, (1, 1, 0): 4, (1, 2, 3): 16}),
        # m-3 halves the general and (hk0) families of m-3m.
        ("m-3", 5.0, 5.0, {(1, 2, 0): 12, (2, 1, 0): 12, (1, 2, 3): 24, (1, 1, 1): 8}),
        ("m-3m", 5.0, 5.0, {(1, 2, 0): 24, (1, 2, 3): 48, (1, 1, 1): 8, (1, 1, 0): 12}),
        ("-43m", 5.0, 5.0, {(1, 2, 0): 24, (1, 2, 3): 48, (1, 1, 1): 8, (1, 1, 0): 12}),
    ],
)
def test_powder_multiplicities_are_the_laue_class_family_orders(
    point_group: str, a: float, c: float, expected: dict[tuple[int, int, int], int]
) -> None:
    phase = _phase(point_group, a, c)
    found = _multiplicities(phase)
    for hkl, multiplicity in expected.items():
        family = {
            tuple(int(v) for v in member) for member in _equivalent_hkls(phase, np.array(hkl))
        }
        listed = [key for key in found if key in family]
        assert len(listed) == 1, (point_group, hkl, listed)
        assert found[listed[0]] == multiplicity, (point_group, hkl, found[listed[0]])
        assert _reflection_multiplicity(phase, np.array(hkl)) == multiplicity


def test_every_listed_family_is_disjoint_and_together_they_cover_the_shell() -> None:
    """Families partition the enumerated reflections: none is counted twice.

    For ``4/m`` the ``{130}`` and ``{310}`` lines coincide in ``d``, so a
    family key built from the spacing alone would merge them; summing the
    listed multiplicities over a shell must give the number of reflections in
    it, exactly.
    """

    phase = _phase("4/m", 5.0, 11.0)
    reflections = generate_powder_reflections(
        phase, two_theta_range_deg=(5.0, 150.0), max_index=4, intensity_model="unit"
    )
    members: set[tuple[int, int, int]] = set()
    for reflection in reflections:
        family = {
            tuple(int(v) for v in member)
            for member in _equivalent_hkls(phase, reflection.miller_indices)
        }
        assert members.isdisjoint(family)
        assert len(family) == reflection.multiplicity
        members |= family
    reciprocal = phase.lattice.reciprocal_basis().matrix
    values = range(-4, 5)
    cube = np.array([(h, k, ell) for h in values for k in values for ell in values])
    cube = cube[np.any(cube != 0, axis=1)]
    d = 1.0 / np.linalg.norm(cube @ reciprocal.T, axis=1)
    argument = 1.5406 / (2.0 * d)
    two_theta = np.rad2deg(2.0 * np.arcsin(np.clip(argument, -1.0, 1.0)))
    inside = (argument <= 1.0) & (two_theta >= 5.0) & (two_theta <= 150.0)
    expected = {tuple(int(v) for v in row) for row in cube[inside]}
    assert members == expected
