"""Point-group settings: the symmetry elements sit where the structure has them.

A point-group symbol names a group but not how its symmetry elements lie
relative to the crystal axes. ``P2_1/c`` has its two-fold along ``b``, ``P-4m2``
its two-folds along ``<110>``, ``P312`` along ``<1-10>``, and the International
Tables ``-6m2`` its mirrors normal to the a-axes. Before these tests every
phase was built in one fixed setting per group, so for all of those structures
the stored operators were not symmetries of the structure at all (every
monoclinic CIF among them), and the orix bridge exported the rotation subgroup
only (``m-3m`` became ``432``, ``6mm`` became ``6``).

The reference is spglib, reached through pymatgen: the operations it finds in
each structure, carried into the crystal Cartesian frame as ``A W A^-1``.
"""

from __future__ import annotations

import numpy as np
import pytest
from pymatgen.core import Lattice as PymatgenLattice
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from pytex.adapters.orix import from_orix_symmetry, to_orix_symmetry
from pytex.adapters.orix_miller import to_orix_phase
from pytex.adapters.scan_files import _parse_ctf_phase_line, _point_group_for_tsl_code
from pytex.core.frame_catalog import CRYSTAL_FRAME
from pytex.core.lattice import Phase
from pytex.core.point_groups import (
    PointGroup,
    all_point_group_symbols,
    point_group_for_cell,
    point_group_setting,
    point_group_setting_symbols,
)
from pytex.core.symmetry import SymmetrySpec

_HEXAGONAL = PymatgenLattice.hexagonal(5.0, 6.0)
_TETRAGONAL = PymatgenLattice.tetragonal(5.0, 6.0)
_MONOCLINIC = PymatgenLattice.monoclinic(5.15, 5.21, 5.31, 99.2)
_ORTHORHOMBIC = PymatgenLattice.orthorhombic(4.0, 5.0, 6.0)
_SITES = [[0.21, 0.43, 0.15], [0.11, 0.62, 0.37]]

# (space group, lattice, the point-group symbol PyTex should name it by)
_STRUCTURES = [
    ("P2_1/c", _MONOCLINIC, "12/m1"),
    ("C2/c", _MONOCLINIC, "12/m1"),
    ("P2_1", _MONOCLINIC, "121"),
    ("Cm", _MONOCLINIC, "1m1"),
    ("Pmm2", _ORTHORHOMBIC, "mm2"),
    ("Pm2m", (1, 2, 0), "m2m"),
    ("P2mm", (2, 0, 1), "2mm"),
    ("P-42m", _TETRAGONAL, "-42m"),
    ("P-4m2", _TETRAGONAL, "-4m2"),
    ("I-4m2", _TETRAGONAL, "-4m2"),
    ("P321", _HEXAGONAL, "32"),
    ("P312", _HEXAGONAL, "312"),
    ("P3_112", _HEXAGONAL, "312"),
    ("P3m1", _HEXAGONAL, "3m"),
    ("P31m", _HEXAGONAL, "31m"),
    ("P-3m1", _HEXAGONAL, "-3m"),
    ("P-31m", _HEXAGONAL, "-31m"),
    ("P-6m2", _HEXAGONAL, "-6m2"),
    ("P-62m", _HEXAGONAL, "-62m"),
    ("P6_3mc", _HEXAGONAL, "6mm"),
    ("F-43m", PymatgenLattice.cubic(5.6), "-43m"),
]


def _operation_keys(operators: np.ndarray) -> set[tuple[float, ...]]:
    return {tuple(np.round(matrix, 6).ravel() + 0.0) for matrix in np.asarray(operators)}


def _spglib_operations(structure: Structure, phase: Phase) -> np.ndarray:
    analyzer = SpacegroupAnalyzer(structure)
    fractional = np.array(
        [operation.rotation_matrix for operation in analyzer.get_point_group_operations()]
    )
    basis = phase.lattice.direct_basis().matrix
    return np.einsum("ij,njk,kl->nil", basis, fractional, np.linalg.inv(basis))


def _structure(space_group: str, lattice: PymatgenLattice | tuple[int, int, int]) -> Structure:
    if isinstance(lattice, PymatgenLattice):
        return Structure.from_spacegroup(space_group, lattice, ["Si", "O"], _SITES)
    # A non-standard orthorhombic setting: the Pmm2 structure with its axes
    # relabelled, new axis i being old axis lattice[i] (pymatgen builds only
    # the standard symbol without a warning).
    standard = Structure.from_spacegroup("Pmm2", _ORTHORHOMBIC, ["Si", "O"], _SITES)
    order = list(lattice)
    parameters = np.array(standard.lattice.abc)[order]
    return Structure(
        PymatgenLattice.orthorhombic(*parameters),
        standard.species,
        standard.frac_coords[:, order],
    )


@pytest.mark.parametrize(("space_group", "lattice", "symbol"), _STRUCTURES)
def test_structure_symmetry_is_the_operations_spglib_finds(
    space_group: str, lattice: PymatgenLattice | tuple[int, int, int], symbol: str
) -> None:
    structure = _structure(space_group, lattice)
    phase = Phase.from_pymatgen_structure(structure, crystal_frame=CRYSTAL_FRAME)
    truth = _spglib_operations(structure, phase)
    assert phase.symmetry.point_group == symbol
    assert _operation_keys(phase.symmetry.point_group_operators) == _operation_keys(truth)
    assert _operation_keys(phase.symmetry.operators) == _operation_keys(
        truth[np.linalg.det(truth) > 0.0]
    )
    assert phase.lattice.symmetry_mismatch(phase.symmetry.point_group_operators) < 1e-8


def test_rhombohedral_axes_get_a_general_setting() -> None:
    hexagonal = Structure.from_spacegroup(
        "R32", PymatgenLattice.hexagonal(5.0, 12.0), ["Si", "O"], _SITES
    )
    structure = hexagonal.get_primitive_structure()
    phase = Phase.from_pymatgen_structure(structure, crystal_frame=CRYSTAL_FRAME)
    truth = _spglib_operations(structure, phase)
    assert phase.symmetry.setting_rotation is not None
    assert _operation_keys(phase.symmetry.point_group_operators) == _operation_keys(truth)


def test_international_tables_minus_6m2_has_mirrors_normal_to_the_a_axes() -> None:
    """-6m2: mirrors normal to [100], [010], [-1-10]; -62m: two-folds along them."""

    a_axes = [np.array([1.0, 0.0, 0.0]), np.array([-0.5, np.sqrt(3.0) / 2.0, 0.0])]
    minus_6m2 = PointGroup.from_symbol("-6m2")
    minus_62m = PointGroup.from_symbol("-62m")
    for axis in a_axes:
        mirror = np.eye(3) - 2.0 * np.outer(axis, axis)
        two_fold = 2.0 * np.outer(axis, axis) - np.eye(3)
        assert any(np.allclose(mirror, matrix) for matrix in minus_6m2.operators)
        assert not any(np.allclose(two_fold, matrix) for matrix in minus_6m2.operators)
        assert any(np.allclose(two_fold, matrix) for matrix in minus_62m.operators)
        assert not any(np.allclose(mirror, matrix) for matrix in minus_62m.operators)


@pytest.mark.parametrize(
    "symbol", sorted({v for s in all_point_group_symbols() for v in point_group_setting_symbols(s)})
)
def test_every_setting_is_consistent(symbol: str) -> None:
    spec = SymmetrySpec.from_point_group(symbol, reference_frame=CRYSTAL_FRAME)
    group = PointGroup.from_symbol(symbol)
    # The symmetry, its point group, the proper subgroup and the Laue class all
    # share the setting.
    assert _operation_keys(spec.point_group_operators) == _operation_keys(group.operators)
    assert _operation_keys(spec.to_point_group().operators) == _operation_keys(group.operators)
    assert _operation_keys(group.proper_subgroup().operators) == _operation_keys(spec.operators)
    laue = spec.laue_symmetry()
    assert _operation_keys(laue.point_group_operators) == _operation_keys(
        np.concatenate([group.operators, -group.operators])
    )
    # A direction in general position has exactly one orbit member in the
    # fundamental sector, which therefore turns with the setting.
    rng = np.random.default_rng(7)
    directions = rng.normal(size=(64, 3))
    reduced = spec.reduce_vectors_to_fundamental_sector(directions)
    for direction, representative in zip(directions, reduced, strict=True):
        assert spec.vector_in_fundamental_sector(representative)
        orbit = spec.family_vectors(direction / np.linalg.norm(direction), antipodal=True)
        assert np.min(np.linalg.norm(orbit - representative, axis=1)) < 1e-9


def test_laue_symmetry_names_its_setting() -> None:
    assert SymmetrySpec.from_point_group("31m").laue_symmetry().point_group == "-31m"
    assert SymmetrySpec.from_point_group("121").laue_symmetry().point_group == "12/m1"
    # 4/mmm is the same group in both -42m settings.
    assert SymmetrySpec.from_point_group("-4m2").laue_symmetry() == SymmetrySpec.from_point_group(
        "4/mmm"
    )


def test_from_point_group_operations_rejects_another_group() -> None:
    operations = PointGroup.from_symbol("4mm").operators
    with pytest.raises(ValueError, match="do not form point group -42m"):
        SymmetrySpec.from_point_group_operations("-42m", operations)
    with pytest.raises(ValueError, match="cannot form point group m-3m"):
        SymmetrySpec.from_point_group_operations("m-3m", operations)


def test_setting_symbols_resolve() -> None:
    canonical, setting = point_group_setting("12/m1")
    assert canonical == "2/m"
    assert np.allclose(setting @ np.array([0.0, 0.0, 1.0]), [0.0, 1.0, 0.0])
    assert point_group_setting("m-3m")[0] == "m-3m"
    assert np.allclose(point_group_setting("m-3m")[1], np.eye(3))


@pytest.mark.parametrize(
    ("angles", "expected"),
    [
        ((90.0, 99.2, 90.0), "12/m1"),
        ((97.0, 90.0, 90.0), "2/m11"),
        ((90.0, 90.0, 110.0), "2/m"),
        ((90.0, 90.0, 90.0), "2/m"),
    ],
)
def test_bare_monoclinic_symbol_takes_its_unique_axis_from_the_cell(
    angles: tuple[float, float, float], expected: str
) -> None:
    assert point_group_for_cell("2/m", *angles) == expected
    assert point_group_for_cell("m-3m", *angles) == "m-3m"


def test_scan_readers_keep_the_monoclinic_unique_axis() -> None:
    # EDAX code 20 is monoclinic with b unique, 2 with c unique.
    assert _point_group_for_tsl_code("20", phase_name="ZrO2") == "12/m1"
    assert _point_group_for_tsl_code("2", phase_name="ZrO2") == "2/m"
    # An Oxford .ctf record states only the Laue class; its cell fixes the axis.
    record = _parse_ctf_phase_line("5.15;5.21;5.31\t90;99.2;90\tZrO2\t2\t14", phase_id=1)
    assert record["point_group"] == "12/m1"


@pytest.mark.parametrize(
    "symbol", sorted({v for s in all_point_group_symbols() for v in point_group_setting_symbols(s)})
)
def test_orix_round_trip_keeps_the_full_point_group(symbol: str) -> None:
    for setting in (None, PointGroup.from_symbol("23").operators[5]):
        spec = SymmetrySpec.from_point_group(
            symbol, reference_frame=CRYSTAL_FRAME, setting_rotation=setting
        )
        exported = to_orix_symmetry(spec)
        recovered = from_orix_symmetry(exported, reference_frame=CRYSTAL_FRAME)
        assert _operation_keys(recovered.point_group_operators) == _operation_keys(
            spec.point_group_operators
        )


def test_orix_export_names_the_full_group() -> None:
    assert to_orix_symmetry(SymmetrySpec.from_point_group("m-3m")).name == "m-3m"
    assert to_orix_symmetry(SymmetrySpec.from_point_group("6mm")).name == "6mm"
    assert to_orix_symmetry(SymmetrySpec.from_point_group("-43m")).name == "-43m"


def test_orix_phase_keeps_a_setting_its_space_group_number_would_lose() -> None:
    structure = Structure.from_spacegroup("P2_1/c", _MONOCLINIC, ["Si", "O"], _SITES)
    phase = Phase.from_pymatgen_structure(structure, crystal_frame=CRYSTAL_FRAME)
    orix_phase = to_orix_phase(phase)
    # orix would derive c-unique 2/m from number 14, so the number is withheld.
    assert orix_phase.space_group is None
    recovered = from_orix_symmetry(orix_phase.point_group, reference_frame=CRYSTAL_FRAME)
    assert _operation_keys(recovered.point_group_operators) == _operation_keys(
        phase.symmetry.point_group_operators
    )
    cubic = Structure.from_spacegroup("Fm-3m", PymatgenLattice.cubic(4.05), ["Al"], [[0, 0, 0]])
    cubic_phase = Phase.from_pymatgen_structure(cubic, crystal_frame=CRYSTAL_FRAME)
    assert to_orix_phase(cubic_phase).space_group.number == 225
