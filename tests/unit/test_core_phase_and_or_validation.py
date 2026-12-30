"""The refusals of `Phase` and of the OR characterization that no other test reaches.

A phase keeps its lattice, symmetry, unit cell and space group in one crystal frame, and the
stamps it states (symbol, number, formula) must agree with its space group and be meaningful;
the frames are checked first, then the space-group stamps, then the stamps on their own. The
characterization of measured orientation pairs needs at least one pair, a phase on each side
and a positive statement count; its catalog may be given as a catalog object or as none.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

from pytex import characterize_orientation_relationship, from_json_contract, to_json_contract
from pytex.app.phases import builtin_phase
from pytex.core.frame_catalog import CRYSTAL_FRAME, SPECIMEN_FRAME
from pytex.core.frames import ReferenceFrame
from pytex.core.lattice import Lattice, Phase
from pytex.core.parent_reconstruction import default_relationship_catalog
from pytex.core.symmetry import SymmetrySpec
from pytex.core.transformation import OrientationRelationship
from tests.unit.test_or_characterization import _fcc_bcc, _planted_pairs

# -- Phase ---------------------------------------------------------------------------------


def _nickel() -> Phase:
    return builtin_phase("ni_fcc").to_phase()


def _bare_phase(**changes: Any) -> Phase:
    """A phase with no space-group object, so its stamps stand on their own."""

    fields: dict[str, Any] = {
        "name": "bare cubic",
        "lattice": Lattice(3.5, 3.5, 3.5, 90.0, 90.0, 90.0, crystal_frame=CRYSTAL_FRAME),
        "symmetry": SymmetrySpec.from_point_group("m-3m", reference_frame=CRYSTAL_FRAME),
        "crystal_frame": CRYSTAL_FRAME,
    }
    fields.update(changes)
    return Phase(**fields)


def _other_crystal_frame() -> ReferenceFrame:
    return ReferenceFrame(
        name="other crystal",
        domain=CRYSTAL_FRAME.domain,
        axes=CRYSTAL_FRAME.axes,
        handedness=CRYSTAL_FRAME.handedness,
    )


def test_a_phase_refuses_a_frame_outside_the_crystal_domain() -> None:
    with pytest.raises(ValueError, match="crystal_frame must belong to the crystal domain"):
        dataclasses.replace(_nickel(), crystal_frame=SPECIMEN_FRAME)


def test_a_phase_refuses_a_symmetry_of_another_crystal_frame() -> None:
    symmetry = SymmetrySpec.from_point_group("m-3m", reference_frame=_other_crystal_frame())
    with pytest.raises(ValueError, match=r"symmetry\.reference_frame must match"):
        _bare_phase(symmetry=symmetry)


def test_a_phase_refuses_a_unit_cell_of_another_lattice() -> None:
    nickel = _nickel()
    other = Lattice(3.6, 3.6, 3.6, 90.0, 90.0, 90.0, crystal_frame=nickel.crystal_frame)
    with pytest.raises(ValueError, match=r"unit_cell\.lattice must match Phase\.lattice"):
        dataclasses.replace(nickel, lattice=other)


def test_a_phase_refuses_a_number_that_disagrees_with_its_space_group() -> None:
    with pytest.raises(ValueError, match=r"space_group_number must match Phase\.space_group"):
        dataclasses.replace(_nickel(), space_group_number=224)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"space_group_symbol": ""}, r"space_group_symbol must be non-empty when provided"),
        ({"space_group_number": 0}, r"space_group_number must lie in the interval \[1, 230\]"),
        ({"space_group_number": 231}, r"space_group_number must lie in the interval \[1, 230\]"),
        ({"chemical_formula": ""}, r"chemical_formula must be non-empty when provided"),
    ],
)
def test_a_phase_refuses_an_empty_or_impossible_stamp(changes: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _bare_phase(**changes)


def test_a_phase_reports_its_frames_before_its_stamps() -> None:
    symmetry = SymmetrySpec.from_point_group("m-3m", reference_frame=_other_crystal_frame())
    with pytest.raises(ValueError, match=r"symmetry\.reference_frame"):
        _bare_phase(symmetry=symmetry, space_group_number=0, chemical_formula="")


def test_a_phase_reports_a_space_group_disagreement_before_an_impossible_stamp() -> None:
    with pytest.raises(ValueError, match=r"must match Phase\.space_group\.number"):
        dataclasses.replace(_nickel(), space_group_number=231, chemical_formula="")


@pytest.mark.parametrize("symbol", ["2/m", "m"])
def test_phase_refuses_wrong_monoclinic_setting(symbol: str) -> None:
    # A c-axis half-turn sends c to c - 2 c_x e_x. The mirror gives its negative.
    # Both have a nonintegral a component. The mirror has no nonidentity rotation.
    lattice = Lattice(5, 6, 7, 90, 100, 90, crystal_frame=CRYSTAL_FRAME)
    assert 0.48 < -2 * 7 * np.cos(np.deg2rad(100)) / 5 < 0.49
    with pytest.raises(ValueError, match=r"Phase\.symmetry.*lattice"):
        _bare_phase(lattice=lattice, symmetry=SymmetrySpec.from_point_group(symbol))


@pytest.mark.parametrize(("symbol", "axis"), [("2/m11", 0), ("12/m1", 1), ("2/m", 2)])
def test_phase_half_turn_preserves_only_the_unique_edge(symbol: str, axis: int) -> None:
    angles = [90, 90, 90]
    angles[axis] = 100
    lattice = Lattice(5, 6, 7, *angles, crystal_frame=CRYSTAL_FRAME)
    phase = _bare_phase(lattice=lattice, symmetry=SymmetrySpec.from_point_group(symbol))
    basis = lattice.direct_basis().matrix
    expected = -basis.copy()
    expected[:, axis] *= -1
    assert any(np.allclose(op @ basis, expected) for op in phase.symmetry.operators)


def test_phase_threefold_about_cubic_body_diagonal_and_json_setting() -> None:
    # Right-handed frame with z along [111]. A third turn cycles the cube edges.
    setting = np.column_stack((
        np.array([1, -1, 0]) / np.sqrt(2),
        np.array([1, 1, -2]) / np.sqrt(6),
        np.ones(3) / np.sqrt(3),
    ))
    symmetry = SymmetrySpec.from_point_group("3", setting_rotation=setting)
    phase = _bare_phase(symmetry=symmetry)
    payload = to_json_contract(phase)
    restored = from_json_contract(payload)
    cycle = np.eye(3)[:, [1, 2, 0]]
    assert any(np.allclose(op, cycle) for op in restored.symmetry.operators)
    # A canonical threefold around z cannot preserve this same cubic basis.
    payload["symmetry"] = to_json_contract(SymmetrySpec.from_point_group("3"))
    with pytest.raises(ValueError, match=r"Phase\.symmetry.*lattice"):
        from_json_contract(payload)


def test_phase_allows_small_cell_rounding_without_changing_the_measurement() -> None:
    # A quarter turn maps a onto (a/b) b and b onto -(b/a) a.
    symmetry = SymmetrySpec.from_point_group("4")
    rounded = Lattice(4, 4.00036, 6, 90, 90, 90, crystal_frame=CRYSTAL_FRAME)
    assert _bare_phase(lattice=rounded, symmetry=symmetry).lattice.b == 4.00036
    outside = dataclasses.replace(rounded, b=4.00044)
    with pytest.raises(ValueError, match=r"Phase\.symmetry.*lattice"):
        _bare_phase(lattice=outside, symmetry=symmetry)
    # A lower-symmetry group need not exchange unequal edges.
    _bare_phase(lattice=outside, symmetry=SymmetrySpec.from_point_group("222"))


# -- the OR characterization ---------------------------------------------------------------


def _pairs() -> tuple[Any, Any]:
    parent, child = _fcc_bcc()
    ks = OrientationRelationship.from_kurdjumov_sachs_correspondence(
        parent_phase=parent, child_phase=child
    )
    return _planted_pairs(ks, variant_indices=(1, 2))


def test_the_characterization_needs_a_pair() -> None:
    parents, children = _pairs()
    with pytest.raises(ValueError, match="requires at least one pair"):
        characterize_orientation_relationship(parents[:0], children[:0])


def test_the_characterization_needs_a_phase_on_each_side() -> None:
    parents, children = _pairs()
    with pytest.raises(ValueError, match="requires both orientation sets to carry a phase"):
        characterize_orientation_relationship(parents, dataclasses.replace(children, phase=None))


def test_the_characterization_needs_a_positive_statement_count() -> None:
    parents, children = _pairs()
    with pytest.raises(ValueError, match="max_statements must be at least 1"):
        characterize_orientation_relationship(parents, children, max_statements=0)


def test_a_catalog_object_is_read_as_its_relationships() -> None:
    parents, children = _pairs()
    catalog = default_relationship_catalog(
        parent_phase=parents.phase, child_phase=children.phase
    )
    assert catalog is not None
    given = characterize_orientation_relationship(parents, children, catalog=catalog)
    default = characterize_orientation_relationship(parents, children)
    assert given.catalog_names == default.catalog_names
    assert given.best_catalog_name == default.best_catalog_name == "kurdjumov_sachs"


def test_an_empty_catalog_names_no_relationship() -> None:
    parents, children = _pairs()
    report = characterize_orientation_relationship(parents, children, catalog=())
    assert report.catalog_names == ()
    assert report.best_catalog_name is None
    assert report.best_catalog_deviation_deg == np.inf
    assert report.margin_deg == np.inf
