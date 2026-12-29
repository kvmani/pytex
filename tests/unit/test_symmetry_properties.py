"""Laws of crystal symmetry that hold in every setting (quality program Q2.2).

``test_point_groups.py`` and ``test_point_group_settings.py`` check each group
against International Tables in its named settings. These tests check laws that
hold for *any* orientation of the symmetry elements, a general
``setting_rotation`` included, and for any orientations of the crystals:

* the stored rotations and the full point group are groups (closure, identity,
  inverses, proper orthogonality) of the order International Tables gives;
* turning the setting turns everything with it: the operators are conjugated,
  and the reduction of a direction in the interior of the fundamental sector
  rotates with the setting (on a boundary two members qualify and either is
  correct); the reduction always returns a member of the sector;
* the Laue class adds exactly ``-M`` for each improper ``M``, and is its own
  Laue class;
* a disorientation angle does not depend on which symmetry-equivalent
  description of either crystal is used, nor on their order; and
* projecting an orientation into the fundamental region is idempotent and
  does not depend on the equivalent description it starts from.

Expected values are group-theoretic identities and International Tables group
orders (ITA Vol. A, Table 10.1.2.2), never prior program output.
"""

from __future__ import annotations

import numpy as np
from hypothesis import example, given, settings
from hypothesis import strategies as st

from pytex.core import (
    FrameDomain,
    Handedness,
    Orientation,
    ReferenceFrame,
    Rotation,
    SymmetrySpec,
)
from pytex.core.point_groups import (
    all_point_group_symbols,
    normalize_point_group_symbol,
    point_group_setting_symbols,
)
from tests.hypothesis_budget import examples

CRYSTAL = ReferenceFrame(
    name="crystal", domain=FrameDomain.CRYSTAL, axes=("a", "b", "c"), handedness=Handedness.RIGHT
)
SPECIMEN = ReferenceFrame(
    name="specimen", domain=FrameDomain.SPECIMEN, axes=("x", "y", "z"),
    handedness=Handedness.RIGHT,
)

# Order of each crystallographic point group (ITA Vol. A, Table 10.1.2.2).
FULL_ORDER = {
    "1": 1, "-1": 2, "2": 2, "m": 2, "2/m": 4, "222": 4, "mm2": 4, "mmm": 8,
    "4": 4, "-4": 4, "4/m": 8, "422": 8, "4mm": 8, "-42m": 8, "4/mmm": 16,
    "3": 3, "-3": 6, "32": 6, "3m": 6, "-3m": 12,
    "6": 6, "-6": 6, "6/m": 12, "622": 12, "6mm": 12, "-6m2": 12, "6/mmm": 24,
    "23": 12, "m-3": 24, "432": 24, "-43m": 24, "m-3m": 48,
}
SYMBOLS = all_point_group_symbols()
SETTING_SYMBOLS = sorted({v for s in SYMBOLS for v in point_group_setting_symbols(s)})

_component = st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False)
_quaternions = st.tuples(_component, _component, _component, _component).filter(
    lambda q: float(np.linalg.norm(q)) > 0.1
)


def _rotation(q: tuple[float, float, float, float]) -> Rotation:
    return Rotation(quaternion=np.asarray(q) / np.linalg.norm(q))


# The library's own operator-set tolerance: a setting within 1e-8 (largest entry
# difference) of a named one is reported as that named setting, whose operators
# are then exact (symmetry._setting_symbol_for).
_ATOL = 1e-8


def _within(members: np.ndarray, group: np.ndarray) -> bool:
    """Whether every matrix in ``members`` equals some matrix of ``group`` to ``_ATOL``.

    Compared by distance, not by rounded keys: an entry near a rounding boundary
    (``-5e-9``) would round to ``-1e-8`` in one set and to ``0`` in the other.
    """

    distances = np.max(np.abs(members[:, None] - group[None, :]), axis=(2, 3))
    return bool(np.all(distances.min(axis=1) <= _ATOL))


def _same_set(left: np.ndarray, right: np.ndarray) -> bool:
    """Equal as sets: a list may repeat a member (``-improper`` repeats rotations)."""

    return _within(left, right) and _within(right, left)


def _assert_group(operators: np.ndarray, order: int, *, proper: bool) -> None:
    assert len(operators) == order
    separations = np.max(np.abs(operators[:, None] - operators[None, :]), axis=(2, 3))
    np.fill_diagonal(separations, np.inf)
    assert np.min(separations) > 1e-6, "operators repeat"
    identity = np.eye(3)
    np.testing.assert_allclose(np.einsum("nij,nkj->nik", operators, operators),
                               np.broadcast_to(identity, operators.shape), atol=1e-12)
    determinants = np.linalg.det(operators)
    if proper:
        np.testing.assert_allclose(determinants, 1.0, atol=1e-12)
    else:
        np.testing.assert_allclose(np.abs(determinants), 1.0, atol=1e-12)
    assert _within(identity[None], operators)
    products = np.einsum("aij,bjk->abik", operators, operators).reshape(-1, 3, 3)
    assert _within(products, operators), "not closed under composition"
    assert _within(np.swapaxes(operators, 1, 2), operators), "not closed under inversion"


def _spec(symbol: str, q: tuple[float, float, float, float] | None = None) -> SymmetrySpec:
    setting = None if q is None else _rotation(q).as_matrix()
    return SymmetrySpec.from_point_group(symbol, reference_frame=CRYSTAL, setting_rotation=setting)


@settings(max_examples=examples(60))
@given(st.sampled_from(SETTING_SYMBOLS), _quaternions)
def test_rotations_and_full_group_are_groups_of_the_tabulated_order_in_any_setting(
    symbol: str, q: tuple[float, float, float, float]
) -> None:
    spec = _spec(symbol, q)
    full = FULL_ORDER[normalize_point_group_symbol(spec.point_group)]
    improper = full // len(spec.operators)
    assert improper in (1, 2)
    _assert_group(np.asarray(spec.operators), full // improper, proper=True)
    _assert_group(np.asarray(spec.point_group_operators), full, proper=False)
    assert spec.order == len(spec.operators)


@settings(max_examples=examples(60))
@given(st.sampled_from(SYMBOLS), _quaternions)
def test_a_new_setting_conjugates_every_operator(
    symbol: str, q: tuple[float, float, float, float]
) -> None:
    base = _spec(symbol)
    turn = _rotation(q).as_matrix()
    turned = _spec(symbol, q)
    expected_rotations = turn @ np.asarray(base.operators) @ turn.T
    expected_full = turn @ np.asarray(base.point_group_operators) @ turn.T
    assert _same_set(np.asarray(turned.operators), expected_rotations)
    assert _same_set(np.asarray(turned.point_group_operators), expected_full)


@settings(max_examples=examples(60))
@given(st.sampled_from(SYMBOLS), _quaternions, _quaternions)
# Found by the explore profile: a direction 1e-9 from the two-fold axis.
@example("2", (0.0, 0.0, 0.0, 1.0), (0.0, 1e-9, 1.0, 0.0))
def test_reducing_a_direction_commutes_with_turning_the_setting(
    symbol: str, q: tuple[float, float, float, float], v: tuple[float, float, float, float]
) -> None:
    base = _spec(symbol)
    turned = _spec(symbol, q)
    turn = _rotation(q).as_matrix()
    direction = np.asarray(v[:3])
    if np.linalg.norm(direction) < 0.1:
        direction = np.array([0.3, -0.5, 0.8])
    direction = direction / np.linalg.norm(direction)
    reduced_base = base.reduce_vector_to_fundamental_sector(direction)
    reduced_turned = turned.reduce_vector_to_fundamental_sector(turn @ direction)
    # The reduction returns a member of the sector (with the same tolerance the
    # membership test applies, on the boundary too).
    assert base.vector_in_fundamental_sector(reduced_base)
    assert turned.vector_in_fundamental_sector(reduced_turned)
    # Inside the sector the representative is unique, so it turns with the
    # setting. On a boundary two members qualify and either is correct.
    margin = float(np.min(base.fundamental_sector().edge_normals @ reduced_base))
    if margin > 1e-6:
        np.testing.assert_allclose(reduced_turned, turn @ reduced_base, atol=1e-9)
    # Reduction is idempotent and stays in the antipodal orbit of the input.
    np.testing.assert_allclose(
        turned.reduce_vector_to_fundamental_sector(reduced_turned), reduced_turned, atol=1e-12
    )
    # family_vectors merges members that agree to 8 decimals (a direction within
    # 1e-8 of a symmetry axis has near-coincident images), so membership is
    # tested at that granularity.
    orbit = turned.family_vectors(turn @ direction, antipodal=True)
    assert np.min(np.linalg.norm(orbit - reduced_turned, axis=1)) < 1e-7


@settings(max_examples=examples(40))
@given(st.sampled_from(SETTING_SYMBOLS), _quaternions)
# Found by the explore profile: a setting 6e-9 from a named one, which the
# Laue class snaps to, and entries at a rounding boundary.
@example("-3", (0.0, 0.0, 0.5, 1e-9))
def test_the_laue_class_adds_minus_m_for_each_improper_m(
    symbol: str, q: tuple[float, float, float, float]
) -> None:
    spec = _spec(symbol, q)
    full = np.asarray(spec.point_group_operators)
    improper = full[np.linalg.det(full) < 0]
    expected_rotations = np.concatenate([np.asarray(spec.operators), -improper])
    laue = spec.laue_symmetry()
    assert _same_set(np.asarray(laue.operators), expected_rotations)
    assert _same_set(np.asarray(laue.point_group_operators), np.concatenate([full, -full]))
    # The Laue class of a Laue class is itself. Its setting may be the
    # conventional one of the same group (test_point_group_settings pins that
    # choice), so the operators are compared, not the setting matrices.
    assert laue.laue_symmetry() == laue


def _orientation(rotation: Rotation, symmetry: SymmetrySpec) -> Orientation:
    return Orientation(
        rotation=rotation, crystal_frame=CRYSTAL, specimen_frame=SPECIMEN, symmetry=symmetry
    )


_GROUPS_FOR_ORIENTATIONS = ["m-3m", "-43m", "6/mmm", "-6m2", "4/mmm", "-3m", "mmm", "12/m1", "-1"]


@settings(max_examples=examples(40))
@given(
    st.sampled_from(_GROUPS_FOR_ORIENTATIONS),
    _quaternions,
    _quaternions,
    _quaternions,
    st.integers(min_value=0, max_value=47),
    st.integers(min_value=0, max_value=47),
)
def test_disorientation_ignores_the_equivalent_description_and_the_order(
    symbol: str,
    setting: tuple[float, float, float, float],
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
    i: int,
    j: int,
) -> None:
    spec = _spec(symbol, setting)
    operators = np.asarray(spec.operators)
    s1 = Rotation.from_matrix(operators[i % len(operators)])
    s2 = Rotation.from_matrix(operators[j % len(operators)])
    g1, g2 = _rotation(first), _rotation(second)
    reference = _orientation(g1, spec).misorientation_to(_orientation(g2, spec)).angle_deg
    relabelled = (
        _orientation(g1.compose(s1), spec)
        .misorientation_to(_orientation(g2.compose(s2), spec))
        .angle_deg
    )
    swapped = _orientation(g2, spec).misorientation_to(_orientation(g1, spec)).angle_deg
    assert abs(relabelled - reference) < 1e-7
    assert abs(swapped - reference) < 1e-7
    raw = _orientation(g1, spec).misorientation_to(
        _orientation(g2, spec), reduce_by_symmetry=False
    ).angle_deg
    assert reference <= raw + 1e-9


@settings(max_examples=examples(40))
@given(st.sampled_from(["432", "m-3m", "-43m"]), _quaternions, _quaternions)
def test_cubic_disorientations_respect_mackenzies_bound(
    symbol: str, first: tuple[float, float, float, float], second: tuple[float, float, float, float]
) -> None:
    # Mackenzie (1958), Biometrika 45, 229: the largest cubic (432) disorientation
    # is 62.80 degrees, reached about <1 (sqrt2 - 1) (sqrt2 - 1)>... and equal for
    # every group whose rotation subgroup is 432; -43m has rotation group 23,
    # whose bound (90.0 degrees) is larger.
    spec = _spec(symbol)
    angle = _orientation(_rotation(first), spec).misorientation_to(
        _orientation(_rotation(second), spec)
    ).angle_deg
    bound = 62.7994 if spec.proper_point_group == "432" else 90.0
    assert angle <= bound + 1e-6


@settings(max_examples=examples(40))
@given(st.sampled_from(_GROUPS_FOR_ORIENTATIONS), _quaternions, _quaternions,
       st.integers(min_value=0, max_value=47))
# Found by the explore profile: an orbit of two half turns, whose representative
# used to depend on the sign of the rounding noise in w (test_quaternion_hemisphere).
@example("12/m1", (1.0, 1.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0), 1)
def test_projection_to_the_fundamental_region_is_canonical_and_idempotent(
    symbol: str,
    setting: tuple[float, float, float, float],
    q: tuple[float, float, float, float],
    i: int,
) -> None:
    spec = _spec(symbol, setting)
    operators = np.asarray(spec.operators)
    g = _rotation(q)
    equivalent = g.compose(Rotation.from_matrix(operators[i % len(operators)]))
    projected = _orientation(g, spec).project_to_fundamental_region()
    from_equivalent = _orientation(equivalent, spec).project_to_fundamental_region()
    again = projected.project_to_fundamental_region()
    np.testing.assert_allclose(again.as_matrix(), projected.as_matrix(), atol=1e-9)
    np.testing.assert_allclose(from_equivalent.as_matrix(), projected.as_matrix(), atol=1e-9)
    # The representative describes the same crystal: zero disorientation.
    assert _orientation(g, spec).misorientation_to(projected).angle_deg < 1e-6


def test_a_direction_on_the_equator_is_in_the_sector_the_reduction_chose() -> None:
    # Found by the reduction property above: with antipodal equivalence the
    # membership test folded a direction by the exact sign of its component
    # along the pole (-1e-38 here) and then refused the folded vector, although
    # the reduction, testing both signs with the 1e-8 tolerance, returned it.
    turned = _spec("2", (0.0, 0.0, 0.0, 1.0))  # a half turn about z
    for direction in ([0.0, -1.0, -1e-38], [0.0, 1.0, 1e-38], [1.0, 0.0, -1e-20]):
        reduced = turned.reduce_vector_to_fundamental_sector(direction)
        assert turned.vector_in_fundamental_sector(reduced)
        assert turned.vector_in_fundamental_sector(-reduced)
