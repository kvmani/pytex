"""The canonical quaternion hemisphere, and the half turns that exposed it.

``q`` and ``-q`` are the same rotation, and every componentwise comparison of
quaternions (fundamental-region representatives and their keys, misorientation
reduction, grain means, axis-angle output) first picks one of the two. The rule
used to be "negate when ``w < 0``", judged exactly. For a half turn ``w`` is
zero, so its computed sign is rounding noise (``+1e-17`` in one description,
``-1e-16`` in another), and two descriptions of one orientation could reach two
different representatives. The explore profile of the symmetry properties found
this for ``12/m1`` in a turned setting. The rule now resolves the tie on
``x``, then ``y``, then ``z``, judged at the 12-decimal resolution of the keys.
"""

from __future__ import annotations

import numpy as np
import pytest

from pytex.core import (
    FrameDomain,
    Handedness,
    Misorientation,
    Orientation,
    OrientationSet,
    ReferenceFrame,
    Rotation,
    SymmetrySpec,
)
from pytex.core.quaternions import (
    CANONICAL_HEMISPHERE_DECIMALS,
    canonical_quaternions,
    quaternions_to_axes_angles,
)

CRYSTAL = ReferenceFrame(
    name="crystal", domain=FrameDomain.CRYSTAL, axes=("a", "b", "c"), handedness=Handedness.RIGHT
)
SPECIMEN = ReferenceFrame(
    name="specimen",
    domain=FrameDomain.SPECIMEN,
    axes=("x", "y", "z"),
    handedness=Handedness.RIGHT,
)


def _unit(q: tuple[float, float, float, float]) -> np.ndarray:
    array = np.asarray(q, dtype=np.float64)
    return array / np.linalg.norm(array)


def test_two_descriptions_of_one_half_turn_get_one_sign() -> None:
    # The same half turn about [1 0 1], computed twice: once as q, once as -q,
    # both with a scalar part of +1e-17 (its sign is noise, so it need not flip
    # with the rest). The old exact test negated neither and kept two signs.
    first = np.array([1e-17, 0.7071067811865476, 0.0, 0.7071067811865476])
    second = np.array([1e-17, -0.7071067811865476, 0.0, -0.7071067811865476])
    canonical = canonical_quaternions(np.stack([first, second]))
    np.testing.assert_allclose(canonical[0], canonical[1], atol=1e-15)
    assert canonical[0, 1] > 0.0


def test_noise_in_a_vector_component_does_not_decide_the_sign() -> None:
    # A half turn about [0 3 4], as q and as -q, whose x is noise as well as its
    # w: the sign is decided by y, the first component that is not zero to 12
    # decimals. Deciding on the first component that is exactly non-zero (x,
    # +1e-17 in both) kept both signs.
    first = np.array([1e-17, 1e-17, 0.6, 0.8])
    second = np.array([1e-17, 1e-17, -0.6, -0.8])
    canonical = canonical_quaternions(np.stack([first, second]))
    np.testing.assert_allclose(canonical[0], canonical[1], atol=1e-15)
    assert canonical[0, 2] == pytest.approx(0.6)


def test_away_from_half_turns_the_rule_is_w_positive() -> None:
    rng = np.random.default_rng(7)
    quaternions = rng.normal(size=(500, 4))
    quaternions /= np.linalg.norm(quaternions, axis=1, keepdims=True)
    canonical = canonical_quaternions(quaternions)
    assert np.all(canonical[:, 0] > 0.0)
    signs = np.sign(quaternions[:, 0])[:, None]
    np.testing.assert_allclose(canonical, quaternions * signs, atol=1e-15)
    np.testing.assert_allclose(canonical_quaternions(-quaternions), canonical, atol=1e-15)
    np.testing.assert_allclose(canonical_quaternions(canonical), canonical, atol=0.0)


def test_the_tie_is_judged_at_the_resolution_of_the_keys() -> None:
    # A scalar part that rounds to zero at 12 decimals is a tie; one that does
    # not keeps the w > 0 rule. The keys cannot tell 4e-13 from zero.
    assert CANONICAL_HEMISPHERE_DECIMALS == 12
    tied = canonical_quaternions(np.array([[4e-13, -1.0, 0.0, 0.0]]))[0]
    assert tied[1] == pytest.approx(1.0) and tied[0] == pytest.approx(-4e-13)
    kept = canonical_quaternions(np.array([[6e-13, -1.0, 0.0, 0.0]]))[0]
    assert kept[0] > 0.0 and kept[1] == pytest.approx(-1.0)


def test_a_half_turn_has_one_axis_and_an_angle_of_exactly_pi() -> None:
    # Three descriptions of one half turn about [0 3 4]; the second and third
    # have a positive scalar part of noise size, so the old rule kept their
    # opposite axis.
    axes, angles = quaternions_to_axes_angles(
        np.array([[1e-17, 0.0, 0.6, 0.8], [1e-17, 0.0, -0.6, -0.8], [4e-13, 0.0, -0.6, -0.8]])
    )
    np.testing.assert_allclose(axes, [[0.0, 0.6, 0.8]] * 3, atol=1e-15)
    assert np.all(angles <= np.pi)
    np.testing.assert_allclose(angles, np.pi, atol=1e-12)


def test_the_representations_module_still_offers_the_function() -> None:
    from pytex.core.representations import canonical_quaternions as moved

    assert moved is canonical_quaternions


# The case the explore profile found: 12/m1 turned by the quaternion (1, 1, 0, 1),
# and an orientation g whose orbit holds two half turns. Projecting g and its
# equivalent g.s used to return each unchanged, two representatives of one class.
_SETTING = Rotation(quaternion=_unit((1.0, 1.0, 0.0, 1.0))).as_matrix()
_MONOCLINIC = SymmetrySpec.from_point_group("12/m1", reference_frame=CRYSTAL,
                                             setting_rotation=_SETTING)
_G = Rotation(quaternion=_unit((0.0, 1.0, 0.0, 1.0)))


def _descriptions() -> list[Rotation]:
    operators = np.asarray(_MONOCLINIC.operators)
    return [_G.compose(Rotation.from_matrix(operator)) for operator in operators]


def _orientation(rotation: Rotation) -> Orientation:
    return Orientation(
        rotation=rotation, crystal_frame=CRYSTAL, specimen_frame=SPECIMEN, symmetry=_MONOCLINIC
    )


def test_both_descriptions_of_the_found_case_are_half_turns() -> None:
    # The premise of the regression: every member of the orbit has w = 0.
    for rotation in _descriptions():
        assert abs(rotation.quaternion[0]) < 1e-15


def test_projection_of_a_half_turn_orbit_is_canonical() -> None:
    projected = [_orientation(r).project_to_fundamental_region() for r in _descriptions()]
    for other in projected[1:]:
        np.testing.assert_allclose(other.as_matrix(), projected[0].as_matrix(), atol=1e-12)
    keys = {_orientation(r).fundamental_region_key() for r in _descriptions()}
    assert len(keys) == 1


def test_the_batched_projection_agrees_with_the_scalar_one() -> None:
    descriptions = _descriptions()
    batch = OrientationSet.from_orientations([_orientation(r) for r in descriptions])
    projected = batch.projected_to_fundamental_region()
    scalar = _orientation(descriptions[0]).project_to_fundamental_region()
    for matrix in projected.as_matrices():
        np.testing.assert_allclose(matrix, scalar.as_matrix(), atol=1e-12)
    keys = batch.exact_fundamental_region_keys()
    np.testing.assert_array_equal(keys[0], keys[1])


def test_the_disorientation_of_a_half_turn_is_canonical() -> None:
    # Two descriptions of one half-turn misorientation under 2 about z: the
    # reduction must return one rotation for both. It enumerates the whole
    # double coset from matrices, so it was not caught out before; this guards
    # the reduction now that it shares the hemisphere rule.
    two = SymmetrySpec.from_point_group("2", reference_frame=CRYSTAL)
    half_turn = Rotation(quaternion=np.array([1e-17, 0.7071067811865476, 0.0,
                                              0.7071067811865476]))
    equivalent = half_turn.compose(Rotation.from_matrix(np.asarray(two.operators)[1]))
    reduced = [
        Misorientation(rotation=rotation, left_symmetry=two, right_symmetry=two).disorientation()
        for rotation in (half_turn, equivalent)
    ]
    np.testing.assert_allclose(
        reduced[0].rotation.as_matrix(), reduced[1].rotation.as_matrix(), atol=1e-12
    )
