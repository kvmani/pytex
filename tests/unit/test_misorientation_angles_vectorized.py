from __future__ import annotations

import numpy as np
import pytest

from pytex import (
    FrameDomain,
    Handedness,
    Misorientation,
    Orientation,
    OrientationSet,
    ReferenceFrame,
    Rotation,
    SymmetrySpec,
)
from pytex.core._orientation_kernels import (
    _align_quaternions_to_common_branch,
    _certified_single_branch_row_sums,
    _disorientation_medoid_index,
    _disorientation_scalar_projection,
    _exact_pair_angle_row_sums,
    _group_minimum_nonidentity_angle,
    _reduced_pair_disorientation_angles,
)
from pytex.core.misorientation_distribution import _haar_uniform_quaternions
from pytex.core.orientation import (
    matrices_to_quaternions,
    quaternions_from_axes_angles,
    quaternions_multiply,
    quaternions_to_matrices,
)


def _frames() -> tuple[ReferenceFrame, ReferenceFrame]:
    crystal = ReferenceFrame(
        name="crystal",
        domain=FrameDomain.CRYSTAL,
        axes=("a", "b", "c"),
        handedness=Handedness.RIGHT,
    )
    specimen = ReferenceFrame(
        name="specimen",
        domain=FrameDomain.SPECIMEN,
        axes=("x", "y", "z"),
        handedness=Handedness.RIGHT,
    )
    return crystal, specimen


def _brute_force(
    left: OrientationSet, right: OrientationSet, *, symmetry_aware: bool
) -> np.ndarray:
    angles = np.empty((len(left), len(right)), dtype=np.float64)
    for i, qa in enumerate(left.quaternions):
        oa = Orientation(
            Rotation(qa),
            crystal_frame=left.crystal_frame,
            specimen_frame=left.specimen_frame,
            symmetry=left.symmetry,
        )
        for j, qb in enumerate(right.quaternions):
            ob = Orientation(
                Rotation(qb),
                crystal_frame=right.crystal_frame,
                specimen_frame=right.specimen_frame,
                symmetry=right.symmetry,
            )
            angles[i, j] = oa.distance_to(ob, symmetry_aware=symmetry_aware)
    return angles


@pytest.mark.parametrize("symmetry_aware", [True, False])
def test_vectorized_matches_per_pair_reference(symmetry_aware: bool) -> None:
    crystal, specimen = _frames()
    symmetry = SymmetrySpec.from_point_group("m-3m", reference_frame=crystal)
    left = OrientationSet.from_quaternions(
        _haar_uniform_quaternions(11, np.random.default_rng(4)),
        crystal_frame=crystal,
        specimen_frame=specimen,
        symmetry=symmetry,
    )
    right = OrientationSet.from_quaternions(
        _haar_uniform_quaternions(9, np.random.default_rng(5)),
        crystal_frame=crystal,
        specimen_frame=specimen,
        symmetry=symmetry,
    )
    fast = left.misorientation_angles_to(right, symmetry_aware=symmetry_aware)
    reference = _brute_force(left, right, symmetry_aware=symmetry_aware)
    np.testing.assert_allclose(fast, reference, atol=1e-10)


def test_symmetry_equivalents_measure_zero() -> None:
    crystal, specimen = _frames()
    symmetry = SymmetrySpec.from_point_group("m-3m", reference_frame=crystal)
    base = OrientationSet.from_quaternions(
        Rotation.identity().quaternion[None, :],
        crystal_frame=crystal,
        specimen_frame=specimen,
        symmetry=symmetry,
    )
    # a 90-degree rotation about <001> is a cubic symmetry operator
    equivalent = OrientationSet.from_quaternions(
        Rotation.from_axis_angle(np.array([0.0, 0.0, 1.0]), np.pi / 2.0).quaternion[None, :],
        crystal_frame=crystal,
        specimen_frame=specimen,
        symmetry=symmetry,
    )
    angle = base.misorientation_angles_to(equivalent)
    assert angle.shape == (1, 1)
    assert angle[0, 0] == pytest.approx(0.0, abs=1e-9)


def test_frame_mismatch_is_rejected() -> None:
    crystal, specimen = _frames()
    other_specimen = ReferenceFrame(
        name="other",
        domain=FrameDomain.SPECIMEN,
        axes=("x", "y", "z"),
        handedness=Handedness.RIGHT,
    )
    left = OrientationSet.from_quaternions(
        Rotation.identity().quaternion[None, :], crystal_frame=crystal, specimen_frame=specimen
    )
    right = OrientationSet.from_quaternions(
        Rotation.identity().quaternion[None, :],
        crystal_frame=crystal,
        specimen_frame=other_specimen,
    )
    with pytest.raises(ValueError, match="specimen frame"):
        left.misorientation_angles_to(right)


def _matrix_reference_angles(
    relative_matrices: np.ndarray,
    left_operators: np.ndarray,
    right_operators: np.ndarray,
) -> np.ndarray:
    """Trace-based ``min over S_l, S_r of angle(S_l M S_r^T)``.

    Deliberately written the slow, obvious way: it is the specification the
    quaternion/GEMM kernel in ``pytex.core.orientation`` must reproduce.
    """

    angles = np.empty(relative_matrices.shape[0], dtype=np.float64)
    for index, matrix in enumerate(relative_matrices):
        best = np.inf
        for left in left_operators:
            for right in right_operators:
                trace = np.trace(left @ matrix @ right.T)
                best = min(best, float(np.arccos(np.clip((trace - 1.0) * 0.5, -1.0, 1.0))))
        angles[index] = best
    return angles


def _random_rotation_matrices(count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return quaternions_to_matrices(_haar_uniform_quaternions(count, rng))


@pytest.mark.parametrize(
    ("left_group", "right_group"),
    [
        ("m-3m", "m-3m"),
        ("6/mmm", "6/mmm"),
        ("mmm", "mmm"),
        ("-3m", "-3m"),
        ("1", "1"),
        ("m-3m", "6/mmm"),
    ],
)
def test_reduced_disorientation_kernel_matches_trace_reference(
    left_group: str, right_group: str
) -> None:
    crystal, _ = _frames()
    left_operators = SymmetrySpec.from_point_group(left_group, reference_frame=crystal).operators
    right_operators = SymmetrySpec.from_point_group(right_group, reference_frame=crystal).operators
    matrices = _random_rotation_matrices(24, seed=17)

    fast = _reduced_pair_disorientation_angles(matrices, left_operators, right_operators)
    reference = _matrix_reference_angles(matrices, left_operators, right_operators)

    np.testing.assert_allclose(fast, reference, atol=1e-11)


def test_scalar_projection_deduplicates_redundant_operator_pairs() -> None:
    """Only ``|a . q|`` matters, so sign-equal functionals are dropped.

    For same-phase cubic symmetry the 24 x 24 operator pairs collapse to 24
    distinct rows. This is what makes the symmetry reduction cheap, so it is
    pinned rather than left as an implementation detail.

    The full 4x4 conjugation of each surviving pair is returned alongside, and
    must be deduplicated in step with the rows: the reduction finds the winning
    pair from the scalar rows and then reads its angle off that pair's whole
    quaternion, so a row and an action that disagreed about which pair they
    describe would give the right winner and the wrong angle.
    """

    crystal, _ = _frames()
    operators = SymmetrySpec.from_point_group("m-3m", reference_frame=crystal).operators
    projection, actions = _disorientation_scalar_projection(operators, operators)

    assert projection.shape == (24, 4)
    assert actions.shape == (24, 4, 4)
    np.testing.assert_allclose(actions[:, 0, :], projection, atol=0.0)


def test_medoid_resolves_exact_ties_to_the_lowest_index() -> None:
    """A symmetric cluster has no unique medoid; the choice must be stable.

    Two members placed symmetrically about a centre have identical total
    disorientation, so the representative may not be decided by summation
    order, BLAS build or machine.
    """

    crystal, specimen = _frames()
    symmetry = SymmetrySpec.from_point_group("m-3m", reference_frame=crystal)
    axis = np.array([0.0, 0.0, 1.0])
    quaternions = np.stack(
        [
            Rotation.from_axis_angle(axis, -np.deg2rad(2.0)).quaternion,
            Rotation.identity().quaternion,
            Rotation.from_axis_angle(axis, np.deg2rad(2.0)).quaternion,
        ]
    )
    members = OrientationSet.from_quaternions(
        quaternions, crystal_frame=crystal, specimen_frame=specimen, symmetry=symmetry
    )

    # Index 1 is the unique centre here.
    assert _disorientation_medoid_index(members) == 1

    # Drop the centre: indices 0 and 1 are now exactly tied, and the lower wins.
    tied = members.subset(np.array([0, 2]))
    assert _disorientation_medoid_index(tied) == 0


def test_medoid_is_independent_of_block_size() -> None:
    crystal, specimen = _frames()
    symmetry = SymmetrySpec.from_point_group("m-3m", reference_frame=crystal)
    members = OrientationSet.from_quaternions(
        _haar_uniform_quaternions(40, np.random.default_rng(9)),
        crystal_frame=crystal,
        specimen_frame=specimen,
        symmetry=symmetry,
    )

    unblocked = _disorientation_medoid_index(members, max_pairs_per_block=10_000_000)
    blocked = _disorientation_medoid_index(members, max_pairs_per_block=41)

    assert unblocked == blocked


def _clustered_set(
    count: int,
    spread_deg: float,
    point_group: str,
    *,
    seed: int,
) -> OrientationSet:
    """A grain-like cluster whose members are stored on scrambled symmetry branches.

    A measurement reports whichever symmetry branch its indexing landed on, so
    a routine that folds the branches must be exercised against that, not
    against a set someone already tidied.
    """

    crystal, specimen = _frames()
    symmetry = SymmetrySpec.from_point_group(point_group, reference_frame=crystal)
    rng = np.random.default_rng(seed)
    centre = _haar_uniform_quaternions(1, rng)
    axes = rng.normal(size=(count, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    angles = np.deg2rad(rng.uniform(0.0, spread_deg, size=count))
    quaternions = quaternions_multiply(centre, quaternions_from_axes_angles(axes, angles))
    operator_quaternions = matrices_to_quaternions(symmetry.operators)
    branch = rng.integers(0, operator_quaternions.shape[0], size=count)
    quaternions = quaternions_multiply(quaternions, operator_quaternions[branch])
    quaternions *= np.where(rng.random(count) < 0.5, -1.0, 1.0)[:, None]
    return OrientationSet.from_quaternions(
        quaternions, crystal_frame=crystal, specimen_frame=specimen, symmetry=symmetry
    )


@pytest.mark.parametrize("point_group", ["m-3m", "6/mmm", "4/mmm", "mmm", "-1"])
@pytest.mark.parametrize("spread_deg", [0.0, 5.0, 20.0, 60.0, 180.0])
def test_certified_single_branch_row_sums_match_the_full_group_search(
    point_group: str, spread_deg: float
) -> None:
    """The fast medoid path must be exact, not merely close.

    Where the certificate holds the row sums must equal the full-group search
    to the accuracy ``arccos`` itself allows near zero; where it does not hold
    the fast path must decline rather than answer, and the medoid index must be
    the same either way.
    """

    members = _clustered_set(64, spread_deg, point_group, seed=len(point_group) * 101 + 7)
    quaternions = np.asarray(members.quaternions, dtype=np.float64)
    operators = members.symmetry.operators

    exact = _exact_pair_angle_row_sums(quaternions, operators, max_pairs_per_block=4_000_000)
    fast = _certified_single_branch_row_sums(quaternions, operators, max_pairs_per_block=4_000_000)

    if spread_deg == 0.0:
        # One orientation repeated: every total is zero, so there is nothing to
        # compare and nothing to choose between. The representative comes from
        # the degeneracy rule, tested separately.
        assert _disorientation_medoid_index(members) == 0
        return
    if fast is not None:
        # Each pair angle carries the arccos endpoint noise, about 2e-8 rad,
        # and the signs do not conspire across a row.
        assert np.abs(fast - exact).max() < 1e-6
    assert _disorientation_medoid_index(members) == int(
        np.flatnonzero(exact <= exact.min() + 1e-9 * max(abs(exact.min()), 1.0))[0]
    )


def test_certificate_declines_a_cluster_spanning_the_symmetry_angle() -> None:
    """A set too spread to certify must fall back, not answer from one branch."""

    crystal, _specimen = _frames()
    operators = SymmetrySpec.from_point_group("m-3m", reference_frame=crystal).operators
    scattered = _haar_uniform_quaternions(32, np.random.default_rng(3))

    assert (
        _certified_single_branch_row_sums(scattered, operators, max_pairs_per_block=4_000_000)
        is None
    )


def test_group_minimum_nonidentity_angle_is_the_smallest_proper_rotation() -> None:
    """The certificate constant is a property of the group, and must be read off it."""

    crystal, _specimen = _frames()
    for point_group, expected_deg in (("m-3m", 90.0), ("6/mmm", 60.0), ("mmm", 180.0)):
        operators = SymmetrySpec.from_point_group(point_group, reference_frame=crystal).operators
        assert np.isclose(np.rad2deg(_group_minimum_nonidentity_angle(operators)), expected_deg)

    triclinic = SymmetrySpec.from_point_group("-1", reference_frame=crystal).operators
    assert not np.isfinite(_group_minimum_nonidentity_angle(triclinic))


def test_aligning_to_a_common_branch_preserves_the_orientations() -> None:
    """Folding branches may only change the representative, never the rotation."""

    crystal, _specimen = _frames()
    symmetry = SymmetrySpec.from_point_group("m-3m", reference_frame=crystal)
    operator_quaternions = matrices_to_quaternions(symmetry.operators)
    original = _haar_uniform_quaternions(16, np.random.default_rng(11))

    aligned = _align_quaternions_to_common_branch(original, operator_quaternions)

    relative = quaternions_multiply(original * np.array([1.0, -1.0, -1.0, -1.0]), aligned)
    equivalent = np.abs(relative @ operator_quaternions.T).max(axis=1)
    assert np.allclose(equivalent, 1.0)


def test_a_cluster_of_one_repeated_orientation_answers_with_the_lowest_index() -> None:
    """Where the totals are all zero, the choice must be a definition, not dust.

    Every member of such a set is equally central, so no arithmetic can single
    one out; letting the residue of the summation decide would make a grain's
    reference orientation a property of the machine that computed it.
    """

    crystal, specimen = _frames()
    symmetry = SymmetrySpec.from_point_group("m-3m", reference_frame=crystal)
    single = _haar_uniform_quaternions(1, np.random.default_rng(2))
    operator_quaternions = matrices_to_quaternions(symmetry.operators)
    rng = np.random.default_rng(6)
    branch = rng.integers(0, operator_quaternions.shape[0], size=200)
    repeated = quaternions_multiply(single, operator_quaternions[branch])
    members = OrientationSet.from_quaternions(
        repeated, crystal_frame=crystal, specimen_frame=specimen, symmetry=symmetry
    )

    assert _disorientation_medoid_index(members) == 0
    # And it stays 0 however the members were shuffled or blocked.
    shuffled = members.subset(rng.permutation(200).astype(np.int64))
    assert _disorientation_medoid_index(shuffled, max_pairs_per_block=97) == 0


def test_a_real_separation_is_not_swallowed_by_the_tie_band() -> None:
    """The tie rule breaks ties; it may not overrule a member that is genuinely central."""

    crystal, specimen = _frames()
    symmetry = SymmetrySpec.from_point_group("m-3m", reference_frame=crystal)
    axis = np.array([0.0, 0.0, 1.0])
    # Index 0 sits at one end, index 1 at the centre of the three.
    quaternions = np.stack(
        [
            Rotation.from_axis_angle(axis, np.deg2rad(-3.0)).quaternion,
            Rotation.from_axis_angle(axis, np.deg2rad(0.2)).quaternion,
            Rotation.from_axis_angle(axis, np.deg2rad(3.0)).quaternion,
            Rotation.from_axis_angle(axis, np.deg2rad(3.1)).quaternion,
        ]
    )
    members = OrientationSet.from_quaternions(
        quaternions, crystal_frame=crystal, specimen_frame=specimen, symmetry=symmetry
    )

    assert _disorientation_medoid_index(members) == 1


@pytest.mark.parametrize("point_group", ["m-3m", "6/mmm", "mmm", "-1"])
@pytest.mark.parametrize("outliers", [1, 5, 40])
@pytest.mark.parametrize("outlier_first", [False, True])
def test_core_and_outlier_row_sums_match_the_full_group_search(
    point_group: str, outliers: int, outlier_first: bool
) -> None:
    """A tight grain with stray members keeps exact totals without a full search.

    A mis-indexed pixel or an absorbed twin defeats the whole-set certificate;
    the split path must still reproduce the full-group row sums for every
    member, including when the stray member is the first one (the branch
    reference of the whole-set alignment), and must pick the same medoid.
    """

    from pytex.core._orientation_kernels import (
        _common_branch_and_spread,
        _core_and_outlier_row_sums,
    )

    rng = np.random.default_rng(len(point_group) * 31 + outliers)
    members = _clustered_set(120, 4.0, point_group, seed=outliers * 7 + 3)
    quaternions = np.asarray(members.quaternions, dtype=np.float64).copy()
    stray = _haar_uniform_quaternions(outliers, rng)
    positions = rng.choice(quaternions.shape[0], size=outliers, replace=False)
    if outlier_first:
        positions[0] = 0
    quaternions[positions] = stray
    operators = members.symmetry.operators
    aligned, _spread, certificate = _common_branch_and_spread(quaternions, operators)

    exact = _exact_pair_angle_row_sums(quaternions, operators, max_pairs_per_block=4_000_000)
    for block in (4_000_000, 333):
        split = _core_and_outlier_row_sums(
            quaternions, aligned, operators, certificate, max_pairs_per_block=block
        )
        assert np.abs(split - exact).max() < 1e-6
    rebuilt = OrientationSet.from_quaternions(
        quaternions,
        crystal_frame=members.crystal_frame,
        specimen_frame=members.specimen_frame,
        symmetry=members.symmetry,
    )
    expected = int(np.flatnonzero(exact <= exact.min() + 1e-9 * max(abs(exact.min()), 1.0))[0])
    chosen = _disorientation_medoid_index(rebuilt)
    assert exact[chosen] <= exact[expected] * (1.0 + 1e-9) + 1e-9


@pytest.mark.parametrize("point_group", ["m-3m", "6/mmm", "-1"])
@pytest.mark.parametrize("spread_deg", [1.0, 10.0])
@pytest.mark.parametrize("seed", [0, 1])
def test_trimed_medoid_matches_the_full_row_sums(
    point_group: str, spread_deg: float, seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pruned medoid search returns exactly the member the full sums pick."""

    import pytex.core._orientation_kernels as orientation_module

    members = _clustered_set(1500, spread_deg, point_group, seed=seed)
    monkeypatch.setattr(orientation_module, "_TRIMED_MIN_COUNT", 10**9)
    expected = _disorientation_medoid_index(members)
    monkeypatch.setattr(orientation_module, "_TRIMED_MIN_COUNT", 2)
    assert _disorientation_medoid_index(members) == expected


def test_trimed_medoid_keeps_the_lowest_index_among_exact_ties(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mirror-image members tie exactly; the pruning must not skip the lower one."""

    import pytex.core._orientation_kernels as orientation_module

    crystal, specimen = _frames()
    rng = np.random.default_rng(3)
    axes = rng.normal(size=(400, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    angles = np.deg2rad(rng.uniform(0.5, 3.0, size=400))
    # q and its inverse are equally far from every member of the set, so the
    # set {q_k, conj(q_k)} has tied totals in mirror pairs and no member at
    # the identity: the medoid is decided by the lowest-index rule.
    half = quaternions_from_axes_angles(axes, angles)
    quaternions = np.concatenate([half * np.array([1.0, -1.0, -1.0, -1.0]), half])
    members = OrientationSet.from_quaternions(
        quaternions,
        crystal_frame=crystal,
        specimen_frame=specimen,
        symmetry=SymmetrySpec.from_point_group("m-3m", reference_frame=crystal),
    )
    monkeypatch.setattr(orientation_module, "_TRIMED_MIN_COUNT", 10**9)
    totals = members.misorientation_angles_to(members).sum(axis=1)
    expected = _disorientation_medoid_index(members)
    mirror = (expected + 400) % 800
    assert totals[mirror] == pytest.approx(totals[expected], rel=1e-12)
    assert expected < mirror
    monkeypatch.setattr(orientation_module, "_TRIMED_MIN_COUNT", 2)
    assert _disorientation_medoid_index(members) == expected


def _exchange_reduced(quaternion: np.ndarray, symmetry: SymmetrySpec) -> Misorientation:
    return Misorientation(
        rotation=Rotation(quaternion), left_symmetry=symmetry, right_symmetry=symmetry
    ).disorientation(grain_exchange=True)


@pytest.mark.parametrize(
    ("point_group", "azimuth_limit_deg"),
    [("m-3m", None), ("6/mmm", 30.0), ("4/mmm", 45.0), ("mmm", 90.0)],
)
def test_grain_exchange_puts_the_axis_in_the_conventional_sector(
    point_group: str, azimuth_limit_deg: float | None
) -> None:
    """With grain exchange the axis lies in the textbook sector and m, m^-1 agree."""

    crystal, _ = _frames()
    symmetry = SymmetrySpec.from_point_group(point_group, reference_frame=crystal)
    rng = np.random.default_rng(17)
    for quaternion in _haar_uniform_quaternions(150, rng):
        reduced = _exchange_reduced(quaternion, symmetry)
        inverse = _exchange_reduced(quaternion * np.array([1.0, -1.0, -1.0, -1.0]), symmetry)
        np.testing.assert_allclose(
            reduced.rotation.quaternion, inverse.rotation.quaternion, atol=1e-9
        )
        plain = Misorientation(
            rotation=Rotation(quaternion), left_symmetry=symmetry, right_symmetry=symmetry
        ).disorientation()
        assert reduced.angle_deg == pytest.approx(plain.angle_deg, abs=1e-9)
        _, x, y, z = reduced.rotation.quaternion
        if azimuth_limit_deg is None:
            assert x >= y - 1e-9 and y >= z - 1e-9 and z >= -1e-9
        else:
            assert z >= -1e-9
            assert -1e-9 <= np.degrees(np.arctan2(y, x)) <= azimuth_limit_deg + 1e-9


def test_grain_exchange_reports_sigma3_about_111() -> None:
    """60 degrees about [1 1 -1] is the Sigma-3 twin; the reported axis is [111]."""

    crystal, _ = _frames()
    symmetry = SymmetrySpec.from_point_group("m-3m", reference_frame=crystal)
    axis = np.array([1.0, 1.0, -1.0]) / np.sqrt(3.0)
    twin = quaternions_from_axes_angles(axis[None, :], np.deg2rad([60.0]))[0]
    reduced = _exchange_reduced(twin, symmetry)
    assert reduced.angle_deg == pytest.approx(60.0, abs=1e-9)
    np.testing.assert_allclose(reduced.rotation.axis, np.full(3, 1.0 / np.sqrt(3.0)), atol=1e-9)


def test_grain_exchange_is_refused_for_an_interphase_misorientation() -> None:
    crystal, _ = _frames()
    misorientation = Misorientation(
        rotation=Rotation(np.array([1.0, 0.0, 0.0, 0.0])),
        left_symmetry=SymmetrySpec.from_point_group("m-3m", reference_frame=crystal),
        right_symmetry=SymmetrySpec.from_point_group("6/mmm", reference_frame=crystal),
    )
    with pytest.raises(ValueError, match="grain_exchange"):
        misorientation.disorientation(grain_exchange=True)
