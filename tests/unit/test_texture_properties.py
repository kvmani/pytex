"""Laws every kernel ODF and its pole figures obey (quality program Q2.5).

Expected values are mathematical identities, never prior program output:

* every SO(3) kernel equals its character series
  ``K(omega) = sum_l A_l sin((2l + 1) omega / 2) / sin(omega / 2)`` and, with
  ``A_0 = 1``, integrates to one under the normalized Haar measure
  ``(2 / pi) sin^2(omega / 2) d omega`` (Bunge 1982, ch. 4; Hielscher 2013);
* the density is a class function of the symmetry: ``f(t g s) = f(g)`` for
  every crystal operation ``s`` and every specimen operation ``t``;
* the m.r.d. density has mean one over SO(3), and the pole figure, scaled by
  the random-texture response, has mean one over the sphere;
* the density is linear in the weights, so a mixture is the weighted mean of
  its parts;
* turning the specimen by ``Q`` turns the density and every pole figure by
  ``Q``: ``f'(Q g) = f(g)`` and ``P'(Q y) = P(y)``;
* a pole figure of a full ``{hkl}`` family does not depend on which member
  names it, and with Friedel's law it is centrosymmetric, ``P(-y) = P(y)``.

The integrals are Monte Carlo means over Haar-uniform samples, checked against
six standard errors of the same sample: a convention error (the factor
``|G_c|`` that evaluating only the nearest symmetry copy produced before
2026-12-28) is hundreds of standard errors away.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.integrate import quad

from pytex import (
    ODF,
    CrystalPlane,
    FrameDomain,
    Handedness,
    KernelSpec,
    Lattice,
    MillerIndex,
    OrientationSet,
    Phase,
    ReferenceFrame,
    SymmetrySpec,
)
from pytex.core.quaternions import (
    matrices_to_quaternions,
    quaternions_multiply,
    quaternions_to_matrices,
)
from pytex.texture.kernels import (
    AbelPoissonKernel,
    DeLaValleePoussinKernel,
    GaussianSO3Kernel,
)
from pytex.texture.models import random_pole_density
from tests.hypothesis_budget import examples

CRYSTAL = ReferenceFrame(
    name="crystal", domain=FrameDomain.CRYSTAL, axes=("a", "b", "c"), handedness=Handedness.RIGHT
)
SPECIMEN = ReferenceFrame(
    name="specimen",
    domain=FrameDomain.SPECIMEN,
    axes=("x", "y", "z"),
    handedness=Handedness.RIGHT,
)

_LATTICES = {
    "m-3m": (3.6, 3.6, 3.6, 90.0, 90.0, 90.0),
    "6/mmm": (2.95, 2.95, 4.68, 90.0, 90.0, 120.0),
    "-3m": (4.91, 4.91, 5.40, 90.0, 90.0, 120.0),
    "4/mmm": (3.3, 3.3, 5.1, 90.0, 90.0, 90.0),
    "mmm": (3.0, 4.0, 5.0, 90.0, 90.0, 90.0),
    # A b-unique cell needs the b-unique setting: the bare symbol 2/m is c-unique in PyTex.
    "12/m1": (5.0, 6.0, 7.0, 90.0, 100.0, 90.0),
}
_GROUPS = st.sampled_from(sorted(_LATTICES))
_SEEDS = st.integers(min_value=0, max_value=2**32 - 1)
_KERNEL_NAMES = ("de_la_vallee_poussin", "gaussian", "abel_poisson")


def _phase(point_group: str) -> Phase:
    symmetry = SymmetrySpec.from_point_group(point_group, reference_frame=CRYSTAL)
    lattice = Lattice(*_LATTICES[point_group], crystal_frame=CRYSTAL)
    return Phase(name=point_group, lattice=lattice, symmetry=symmetry, crystal_frame=CRYSTAL)


def _unit_quaternions(rng: np.random.Generator, count: int) -> np.ndarray:
    # Normalized Gaussian 4-vectors are Haar-uniform on SO(3).
    q = rng.normal(size=(count, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _unit_vectors(rng: np.random.Generator, count: int) -> np.ndarray:
    v = rng.normal(size=(count, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _set(quaternions: np.ndarray, phase: Phase) -> OrientationSet:
    return OrientationSet.from_quaternions(
        quaternions, crystal_frame=CRYSTAL, specimen_frame=SPECIMEN, phase=phase
    )


def _odf(
    rng: np.random.Generator,
    phase: Phase,
    *,
    kernel: str = "de_la_vallee_poussin",
    halfwidth_deg: float = 20.0,
    specimen_symmetry: SymmetrySpec | None = None,
    support: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> ODF:
    if support is None:
        support = _unit_quaternions(rng, int(rng.integers(1, 6)))
    if weights is None:
        weights = rng.uniform(0.2, 3.0, size=len(support))
    return ODF.from_orientations(
        _set(support, phase),
        weights=weights,
        kernel=KernelSpec(name=kernel, halfwidth_deg=halfwidth_deg),
        specimen_symmetry=specimen_symmetry,
    )


def _pole(phase: Phase, indices: tuple[int, int, int]) -> CrystalPlane:
    return CrystalPlane(miller=MillerIndex(list(indices), phase=phase), phase=phase)


def _assert_mean_is_one(samples: np.ndarray) -> None:
    standard_error = float(samples.std(ddof=1) / np.sqrt(samples.size))
    assert abs(float(samples.mean()) - 1.0) <= 6.0 * standard_error + 1e-3


# --- kernels ---------------------------------------------------------------


@settings(max_examples=examples(12), deadline=None)
@given(
    st.sampled_from([DeLaValleePoussinKernel, GaussianSO3Kernel, AbelPoissonKernel]),
    st.floats(min_value=6.0, max_value=45.0),
)
def test_a_kernel_is_its_character_series_and_integrates_to_one(
    kernel_type: type, halfwidth_deg: float
) -> None:
    kernel = kernel_type(halfwidth_deg)
    coefficients = kernel.chebyshev_coefficients(600)
    assert coefficients[0] == pytest.approx(1.0, abs=1e-14)
    omega = np.linspace(0.02, np.pi - 0.02, 41)
    orders = np.arange(coefficients.size)[:, None]
    characters = np.sin((2 * orders + 1) * omega / 2.0) / np.sin(omega / 2.0)
    series = coefficients @ characters
    values = kernel.evaluate(omega)
    peak = float(kernel.evaluate(np.array([0.0]))[0])
    np.testing.assert_allclose(series, values, atol=1e-8 * peak)
    # Half the peak at the halfwidth: the definition of the halfwidth.
    half = float(kernel.evaluate(np.array([np.deg2rad(halfwidth_deg)]))[0])
    assert half == pytest.approx(0.5 * peak, rel=1e-6)
    integral, _ = quad(
        lambda angle: float(kernel.evaluate(np.array([angle]))[0])
        * (2.0 / np.pi)
        * np.sin(angle / 2.0) ** 2,
        0.0,
        np.pi,
        points=[np.deg2rad(halfwidth_deg)],
        limit=400,
    )
    assert integral == pytest.approx(1.0, abs=1e-7)


# --- the density -----------------------------------------------------------


@settings(max_examples=examples(15), deadline=None)
@given(_SEEDS, _GROUPS, st.booleans(), st.sampled_from(_KERNEL_NAMES))
def test_the_density_is_a_class_function_of_the_symmetry(
    seed: int, point_group: str, orthorhombic_specimen: bool, kernel: str
) -> None:
    rng = np.random.default_rng(seed)
    phase = _phase(point_group)
    specimen_symmetry = (
        SymmetrySpec.from_point_group("mmm", reference_frame=SPECIMEN)
        if orthorhombic_specimen
        else None
    )
    odf = _odf(rng, phase, kernel=kernel, specimen_symmetry=specimen_symmetry)
    query = _unit_quaternions(rng, 4)
    reference = np.asarray(odf.evaluate(_set(query, phase), normalized=True))
    crystal = matrices_to_quaternions(np.asarray(phase.symmetry.operators))
    for s in crystal:
        turned = quaternions_multiply(query, np.broadcast_to(s, query.shape))
        np.testing.assert_allclose(
            odf.evaluate(_set(turned, phase), normalized=True), reference, rtol=1e-9, atol=1e-12
        )
    if specimen_symmetry is not None:
        specimen = matrices_to_quaternions(np.asarray(specimen_symmetry.operators))
        for t in specimen:
            turned = quaternions_multiply(np.broadcast_to(t, query.shape), query)
            np.testing.assert_allclose(
                odf.evaluate(_set(turned, phase), normalized=True),
                reference,
                rtol=1e-9,
                atol=1e-12,
            )


@settings(max_examples=examples(8), deadline=None)
@given(_SEEDS, _GROUPS, st.booleans(), st.sampled_from(_KERNEL_NAMES))
def test_the_density_has_mean_one_over_orientation_space(
    seed: int, point_group: str, orthorhombic_specimen: bool, kernel: str
) -> None:
    rng = np.random.default_rng(seed)
    phase = _phase(point_group)
    specimen_symmetry = (
        SymmetrySpec.from_point_group("mmm", reference_frame=SPECIMEN)
        if orthorhombic_specimen
        else None
    )
    odf = _odf(
        rng,
        phase,
        kernel=kernel,
        halfwidth_deg=float(rng.uniform(15.0, 30.0)),
        specimen_symmetry=specimen_symmetry,
    )
    samples = np.asarray(odf.evaluate(_set(_unit_quaternions(rng, 20_000), phase), normalized=True))
    assert np.all(samples >= 0.0)
    _assert_mean_is_one(samples)


@settings(max_examples=examples(15), deadline=None)
@given(_SEEDS, _GROUPS, st.floats(min_value=0.05, max_value=0.95))
def test_a_mixture_is_the_weighted_mean_of_its_parts(
    seed: int, point_group: str, fraction: float
) -> None:
    rng = np.random.default_rng(seed)
    phase = _phase(point_group)
    first_support, second_support = _unit_quaternions(rng, 3), _unit_quaternions(rng, 2)
    first_weights = rng.uniform(0.2, 3.0, size=3)
    second_weights = rng.uniform(0.2, 3.0, size=2)
    first = _odf(rng, phase, support=first_support, weights=first_weights)
    second = _odf(rng, phase, support=second_support, weights=second_weights)
    mixture = _odf(
        rng,
        phase,
        support=np.concatenate([first_support, second_support]),
        weights=np.concatenate(
            [
                fraction * first_weights / first_weights.sum(),
                (1.0 - fraction) * second_weights / second_weights.sum(),
            ]
        ),
    )
    query = _set(_unit_quaternions(rng, 6), phase)
    expected = fraction * np.asarray(first.evaluate(query, normalized=True)) + (
        1.0 - fraction
    ) * np.asarray(second.evaluate(query, normalized=True))
    np.testing.assert_allclose(mixture.evaluate(query, normalized=True), expected, rtol=1e-10)
    # Scaling every weight changes nothing: the weights are normalized.
    scaled = _odf(rng, phase, support=first_support, weights=7.5 * first_weights)
    np.testing.assert_allclose(
        scaled.evaluate(query, normalized=True), first.evaluate(query, normalized=True), rtol=1e-12
    )


@settings(max_examples=examples(15), deadline=None)
@given(_SEEDS, _GROUPS)
def test_turning_the_specimen_turns_the_density_and_the_pole_figure(
    seed: int, point_group: str
) -> None:
    rng = np.random.default_rng(seed)
    phase = _phase(point_group)
    support = _unit_quaternions(rng, int(rng.integers(1, 5)))
    weights = rng.uniform(0.2, 3.0, size=len(support))
    turn = _unit_quaternions(rng, 1)
    original = _odf(rng, phase, support=support, weights=weights)
    turned = _odf(
        rng,
        phase,
        support=quaternions_multiply(np.broadcast_to(turn, support.shape), support),
        weights=weights,
    )
    query = _unit_quaternions(rng, 5)
    np.testing.assert_allclose(
        turned.evaluate(
            _set(quaternions_multiply(np.broadcast_to(turn, query.shape), query), phase),
            normalized=True,
        ),
        original.evaluate(_set(query, phase), normalized=True),
        rtol=1e-9,
        atol=1e-12,
    )
    directions = _unit_vectors(rng, 12)
    rotation = quaternions_to_matrices(turn)[0]
    pole = _pole(phase, (1, 1, 1))
    np.testing.assert_allclose(
        turned.evaluate_pole_density(pole, directions @ rotation.T),
        original.evaluate_pole_density(pole, directions),
        rtol=1e-9,
        atol=1e-12,
    )


# --- pole figures ----------------------------------------------------------

_POLES = {
    "m-3m": [(1, 1, 1), (2, 0, 0), (2, 2, 0)],
    "6/mmm": [(0, 0, 2), (1, 0, 0), (1, 0, 1)],
    "-3m": [(1, 0, 4), (1, 1, 0), (0, 0, 6)],
    "4/mmm": [(1, 0, 1), (1, 1, 0), (0, 0, 2)],
    "mmm": [(1, 1, 1), (2, 0, 0), (0, 2, 0)],
    "12/m1": [(1, 1, 0), (0, 1, 1), (1, 0, 1)],
}


@settings(max_examples=examples(8), deadline=None)
@given(_SEEDS, _GROUPS, st.integers(min_value=0, max_value=2), st.booleans())
def test_a_scaled_pole_figure_has_mean_one_over_the_sphere(
    seed: int, point_group: str, which: int, antipodal: bool
) -> None:
    rng = np.random.default_rng(seed)
    phase = _phase(point_group)
    halfwidth = float(rng.uniform(15.0, 30.0))
    odf = _odf(rng, phase, halfwidth_deg=halfwidth)
    pole = _pole(phase, _POLES[point_group][which])
    response = odf.evaluate_pole_density(pole, _unit_vectors(rng, 20_000), antipodal=antipodal)
    kernel = KernelSpec(name="de_la_vallee_poussin", halfwidth_deg=halfwidth)
    _assert_mean_is_one(np.asarray(response) / random_pole_density(kernel, antipodal=antipodal))


@settings(max_examples=examples(15), deadline=None)
@given(_SEEDS, _GROUPS, st.integers(min_value=0, max_value=2))
def test_a_family_pole_figure_ignores_which_member_names_it(
    seed: int, point_group: str, which: int
) -> None:
    rng = np.random.default_rng(seed)
    phase = _phase(point_group)
    odf = _odf(rng, phase)
    indices = np.asarray(_POLES[point_group][which], dtype=np.float64)
    directions = _unit_vectors(rng, 10)
    reference = odf.evaluate_pole_density(_pole(phase, tuple(int(v) for v in indices)), directions)
    # Every symmetry operation maps the Miller indices of a plane to those of
    # an equivalent plane; the operators act on Cartesian crystal vectors, so
    # the indices transform by the metric (reciprocal basis) of the lattice.
    reciprocal = np.asarray(phase.lattice.reciprocal_basis().matrix)
    for operator in np.asarray(phase.symmetry.operators):
        image = np.linalg.solve(reciprocal, operator @ reciprocal @ indices)
        rounded = np.round(image)
        assert np.allclose(image, rounded, atol=1e-9)
        member = _pole(phase, tuple(int(v) for v in rounded))
        np.testing.assert_allclose(
            odf.evaluate_pole_density(member, directions), reference, rtol=1e-9, atol=1e-12
        )


@settings(max_examples=examples(15), deadline=None)
@given(_SEEDS, _GROUPS, st.integers(min_value=0, max_value=2))
def test_friedel_pole_figures_are_centrosymmetric(
    seed: int, point_group: str, which: int
) -> None:
    rng = np.random.default_rng(seed)
    phase = _phase(point_group)
    odf = _odf(rng, phase)
    pole = _pole(phase, _POLES[point_group][which])
    directions = _unit_vectors(rng, 10)
    folded = odf.evaluate_pole_density(pole, directions, antipodal=True)
    np.testing.assert_allclose(
        odf.evaluate_pole_density(pole, -directions, antipodal=True), folded, rtol=1e-9, atol=1e-12
    )
    # The fold is the mean of the h and -h responses.
    raw = odf.evaluate_pole_density(pole, directions)
    opposite = odf.evaluate_pole_density(pole, -directions)
    np.testing.assert_allclose(folded, 0.5 * (raw + opposite), rtol=1e-9, atol=1e-12)


def _rotation_taking(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """A unit quaternion turning unit vector ``source`` onto unit vector ``target``."""

    axis = np.cross(source, target)
    sine, cosine = float(np.linalg.norm(axis)), float(source @ target)
    if sine < 1e-12:
        perpendicular = np.cross(source, [1.0, 0.0, 0.0])
        if np.linalg.norm(perpendicular) < 1e-6:
            perpendicular = np.cross(source, [0.0, 1.0, 0.0])
        axis, angle = perpendicular / np.linalg.norm(perpendicular), (0.0 if cosine > 0 else np.pi)
    else:
        axis, angle = axis / sine, float(np.arctan2(sine, cosine))
    return np.concatenate([[np.cos(angle / 2.0)], np.sin(angle / 2.0) * axis])


@settings(max_examples=examples(10), deadline=None)
@given(
    _SEEDS,
    st.sampled_from(["m-3m", "6/mmm", "mmm"]),
    st.sampled_from((*_KERNEL_NAMES, "von_mises_fisher")),
    st.floats(min_value=10.0, max_value=40.0),
)
def test_a_pole_figure_is_the_fibre_mean_of_the_density(
    seed: int, point_group: str, kernel: str, halfwidth_deg: float
) -> None:
    # The fundamental equation of texture analysis: the m.r.d. pole density at
    # y is the mean of the m.r.d. orientation density over the fibre of
    # orientations taking h to y, and, with Friedel's law, to -y (Bunge 1982,
    # eq. 4.2). It ties the pole figure to the ODF it came from, whatever the
    # kernel: a pole response that is not the kernel's Radon transform fails it.
    rng = np.random.default_rng(seed)
    phase = _phase(point_group)
    odf = _odf(rng, phase, kernel=kernel, halfwidth_deg=halfwidth_deg)
    indices = _POLES[point_group][0]
    pole = _pole(phase, indices)
    normal = np.asarray(phase.lattice.reciprocal_basis().matrix) @ np.asarray(indices, float)
    normal /= np.linalg.norm(normal)
    spins = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False)
    directions = _unit_vectors(rng, 3)
    spec = KernelSpec(name=kernel, halfwidth_deg=halfwidth_deg)
    measured = odf.evaluate_pole_density(pole, directions, antipodal=True)
    measured = np.asarray(measured) / random_pole_density(spec, antipodal=True)
    for direction, value in zip(directions, measured, strict=True):
        means = []
        for target in (direction, -direction):
            onto = _rotation_taking(normal, target)
            spin = np.column_stack(
                [np.cos(spins / 2.0), np.sin(spins / 2.0)[:, None] * target[None, :]]
            )
            fibre = quaternions_multiply(spin, np.broadcast_to(onto, spin.shape))
            means.append(float(np.mean(odf.evaluate(_set(fibre, phase), normalized=True))))
        assert value == pytest.approx(float(np.mean(means)), rel=1e-6, abs=1e-9)
