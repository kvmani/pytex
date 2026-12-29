"""Single-crystal stiffness and diffraction elastic constants (DECs).

Private part of :mod:`pytex.diffraction.xrd_residual_stress`, which re-exports
its public names.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from pytex.core.lattice import Phase
from pytex.core.notation import format_miller_indices
from pytex.diffraction._residual_stress_geometry import (
    _CITATION_WELZEL,
    DEC_MODELS,
    SINGLE_CRYSTAL_STIFFNESS_GPA,
    DecModel,
)
from pytex.properties.tensors import StiffnessTensor


def single_crystal_stiffness(material: str) -> StiffnessTensor:
    """Return the tabulated single-crystal stiffness of a named material.

    Parameters
    ----------
    material
        A key of :data:`SINGLE_CRYSTAL_STIFFNESS_GPA`, e.g. ``"fe_bcc"``.

    Returns
    -------
    StiffnessTensor
        In GPa, in the crystal Cartesian frame of
        :meth:`pytex.core.lattice.Lattice.direct_basis`.

    Raises
    ------
    KeyError
        For a material that is not tabulated; the message lists those that are.
    """

    try:
        system, constants = SINGLE_CRYSTAL_STIFFNESS_GPA[material]
    except KeyError:
        known = ", ".join(sorted(SINGLE_CRYSTAL_STIFFNESS_GPA))
        raise KeyError(f"No tabulated stiffness for {material!r}; known: {known}.") from None
    if system == "cubic":
        return StiffnessTensor.cubic(*constants)
    return StiffnessTensor.hexagonal(*constants)


# ---------------------------------------------------------------------------
# Diffraction elastic constants
# ---------------------------------------------------------------------------

_MANDEL_PAIRS: tuple[tuple[int, int], ...] = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


_MANDEL_WEIGHTS = np.array([1.0, 1.0, 1.0, math.sqrt(2.0), math.sqrt(2.0), math.sqrt(2.0)])


_MANDEL_J = np.zeros((6, 6))


_MANDEL_J[:3, :3] = 1.0 / 3.0


_MANDEL_K = np.eye(6) - _MANDEL_J


def _to_mandel(tensor: np.ndarray) -> np.ndarray:
    """Return the 6x6 Mandel (orthonormal) form of a minor-symmetric rank-4 tensor.

    Mandel form, not Voigt form, because it is the one in which the inverse of
    the matrix is the matrix of the inverse tensor for stiffness and compliance
    alike -- no factors of two to remember, which is where hand-rolled
    micromechanics usually goes wrong.
    """

    matrix = np.empty((6, 6))
    for row, (i, j) in enumerate(_MANDEL_PAIRS):
        for column, (k, m) in enumerate(_MANDEL_PAIRS):
            matrix[row, column] = tensor[i, j, k, m]
    return matrix * np.outer(_MANDEL_WEIGHTS, _MANDEL_WEIGHTS)


def _mandel_dyad(vectors: np.ndarray) -> np.ndarray:
    """Return the Mandel vectors of ``a a`` for unit vectors ``a``, shape ``(..., 6)``."""

    a = np.asarray(vectors, dtype=float)
    return np.stack(
        (
            a[..., 0] ** 2,
            a[..., 1] ** 2,
            a[..., 2] ** 2,
            math.sqrt(2.0) * a[..., 1] * a[..., 2],
            math.sqrt(2.0) * a[..., 0] * a[..., 2],
            math.sqrt(2.0) * a[..., 0] * a[..., 1],
        ),
        axis=-1,
    )


def _isotropic_moduli(mandel: np.ndarray) -> tuple[float, float]:
    """Return ``(3K, 2G)``-type coefficients of the isotropic projection.

    Any rank-4 tensor averaged over all orientations becomes ``a J + b K``,
    with ``J = (1/3) 1 (x) 1`` the spherical and ``K = I - J`` the deviatoric
    projector. ``a = J::T`` and ``b = K::T / 5``. For a stiffness ``a = 3K``
    and ``b = 2G``; for a compliance ``a = 1/(3K)`` and ``b = 1/(2G)``.
    """

    a = float(np.sum(_MANDEL_J * mandel))
    b = float(np.sum(_MANDEL_K * mandel) / 5.0)
    return a, b


def _isotropic_mandel(bulk: float, shear: float) -> np.ndarray:
    return 3.0 * bulk * _MANDEL_J + 2.0 * shear * _MANDEL_K


def kroener_shear_modulus_cubic(c11: float, c12: float, c44: float) -> float:
    """Return the Kroener self-consistent shear modulus of a cubic aggregate.

    Purpose
    -------
    The closed-form check of the general self-consistent iteration used by
    :meth:`DiffractionElasticConstants.from_single_crystal`: for cubic crystals
    the Kroener shear modulus ``G`` is the positive root of

    ``G^3 + alpha G^2 + beta G + gamma = 0``

    with ``alpha = (5 C11 + 4 C12)/8``, ``beta = -C44 (7 C11 - 4 C12)/8`` and
    ``gamma = -C44 (C11 - C12)(C11 + 2 C12)/8``.

    Parameters
    ----------
    c11, c12, c44
        Single-crystal stiffness constants in any consistent unit.

    Returns
    -------
    float
        ``G`` in the unit of the constants.
    """

    alpha = (5.0 * c11 + 4.0 * c12) / 8.0
    beta = -c44 * (7.0 * c11 - 4.0 * c12) / 8.0
    gamma = -c44 * (c11 - c12) * (c11 + 2.0 * c12) / 8.0
    roots = np.roots([1.0, alpha, beta, gamma])
    real = [float(root.real) for root in roots if abs(root.imag) < 1e-9 and root.real > 0.0]
    if len(real) != 1:
        raise ValueError("The Kroener cubic has no unique positive root for these constants.")
    return real[0]


def _kroener_grain_compliance(stiffness_mandel: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Return the Kroener grain strain-per-macro-stress map and the aggregate moduli.

    The self-consistent scheme: a spherical grain of stiffness ``C_g`` in an
    effective isotropic matrix ``C_eff`` strains by ``A_g : epsilon_macro`` with
    ``A_g = (C_g + C*)^-1 : (C_eff + C*)``, where ``C*`` is Hill's constraint
    tensor of a sphere, ``K* = 4G/3`` and ``G* = G (9K + 8G) / (6 (K + 2G))``.
    ``C_eff`` is the orientation average of ``C_g : A_g``, iterated to a fixed
    point from the Hill average. Returns ``A_g : S_eff``.
    """

    compliance = np.linalg.inv(stiffness_mandel)
    voigt_a, voigt_b = _isotropic_moduli(stiffness_mandel)
    reuss_a, reuss_b = _isotropic_moduli(compliance)
    bulk = 0.5 * (voigt_a / 3.0 + 1.0 / (3.0 * reuss_a))
    shear = 0.5 * (voigt_b / 2.0 + 1.0 / (2.0 * reuss_b))
    concentration = np.eye(6)
    for _ in range(500):
        bulk_star = 4.0 * shear / 3.0
        shear_star = shear * (9.0 * bulk + 8.0 * shear) / (6.0 * (bulk + 2.0 * shear))
        constraint = _isotropic_mandel(bulk_star, shear_star)
        effective = _isotropic_mandel(bulk, shear)
        concentration = np.linalg.solve(stiffness_mandel + constraint, effective + constraint)
        new_a, new_b = _isotropic_moduli(stiffness_mandel @ concentration)
        new_bulk, new_shear = new_a / 3.0, new_b / 2.0
        converged = abs(new_bulk - bulk) <= 1e-13 * abs(bulk) and abs(
            new_shear - shear
        ) <= 1e-13 * abs(shear)
        bulk, shear = new_bulk, new_shear
        if converged:
            break
    effective = _isotropic_mandel(bulk, shear)
    bulk_star = 4.0 * shear / 3.0
    shear_star = shear * (9.0 * bulk + 8.0 * shear) / (6.0 * (bulk + 2.0 * shear))
    constraint = _isotropic_mandel(bulk_star, shear_star)
    concentration = np.linalg.solve(stiffness_mandel + constraint, effective + constraint)
    grain: np.ndarray = concentration @ np.linalg.inv(effective)
    return grain, bulk, shear


def _decs_from_grain_map(grain_map: np.ndarray, normal: np.ndarray) -> tuple[float, float]:
    """Return ``(S1, 1/2 S2)`` of a grain strain-per-stress map about a plane normal.

    The grains that diffract have the plane normal ``n`` along the scattering
    vector and every rotation ``omega`` about it. Averaging over ``omega``
    makes the response transversely isotropic about ``n``, so two numbers
    describe it: the strain along ``n`` per unit stress along a perpendicular
    ``t(omega)`` is ``S1``, and per unit stress along ``n`` it is
    ``S1 + 1/2 S2``.
    """

    n = normal / np.linalg.norm(normal)
    helper = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    first = np.cross(n, helper)
    first /= np.linalg.norm(first)
    second = np.cross(n, first)
    # 360 equally spaced angles integrate every trigonometric polynomial of
    # degree below 360 exactly; the integrand here is of degree 4 in omega.
    omega = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    perpendicular = np.cos(omega)[:, None] * first + np.sin(omega)[:, None] * second
    along = _mandel_dyad(n)
    across = _mandel_dyad(perpendicular)
    s1 = float(np.mean(across @ grain_map.T @ along))
    total = float(along @ grain_map @ along)
    return s1, total - s1


@dataclass(frozen=True, slots=True)
class DiffractionElasticConstants:
    """The two constants that turn a lattice strain into a stress.

    Purpose
    -------
    Carry ``S1(hkl)`` and ``1/2 S2(hkl)`` with the model they came from, so a
    reported stress always says which elastic constants it rests on. They are
    reflection-specific for an elastically anisotropic crystal: in ferrite
    ``1/2 S2`` of ``{200}`` is about 40 % larger than that of ``{222}``
    under the Reuss model, and a stress computed with the wrong one is wrong by
    the same factor.

    Attributes
    ----------
    s1_per_tpa : float
        ``S1`` in ``1/TPa`` (``10^-6 / MPa``). Negative for every real
        material: it is the Poisson term ``-nu/E`` of an isotropic solid.
    half_s2_per_tpa : float
        ``1/2 S2`` in ``1/TPa``; ``(1 + nu)/E`` for an isotropic solid. Strictly
        positive.
    model : str
        One of :data:`DEC_MODELS`.
    hkl : tuple of int, optional
        The reflection the constants belong to.
    source : str
        Where the constants came from, in words: the material, the single-crystal
        constants, or "user supplied".
    relative_standard_uncertainty : float
        ``u(S)/S``, applied to both constants independently in the uncertainty
        budget. Zero leaves the elastic constants out of the budget, which is
        a claim that they are exact and should be made knowingly.
    """

    s1_per_tpa: float
    half_s2_per_tpa: float
    model: DecModel = "user"
    hkl: tuple[int, int, int] | None = None
    source: str = "user supplied"
    relative_standard_uncertainty: float = 0.0

    def __post_init__(self) -> None:
        if self.model not in DEC_MODELS:
            raise ValueError(f"DiffractionElasticConstants.model must be one of {DEC_MODELS}.")
        if not (math.isfinite(self.s1_per_tpa) and math.isfinite(self.half_s2_per_tpa)):
            raise ValueError("Diffraction elastic constants must be finite.")
        if self.half_s2_per_tpa <= 0.0:
            raise ValueError("1/2 S2 must be strictly positive (it is 1/(2 G) of the grain).")
        if self.half_s2_per_tpa + 3.0 * self.s1_per_tpa <= 0.0:
            raise ValueError(
                "1/2 S2 + 3 S1 must be positive: it is the compressibility 1/(3K) of the "
                "aggregate, and a negative value describes a material that expands under "
                "pressure."
            )
        if not (
            math.isfinite(self.relative_standard_uncertainty)
            and self.relative_standard_uncertainty >= 0.0
        ):
            raise ValueError("relative_standard_uncertainty must be finite and non-negative.")
        if self.hkl is not None:
            object.__setattr__(self, "hkl", tuple(int(value) for value in self.hkl))

    @classmethod
    def isotropic(
        cls,
        youngs_modulus_gpa: float,
        poisson_ratio: float,
        *,
        hkl: tuple[int, int, int] | None = None,
        relative_standard_uncertainty: float = 0.0,
    ) -> DiffractionElasticConstants:
        """Constants of an elastically isotropic material.

        ``S1 = -nu/E`` and ``1/2 S2 = (1 + nu)/E``: the same for every
        reflection. Adequate for tungsten, which is nearly isotropic, and a
        known approximation for everything else; the Reuss-to-Voigt spread of
        :meth:`from_single_crystal` says by how much.
        """

        if youngs_modulus_gpa <= 0.0:
            raise ValueError("Young's modulus must be positive.")
        if not -1.0 < poisson_ratio < 0.5:
            raise ValueError("Poisson's ratio must lie in (-1, 0.5).")
        scale = 1000.0 / youngs_modulus_gpa
        return cls(
            s1_per_tpa=-poisson_ratio * scale,
            half_s2_per_tpa=(1.0 + poisson_ratio) * scale,
            model="isotropic",
            hkl=hkl,
            source=f"isotropic, E = {youngs_modulus_gpa:g} GPa, nu = {poisson_ratio:g}",
            relative_standard_uncertainty=relative_standard_uncertainty,
        )

    @classmethod
    def from_single_crystal(
        cls,
        stiffness: StiffnessTensor,
        normal: Any,
        *,
        model: Literal["reuss", "voigt", "hill", "kroener"] = "kroener",
        hkl: tuple[int, int, int] | None = None,
        source: str = "single-crystal stiffness",
        relative_standard_uncertainty: float = 0.0,
    ) -> DiffractionElasticConstants:
        """Constants of one reflection of an untextured polycrystal.

        Purpose
        -------
        Compute ``S1(hkl)`` and ``1/2 S2(hkl)`` from single-crystal stiffness
        under a stated grain-interaction model, for any crystal system.

        Method
        ------
        Each model gives the strain of a grain per unit macroscopic stress, a
        rank-4 map ``P_g`` in the crystal frame:

        - **Reuss**: every grain carries the macroscopic stress, ``P_g = S_g``.
          Reflection dependent; the lower bound of stiffness.
        - **Voigt**: every grain carries the macroscopic strain, ``P_g`` is the
          compliance of the Voigt-averaged aggregate. Reflection independent.
        - **Neerfeld-Hill**: the arithmetic mean of the Reuss and Voigt
          constants.
        - **Kroener**: each grain is an Eshelby sphere in the self-consistent
          effective medium; see :func:`_kroener_grain_compliance`. Usually the
          closest of the four to measurement for untextured cubic metals.

        The diffracting grains have the plane normal along the scattering
        vector and every rotation about it; ``P_g`` is averaged over that
        rotation, which leaves the two constants.

        Parameters
        ----------
        stiffness
            Single-crystal stiffness in GPa, in the crystal Cartesian frame.
        normal
            Plane normal of the reflection in that frame, e.g.
            :attr:`pytex.core.lattice.CrystalPlane.normal`. Need not be unit.
        model
            ``"reuss"``, ``"voigt"``, ``"hill"`` or ``"kroener"``.
        hkl, source, relative_standard_uncertainty
            Recorded on the result.
        """

        direction = np.asarray(normal, dtype=float).reshape(3)
        if not np.all(np.isfinite(direction)) or np.linalg.norm(direction) == 0.0:
            raise ValueError("The plane normal must be a finite, non-zero vector.")
        stiffness_mandel = _to_mandel(np.asarray(stiffness.tensor, dtype=float))
        compliance_mandel = np.linalg.inv(stiffness_mandel)
        if model == "reuss":
            s1, half_s2 = _decs_from_grain_map(compliance_mandel, direction)
        elif model == "voigt":
            a, b = _isotropic_moduli(stiffness_mandel)
            s1, half_s2 = _decs_from_grain_map(
                np.linalg.inv(_isotropic_mandel(a / 3.0, b / 2.0)), direction
            )
        elif model == "hill":
            reuss = _decs_from_grain_map(compliance_mandel, direction)
            a, b = _isotropic_moduli(stiffness_mandel)
            voigt = _decs_from_grain_map(
                np.linalg.inv(_isotropic_mandel(a / 3.0, b / 2.0)), direction
            )
            s1, half_s2 = 0.5 * (reuss[0] + voigt[0]), 0.5 * (reuss[1] + voigt[1])
        elif model == "kroener":
            grain, _, _ = _kroener_grain_compliance(stiffness_mandel)
            s1, half_s2 = _decs_from_grain_map(grain, direction)
        else:
            raise ValueError("model must be 'reuss', 'voigt', 'hill' or 'kroener'.")
        return cls(
            s1_per_tpa=1000.0 * s1,
            half_s2_per_tpa=1000.0 * half_s2,
            model=model,
            hkl=hkl,
            source=source,
            relative_standard_uncertainty=relative_standard_uncertainty,
        )

    @classmethod
    def for_reflection(
        cls,
        phase: Phase,
        hkl: tuple[int, int, int],
        stiffness: StiffnessTensor,
        *,
        model: Literal["reuss", "voigt", "hill", "kroener"] = "kroener",
        source: str = "single-crystal stiffness",
        relative_standard_uncertainty: float = 0.0,
    ) -> DiffractionElasticConstants:
        """:meth:`from_single_crystal` with the plane normal resolved from ``(hkl)``.

        The normal goes through the reciprocal basis of ``phase``, which is the
        only correct route outside the cubic system.
        """

        reciprocal = phase.lattice.reciprocal_basis().matrix
        normal = reciprocal @ np.asarray(hkl, dtype=float)
        return cls.from_single_crystal(
            stiffness,
            normal,
            model=model,
            hkl=hkl,
            source=source,
            relative_standard_uncertainty=relative_standard_uncertainty,
        )

    @property
    def youngs_modulus_gpa(self) -> float:
        """The reflection's effective Young's modulus ``1/(S1 + 1/2 S2)``, in GPa."""

        return 1000.0 / (self.s1_per_tpa + self.half_s2_per_tpa)

    @property
    def poisson_ratio(self) -> float:
        """The reflection's effective Poisson ratio ``-S1/(S1 + 1/2 S2)``."""

        return -self.s1_per_tpa / (self.s1_per_tpa + self.half_s2_per_tpa)

    def with_uncertainty(self, relative_standard_uncertainty: float) -> DiffractionElasticConstants:
        """Return a copy carrying a different relative standard uncertainty."""

        return DiffractionElasticConstants(
            s1_per_tpa=self.s1_per_tpa,
            half_s2_per_tpa=self.half_s2_per_tpa,
            model=self.model,
            hkl=self.hkl,
            source=self.source,
            relative_standard_uncertainty=relative_standard_uncertainty,
        )

    def to_json(self) -> dict[str, Any]:
        """Return the JSON-serializable form."""

        return {
            "s1_per_tpa": self.s1_per_tpa,
            "half_s2_per_tpa": self.half_s2_per_tpa,
            "model": self.model,
            "hkl": None if self.hkl is None else list(self.hkl),
            "source": self.source,
            "relative_standard_uncertainty": self.relative_standard_uncertainty,
            "youngs_modulus_gpa": self.youngs_modulus_gpa,
            "poisson_ratio": self.poisson_ratio,
        }

    def describe(self) -> str:
        """Return the constants as prose, with their model and meaning."""

        names = {
            "isotropic": "isotropic elasticity",
            "reuss": "the Reuss (uniform stress) grain-interaction model",
            "voigt": "the Voigt (uniform strain) grain-interaction model",
            "hill": "the Neerfeld-Hill average of the Reuss and Voigt models",
            "kroener": "the Kroener self-consistent grain-interaction model",
            "user": "user-supplied values",
        }
        reflection = (
            ""
            if self.hkl is None
            else " of the "
            + format_miller_indices(self.hkl, family="plane", style="plain")
            + " reflection"
        )
        uncertainty = (
            f" A relative standard uncertainty of {100 * self.relative_standard_uncertainty:.1f} %"
            " is carried into the stress uncertainty budget."
            if self.relative_standard_uncertainty > 0.0
            else " No uncertainty is attached to them, so the budget treats them as exact."
        )
        return (
            f"Diffraction elastic constants{reflection}: S1 = {self.s1_per_tpa:.4f} /TPa and "
            f"1/2 S2 = {self.half_s2_per_tpa:.4f} /TPa, from {names[self.model]} "
            f"({self.source}). They correspond to an effective Young's modulus of "
            f"{self.youngs_modulus_gpa:.1f} GPa and Poisson ratio {self.poisson_ratio:.3f} for "
            "this reflection." + uncertainty + " " + _CITATION_WELZEL
        )
