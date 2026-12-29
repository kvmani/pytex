"""The stress-tensor fit and the residual-stress result.

Private part of :mod:`pytex.diffraction.xrd_residual_stress`, which re-exports
its public names.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any

import numpy as np

from pytex.diffraction._residual_stress_elasticity import DiffractionElasticConstants
from pytex.diffraction._residual_stress_geometry import (
    _CITATION_DOELLE,
    _CITATION_GUM,
    _CITATION_MACHERAUCH,
    _CITATION_NOYAN_COHEN,
    _COMPONENT_INDEX,
    _PER_TPA_TO_PER_MPA,
    _STATE_COMPONENTS,
    _TRACE_ROW,
    RESIDUAL_STRESS_SCHEMA,
    STRESS_COMPONENTS,
    STRESS_STATES,
    StressState,
    _projection_coefficients,
    strain_design_matrix,
)
from pytex.diffraction._residual_stress_peaks import StressPeak
from pytex.diffraction._residual_stress_regression import (
    Sin2PsiRegression,
    _weighted_least_squares,
    fit_sin2psi_lines,
)

# ---------------------------------------------------------------------------
# The global tensor fit
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StressTensorFit:
    """The stress tensor from all tilts and azimuths at once, with its budget.

    Attributes
    ----------
    stress_state : str
        One of :data:`STRESS_STATES`.
    component_names : tuple of str
        The free components, in the order of every array below.
    values_mpa : numpy.ndarray
        The fitted components.
    covariance_internal_mpa2 : numpy.ndarray
        ``(A^T W A)^-1`` from the propagated peak-position uncertainties alone.
    reduced_chi_squared : float
        Of the strain fit. Near one when the model and the peak uncertainties
        are right.
    degrees_of_freedom : int
    budget_mpa : mapping of str to numpy.ndarray
        Standard uncertainty of each component from each source:
        ``"statistical"`` (propagated, Birge-scaled when chi-squared exceeds
        one), ``"d0"`` and ``"elastic constants"``.
    combined_covariance_mpa2 : numpy.ndarray
        The covariance of all sources together; its diagonal is the combined
        standard uncertainty squared.
    fitted_strain, residual_strain : numpy.ndarray
        Per measurement, in the order of the result's points.
    monte_carlo_uncertainty_mpa : numpy.ndarray, optional
        Standard deviation of the components over Monte Carlo draws of every
        input from its uncertainty, a check on the linear propagation.
    monte_carlo_draws : int
    """

    stress_state: StressState
    component_names: tuple[str, ...]
    values_mpa: np.ndarray
    covariance_internal_mpa2: np.ndarray
    reduced_chi_squared: float
    degrees_of_freedom: int
    budget_mpa: Mapping[str, np.ndarray]
    combined_covariance_mpa2: np.ndarray
    fitted_strain: np.ndarray
    residual_strain: np.ndarray
    monte_carlo_uncertainty_mpa: np.ndarray | None = None
    monte_carlo_draws: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "budget_mpa", MappingProxyType(dict(self.budget_mpa)))

    @property
    def combined_uncertainty_mpa(self) -> np.ndarray:
        """Combined standard uncertainty of each component."""

        result: np.ndarray = np.sqrt(np.diag(self.combined_covariance_mpa2))
        return result

    @property
    def correlation(self) -> np.ndarray:
        """Correlation matrix of the components from the combined covariance."""

        u = self.combined_uncertainty_mpa
        with np.errstate(divide="ignore", invalid="ignore"):
            result: np.ndarray = self.combined_covariance_mpa2 / np.outer(u, u)
        return result

    def component(self, name: str) -> tuple[float, float]:
        """Return ``(value, combined u)`` of one component; ``(0, 0)`` if not free."""

        if name not in self.component_names:
            if name not in STRESS_COMPONENTS:
                raise KeyError(f"Unknown stress component {name!r}.")
            return 0.0, 0.0
        index = self.component_names.index(name)
        return float(self.values_mpa[index]), float(self.combined_uncertainty_mpa[index])

    @property
    def tensor_mpa(self) -> np.ndarray:
        """The full symmetric 3x3 stress tensor; components not fitted are zero."""

        tensor = np.zeros((3, 3))
        for name, value in zip(self.component_names, self.values_mpa, strict=True):
            i, j = _COMPONENT_INDEX[name]
            tensor[i, j] = tensor[j, i] = value
        return tensor

    def _derived(self, function: Any) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate a function of the components and propagate the covariance."""

        values = np.asarray(function(self.values_mpa), dtype=float)
        steps = np.maximum(1e-6 * np.abs(self.values_mpa), 1e-6)
        jacobian = np.empty((values.size, self.values_mpa.size))
        for column, step in enumerate(steps):
            shift = np.zeros_like(self.values_mpa)
            shift[column] = step
            upper = np.asarray(function(self.values_mpa + shift), dtype=float)
            lower = np.asarray(function(self.values_mpa - shift), dtype=float)
            jacobian[:, column] = (upper - lower).ravel() / (2.0 * step)
        covariance = jacobian @ self.combined_covariance_mpa2 @ jacobian.T
        return values.ravel(), np.sqrt(np.maximum(np.diag(covariance), 0.0))

    def _in_plane(self, values: np.ndarray) -> np.ndarray:
        names = self.component_names
        s11 = values[names.index("sigma_11")]
        s22 = values[names.index("sigma_22")]
        s12 = values[names.index("sigma_12")]
        mean = 0.5 * (s11 + s22)
        radius = math.hypot(0.5 * (s11 - s22), s12)
        angle = 0.5 * math.degrees(math.atan2(2.0 * s12, s11 - s22))
        return np.array([mean + radius, mean - radius, angle])

    def in_plane_principal(self) -> dict[str, float]:
        """Return the in-plane principal stresses, their direction, and uncertainties.

        ``sigma_I >= sigma_II`` are the eigenvalues of the in-plane 2x2 block and
        ``angle_deg`` is the azimuth of ``sigma_I`` from ``S1``,
        ``1/2 atan2(2 sigma_12, sigma_11 - sigma_22)``. The angle is undefined
        when the two principal stresses are equal, and its uncertainty then
        diverges -- a correct statement, not a numerical accident.
        """

        values, uncertainties = self._derived(self._in_plane)
        return {
            "sigma_I_mpa": float(values[0]),
            "sigma_II_mpa": float(values[1]),
            "angle_deg": float(values[2]),
            "sigma_I_uncertainty_mpa": float(uncertainties[0]),
            "sigma_II_uncertainty_mpa": float(uncertainties[1]),
            "angle_uncertainty_deg": float(uncertainties[2]),
        }

    def _von_mises(self, values: np.ndarray) -> np.ndarray:
        tensor = np.zeros((3, 3))
        for name, value in zip(self.component_names, values, strict=True):
            i, j = _COMPONENT_INDEX[name]
            tensor[i, j] = tensor[j, i] = value
        deviator = tensor - np.trace(tensor) / 3.0 * np.eye(3)
        return np.array([math.sqrt(1.5 * float(np.sum(deviator * deviator)))])

    def von_mises(self) -> tuple[float, float]:
        """Return the von Mises equivalent stress and its standard uncertainty.

        The uncertainty is the linear propagation, which is poor near a stress
        state of zero equivalent stress (the function has a cusp there).
        """

        values, uncertainties = self._derived(self._von_mises)
        return float(values[0]), float(uncertainties[0])

    def to_json(self) -> dict[str, Any]:
        """Return the JSON-serializable form."""

        principal = self.in_plane_principal()
        equivalent, equivalent_u = self.von_mises()
        return {
            "stress_state": self.stress_state,
            "component_names": list(self.component_names),
            "values_mpa": self.values_mpa.tolist(),
            "combined_uncertainty_mpa": self.combined_uncertainty_mpa.tolist(),
            "budget_mpa": {key: value.tolist() for key, value in self.budget_mpa.items()},
            "combined_covariance_mpa2": self.combined_covariance_mpa2.tolist(),
            "covariance_internal_mpa2": self.covariance_internal_mpa2.tolist(),
            "reduced_chi_squared": self.reduced_chi_squared,
            "degrees_of_freedom": self.degrees_of_freedom,
            "tensor_mpa": self.tensor_mpa.tolist(),
            "in_plane_principal": principal,
            "von_mises_mpa": equivalent,
            "von_mises_uncertainty_mpa": equivalent_u,
            "monte_carlo_uncertainty_mpa": (
                None
                if self.monte_carlo_uncertainty_mpa is None
                else self.monte_carlo_uncertainty_mpa.tolist()
            ),
            "monte_carlo_draws": self.monte_carlo_draws,
        }


@dataclass(frozen=True, slots=True)
class ResidualStressResult:
    """A complete sin^2(psi) evaluation: the peaks, the lines, the tensor.

    Attributes
    ----------
    wavelength_angstrom : float
        K-alpha1 wavelength every spacing is referred to.
    d0_angstrom, d0_uncertainty_angstrom : float
        The stress-free spacing used, and its standard uncertainty.
    d0_refined : bool
        Whether ``d0`` was determined from the data under plane stress rather
        than given.
    dec : DiffractionElasticConstants
    peaks : tuple of StressPeak
        One per measurement, in measurement order.
    d_angstrom, d_uncertainty_angstrom, strain, strain_uncertainty : numpy.ndarray
        Per measurement.
    regressions : tuple of Sin2PsiRegression
        One per azimuth.
    tensor : StressTensorFit, optional
        ``None`` when the measurement does not determine the requested tensor;
        ``tensor_unavailable_reason`` then says why.
    tensor_unavailable_reason : str, optional
    reflection_label : str
        E.g. ``"(211)"``.
    phase_name : str, optional
    """

    wavelength_angstrom: float
    d0_angstrom: float
    d0_uncertainty_angstrom: float
    d0_refined: bool
    dec: DiffractionElasticConstants
    peaks: tuple[StressPeak, ...]
    d_angstrom: np.ndarray
    d_uncertainty_angstrom: np.ndarray
    strain: np.ndarray
    strain_uncertainty: np.ndarray
    regressions: tuple[Sin2PsiRegression, ...]
    tensor: StressTensorFit | None
    tensor_unavailable_reason: str | None = None
    reflection_label: str = ""
    phase_name: str | None = None
    included: np.ndarray | None = None
    deleted_residuals: np.ndarray | None = None

    def __post_init__(self) -> None:
        mask = (
            np.ones(len(self.peaks), dtype=bool)
            if self.included is None
            else np.asarray(self.included, dtype=bool).copy()
        )
        if mask.shape != (len(self.peaks),):
            raise ValueError("ResidualStressResult.included must have one entry per peak.")
        mask.setflags(write=False)
        object.__setattr__(self, "included", mask)

    @property
    def included_mask(self) -> np.ndarray:
        """Which measurements entered the fits (a read-only boolean array)."""

        assert self.included is not None
        return self.included

    @property
    def excluded_indices(self) -> tuple[int, ...]:
        """Indices of the measurements left out of every fit."""

        return tuple(int(index) for index in np.flatnonzero(~self.included_mask))

    def suggested_outliers(self, threshold: float = 3.5) -> tuple[int, ...]:
        """Included measurements whose deleted residual exceeds ``threshold``.

        Each point is judged against the tensor fitted *without* it (see
        :attr:`deleted_residuals`), so one bad point cannot hide itself by
        pulling the fit towards it, and cannot make its good neighbours look
        bad. A suggestion, not a verdict: a point off because the *model* is
        wrong (a gradient, texture) should be understood rather than removed.
        The analyst decides; see :func:`determine_residual_stress`'s
        ``excluded``.
        """

        if self.deleted_residuals is None:
            return ()
        z = np.nan_to_num(self.deleted_residuals, nan=0.0)
        flagged = (np.abs(z) > threshold) & self.included_mask
        return tuple(int(index) for index in np.flatnonzero(flagged))

    @property
    def phi_deg(self) -> np.ndarray:
        """Azimuth of each measurement."""

        return np.array([peak.phi_deg for peak in self.peaks])

    @property
    def psi_deg(self) -> np.ndarray:
        """Tilt of each measurement."""

        return np.array([peak.psi_deg for peak in self.peaks])

    @property
    def sin2psi(self) -> np.ndarray:
        """``sin^2(psi)`` of each measurement."""

        result: np.ndarray = np.sin(np.deg2rad(self.psi_deg)) ** 2
        return result

    @property
    def two_theta_deg(self) -> np.ndarray:
        """Located peak position of each measurement."""

        return np.array([peak.two_theta_deg for peak in self.peaks])

    def to_json(self) -> dict[str, Any]:
        """Return the JSON-serializable form, schema-tagged."""

        return {
            "schema": RESIDUAL_STRESS_SCHEMA,
            "wavelength_angstrom": self.wavelength_angstrom,
            "d0_angstrom": self.d0_angstrom,
            "d0_uncertainty_angstrom": self.d0_uncertainty_angstrom,
            "d0_refined": self.d0_refined,
            "dec": self.dec.to_json(),
            "reflection": self.reflection_label,
            "phase_name": self.phase_name,
            "peaks": [peak.to_json() for peak in self.peaks],
            "d_angstrom": self.d_angstrom.tolist(),
            "d_uncertainty_angstrom": self.d_uncertainty_angstrom.tolist(),
            "strain": self.strain.tolist(),
            "strain_uncertainty": self.strain_uncertainty.tolist(),
            "regressions": [item.to_json() for item in self.regressions],
            "tensor": None if self.tensor is None else self.tensor.to_json(),
            "tensor_unavailable_reason": self.tensor_unavailable_reason,
            "included": self.included_mask.tolist(),
            "deleted_residuals": (
                None
                if self.deleted_residuals is None
                else [None if not np.isfinite(v) else float(v) for v in self.deleted_residuals]
            ),
            "excluded_indices": list(self.excluded_indices),
        }

    def describe(self) -> str:
        """Return the evaluation as convention-explicit, citation-backed prose."""

        reflection = f" {self.reflection_label}" if self.reflection_label else ""
        of = f" of {self.phase_name}" if self.phase_name else ""
        azimuths = len(self.regressions)
        lines = [
            f"Residual stress{of} by the sin^2(psi) method from the{reflection} reflection: "
            f"{len(self.peaks)} peak positions at {azimuths} azimuth(s), wavelength "
            f"{self.wavelength_angstrom:.6f} angstrom.",
            (
                f"The stress-free spacing d0 = {self.d0_angstrom:.6f} +/- "
                f"{self.d0_uncertainty_angstrom:.6f} angstrom was "
                + (
                    "determined from the data under the plane-stress assumption sigma_33 = 0."
                    if self.d0_refined
                    else "given."
                )
            ),
            self.dec.describe(),
            "Convention: phi is measured in the surface from S1 towards S2 and psi from the "
            "surface normal S3; strain is (d - d0)/d0; tensile stress is positive; "
            "uncertainties are one standard uncertainty u.",
        ]
        if self.excluded_indices:
            left_out = ", ".join(
                f"(phi {self.peaks[index].phi_deg:g}, psi {self.peaks[index].psi_deg:g})"
                for index in self.excluded_indices
            )
            lines.append(
                f"{len(self.excluded_indices)} of {len(self.peaks)} measurements were excluded "
                f"from every fit by the analyst: {left_out}. They remain in the data with the "
                "strain the fitted tensor predicts for them."
            )
        if self.tensor is None:
            lines.append(
                "The stress tensor was not determined: "
                + (self.tensor_unavailable_reason or "the data do not constrain it.")
            )
        else:
            fit = self.tensor
            parts = [
                f"{name.replace('sigma_', 'sigma')} = {value:.1f} +/- {u:.1f} MPa"
                for name, value, u in zip(
                    fit.component_names,
                    fit.values_mpa,
                    fit.combined_uncertainty_mpa,
                    strict=True,
                )
            ]
            principal = fit.in_plane_principal()
            lines.append(
                f"Stress tensor ({fit.stress_state.replace('_', ' ')}): " + "; ".join(parts) + "."
            )
            lines.append(
                f"In-plane principal stresses sigma_I = {principal['sigma_I_mpa']:.1f} and "
                f"sigma_II = {principal['sigma_II_mpa']:.1f} MPa, sigma_I at "
                f"{principal['angle_deg']:.1f} degrees from S1. Strain-fit reduced chi-squared "
                f"{fit.reduced_chi_squared:.2f} on {fit.degrees_of_freedom} degrees of freedom."
            )
        lines.extend(item.describe() for item in self.regressions)
        lines.append(
            "This is the macroscopic (type I) stress of the irradiated layer, averaged over the "
            "penetration depth, for an untextured material. Curvature of d against "
            "sin^2(psi) would indicate texture or a stress gradient, which this evaluation does "
            "not model. "
            + " ".join(
                (_CITATION_MACHERAUCH, _CITATION_NOYAN_COHEN, _CITATION_DOELLE, _CITATION_GUM)
            )
        )
        return "\n".join(lines)


def _identifiable(design: np.ndarray) -> bool:
    if design.shape[0] < design.shape[1]:
        return False
    singular = np.linalg.svd(design, compute_uv=False)
    return bool(singular[-1] > 1e-9 * singular[0])


def _unidentifiable_reason(
    state: StressState, phi: np.ndarray, psi: np.ndarray, refine_d0: bool
) -> str:
    azimuths = {round(float(value) % 180.0, 6) for value in phi}
    if len(azimuths) < 3:
        return (
            f"the in-plane tensor needs at least three azimuths not related by 180 degrees; "
            f"{len(azimuths)} were measured. The per-azimuth stresses sigma_phi below are "
            "still valid."
        )
    if state in ("biaxial_shear", "triaxial") and not (np.any(psi > 0) and np.any(psi < 0)):
        return "the shear components sigma_13 and sigma_23 need tilts of both signs."
    if state == "triaxial" and refine_d0:
        return "a triaxial evaluation needs an exact d0; it cannot be refined with sigma_33."
    return "the measured orientations do not constrain every requested component."


def _require_stress_inputs(
    peaks: Sequence[StressPeak],
    *,
    stress_state: StressState,
    wavelength_angstrom: float,
    d0_angstrom: float,
    d0_uncertainty_angstrom: float,
    refine_d0: bool,
) -> None:
    """A known state, three or more peaks, positive d0 and wavelength, a refinable d0."""

    if stress_state not in STRESS_STATES:
        raise ValueError(f"stress_state must be one of {STRESS_STATES}.")
    if len(peaks) < 3:
        raise ValueError("At least three peak positions are needed.")
    if d0_angstrom <= 0.0 or wavelength_angstrom <= 0.0:
        raise ValueError("d0 and the wavelength must be positive.")
    if d0_uncertainty_angstrom < 0.0:
        raise ValueError("u(d0) must be non-negative.")
    if refine_d0 and stress_state == "triaxial":
        raise ValueError(
            "d0 cannot be refined in a triaxial evaluation: sigma_33 and d0 enter the strain "
            "identically at every tilt, so the data cannot separate them."
        )


def _included_measurements(excluded: Iterable[int], count: int) -> np.ndarray:
    """A mask of the measurements kept after the exclusions; at least three must remain."""

    included = np.ones(count, dtype=bool)
    for index in excluded:
        if not 0 <= int(index) < count:
            raise ValueError(f"Excluded index {index} is outside 0..{count - 1}.")
        included[int(index)] = False
    if int(np.count_nonzero(included)) < 3:
        raise ValueError(
            f"Only {int(np.count_nonzero(included))} measurements remain after the exclusions; "
            "at least three are needed."
        )
    return included


def _tensor_unavailable_reason(
    augmented: np.ndarray,
    stress_state: StressState,
    phi: np.ndarray,
    psi: np.ndarray,
    refine_d0: bool,
) -> str | None:
    """Why the tensor cannot be fitted to these measurements, or ``None`` when it can."""

    if not _identifiable(augmented) or augmented.shape[0] <= augmented.shape[1]:
        reason = _unidentifiable_reason(stress_state, phi, psi, refine_d0)
        if augmented.shape[0] <= augmented.shape[1] and _identifiable(augmented):
            reason = (
                f"{augmented.shape[1]} unknowns need more than {augmented.shape[0]} measurements "
                "to leave a degree of freedom for the uncertainty."
            )
        return reason
    return None


@dataclass(frozen=True)
class _TensorRequest:
    """A tensor fit's state, included measurements, elastic constants and Monte Carlo budget."""

    stress_state: StressState
    components: tuple[str, ...]
    phi: np.ndarray
    psi: np.ndarray
    d: np.ndarray
    u_d: np.ndarray
    dec: DiffractionElasticConstants
    monte_carlo_draws: int
    seed: int
    external_only: bool


def _refined_d0_tensor(
    request: _TensorRequest, augmented: np.ndarray
) -> tuple[StressTensorFit, float, float]:
    """Fit d0 with the stresses: the tensor, the refined d0 and its uncertainty.

    The unknowns are d0 and d0 times each stress, so the stresses and their covariance follow
    from the coefficients by the Jacobian of the division.
    """

    coefficients, covariance_p, chi2, dof = _weighted_least_squares(
        augmented, request.d, request.u_d
    )
    d0 = float(coefficients[0])
    values = coefficients[1:] / d0
    jacobian = np.zeros((values.size, coefficients.size))
    jacobian[:, 0] = -coefficients[1:] / d0**2
    jacobian[:, 1:] = np.eye(values.size) / d0
    covariance = jacobian @ covariance_p @ jacobian.T
    reduced = chi2 / dof
    u_d0 = math.sqrt(covariance_p[0, 0] * max(1.0, reduced))
    tensor = _assemble_fit(
        request.stress_state,
        request.components,
        values,
        covariance,
        reduced,
        dof,
        request.phi,
        request.psi,
        request.d,
        request.u_d,
        d0,
        None,
        request.dec,
        request.monte_carlo_draws,
        request.seed,
        refine_d0=True,
        external_only=request.external_only,
    )
    return tensor, d0, u_d0


def _fixed_d0_tensor(
    request: _TensorRequest, design: np.ndarray, *, d0: float, u_d0: float
) -> StressTensorFit:
    """Fit the stresses to the strains against the given d0."""

    strain = request.d / d0 - 1.0
    u_strain = request.u_d / d0
    values, covariance, chi2, dof = _weighted_least_squares(design, strain, u_strain)
    return _assemble_fit(
        request.stress_state,
        request.components,
        values,
        covariance,
        chi2 / dof,
        dof,
        request.phi,
        request.psi,
        request.d,
        request.u_d,
        d0,
        u_d0,
        request.dec,
        request.monte_carlo_draws,
        request.seed,
        refine_d0=False,
        external_only=request.external_only,
    )


def _with_every_residual(
    tensor: StressTensorFit,
    *,
    phi: np.ndarray,
    psi: np.ndarray,
    d: np.ndarray,
    u_d: np.ndarray,
    d0: float,
    dec: DiffractionElasticConstants,
    included: np.ndarray,
) -> tuple[StressTensorFit, np.ndarray]:
    """The tensor with the prediction and residual for every measurement, and deleted residuals.

    Every measurement includes the excluded ones, so an analyst can see how far off the tensor
    fitted without them puts them.
    """

    full_design = strain_design_matrix(
        phi,
        psi,
        s1_per_tpa=dec.s1_per_tpa,
        half_s2_per_tpa=dec.half_s2_per_tpa,
        components=tensor.component_names,
    )
    fitted = full_design @ tensor.values_mpa
    tensor = replace(tensor, fitted_strain=fitted, residual_strain=(d / d0 - 1.0) - fitted)
    deleted = _deleted_residuals(full_design, d / d0 - 1.0, u_d / d0, included)
    return tensor, deleted


def determine_residual_stress(
    peaks: Sequence[StressPeak],
    *,
    wavelength_angstrom: float,
    d0_angstrom: float,
    dec: DiffractionElasticConstants,
    stress_state: StressState = "biaxial",
    d0_uncertainty_angstrom: float = 0.0,
    refine_d0: bool = False,
    monte_carlo_draws: int = 0,
    seed: int = 0,
    reflection_label: str = "",
    phase_name: str | None = None,
    excluded: Iterable[int] = (),
) -> ResidualStressResult:
    """Determine the residual stress tensor from located peak positions.

    Purpose
    -------
    Reduce every measured ``(phi, psi, 2 theta)`` to one stress tensor with a
    defensible uncertainty, and keep the per-azimuth lines beside it.

    Method
    ------
    1. ``d = lambda / (2 sin theta)`` and ``u(d) = d cot(theta) u(theta)``.
    2. ``epsilon = (d - d0)/d0`` and ``u(epsilon) = u(d)/d0``.
    3. Weighted linear least squares of ``epsilon = A x`` for the free
       components ``x`` of the stress state, with ``A`` from
       :func:`strain_design_matrix`. With ``refine_d0`` (plane stress only)
       the model is ``d = d0 + A (d0 x)``, linear in ``(d0, d0 x)``.
    4. Uncertainty budget. Statistical: ``(A^T W A)^-1``, scaled by the reduced
       chi-squared when it exceeds one. ``d0``: the exact sensitivity
       ``dx/dd0`` of the linear solution times ``u(d0)``. Elastic constants:
       the sensitivities to ``S1`` and ``1/2 S2`` times their standard
       uncertainties. Sources are independent and combine in quadrature
       (GUM). Optionally, a Monte Carlo propagation of all inputs checks the
       linearization.

    Parameters
    ----------
    peaks
        Located peaks, e.g. from :func:`locate_stress_peak`.
    wavelength_angstrom
        K-alpha1 wavelength.
    d0_angstrom, d0_uncertainty_angstrom
        Stress-free spacing and its standard uncertainty.
    dec
        Diffraction elastic constants of the reflection.
    stress_state
        ``"biaxial"`` (sigma_11, sigma_22, sigma_12), ``"biaxial_shear"``
        (+ sigma_13, sigma_23; needs both signs of psi) or ``"triaxial"`` (all
        six; needs an exact ``d0``).
    refine_d0
        Determine ``d0`` from the data under ``sigma_33 = 0``.
    monte_carlo_draws, seed
        Size and seed of the Monte Carlo cross-check; zero skips it.
    reflection_label, phase_name
        Recorded on the result.
    excluded
        Indices into ``peaks`` of measurements to leave out of every fit -- the
        tensor, the per-azimuth lines, the budget and the Monte Carlo draws --
        typically points an analyst has judged to be bad peak locations after
        inspecting the d against sin^2(psi) plot. They stay in the result,
        marked by :attr:`ResidualStressResult.included`, with the strain the
        fitted tensor predicts for them, so the decision can be reviewed and
        reversed. :func:`indices_of_orientations` turns ``(phi, psi)`` pairs
        into these indices.

    Returns
    -------
    ResidualStressResult

    Raises
    ------
    ValueError
        For fewer than three included peaks, an index out of range, a
        non-positive ``d0`` or wavelength, or ``refine_d0`` with a triaxial
        state.
    """

    _require_stress_inputs(
        peaks,
        stress_state=stress_state,
        wavelength_angstrom=wavelength_angstrom,
        d0_angstrom=d0_angstrom,
        d0_uncertainty_angstrom=d0_uncertainty_angstrom,
        refine_d0=refine_d0,
    )
    peaks = tuple(peaks)
    phi = np.array([peak.phi_deg for peak in peaks])
    psi = np.array([peak.psi_deg for peak in peaks])
    two_theta = np.array([peak.two_theta_deg for peak in peaks])
    u_two_theta = np.array([peak.two_theta_uncertainty_deg for peak in peaks])
    theta = np.deg2rad(0.5 * two_theta)
    d = wavelength_angstrom / (2.0 * np.sin(theta))
    u_d = d / np.tan(theta) * np.deg2rad(0.5 * u_two_theta)

    # Every array below the next line holds the included measurements only; the
    # full-length ones are kept for the result.
    included = _included_measurements(excluded, len(peaks))
    all_phi, all_psi, all_d, all_u_d = phi, psi, d, u_d
    phi, psi, d, u_d = phi[included], psi[included], d[included], u_d[included]

    components = _STATE_COMPONENTS[stress_state]
    design = strain_design_matrix(
        phi,
        psi,
        s1_per_tpa=dec.s1_per_tpa,
        half_s2_per_tpa=dec.half_s2_per_tpa,
        components=components,
    )

    nominal = all(
        peak.uncertainty_is_nominal for peak, keep in zip(peaks, included, strict=True) if keep
    )
    tensor: StressTensorFit | None = None
    d0 = float(d0_angstrom)
    u_d0 = float(d0_uncertainty_angstrom)

    augmented = np.column_stack((np.ones(d.size), design)) if refine_d0 else design
    reason = _tensor_unavailable_reason(augmented, stress_state, phi, psi, refine_d0)
    if reason is None:
        request = _TensorRequest(
            stress_state=stress_state,
            components=components,
            phi=phi,
            psi=psi,
            d=d,
            u_d=u_d,
            dec=dec,
            monte_carlo_draws=monte_carlo_draws,
            seed=seed,
            external_only=nominal,
        )
        if refine_d0:
            tensor, d0, u_d0 = _refined_d0_tensor(request, augmented)
        else:
            tensor = _fixed_d0_tensor(request, design, d0=d0, u_d0=u_d0)

    deleted: np.ndarray | None = None
    if tensor is not None:
        tensor, deleted = _with_every_residual(
            tensor,
            phi=all_phi,
            psi=all_psi,
            d=all_d,
            u_d=all_u_d,
            d0=d0,
            dec=dec,
            included=included,
        )
    regressions = fit_sin2psi_lines(phi, psi, d, u_d, d0_angstrom=d0, dec=dec)
    return ResidualStressResult(
        wavelength_angstrom=float(wavelength_angstrom),
        d0_angstrom=d0,
        d0_uncertainty_angstrom=u_d0,
        d0_refined=bool(refine_d0 and tensor is not None),
        dec=dec,
        peaks=peaks,
        d_angstrom=all_d,
        d_uncertainty_angstrom=all_u_d,
        strain=all_d / d0 - 1.0,
        strain_uncertainty=all_u_d / d0,
        regressions=regressions,
        tensor=tensor,
        tensor_unavailable_reason=reason,
        reflection_label=reflection_label,
        phase_name=phase_name,
        included=included,
        deleted_residuals=deleted,
    )


def _deleted_residuals(
    design: np.ndarray, strain: np.ndarray, u_strain: np.ndarray, included: np.ndarray
) -> np.ndarray:
    """Return each measurement's residual against the fit made without it.

    The externally studentized (deleted) residual: for point ``i`` the tensor
    is refitted on the other included points, and
    ``t_i = (e_i - a_i x_(i)) / sqrt(s^2_(i) (u_i^2 + a_i V_(i) a_i^T))``,
    where ``s^2_(i) = max(1, chi2_nu)`` of that fit is the Birge factor. An
    excluded point is judged against the fit of all included points. A point
    that is wrong stands out by a large factor, because the fit it is compared
    with never saw it. One small refit per point: a stress data set is tens of
    points, so the loop costs nothing next to the peak fits.
    """

    count, parameters = design.shape
    deleted = np.full(count, np.nan)
    weights = 1.0 / u_strain**2
    for index in range(count):
        keep = included.copy()
        keep[index] = False
        dof = int(np.count_nonzero(keep)) - parameters
        if dof < 1:
            continue
        rows = design[keep]
        normal = rows.T @ (rows * weights[keep][:, None])
        try:
            covariance = np.linalg.inv(normal)
        except np.linalg.LinAlgError:
            continue
        values = covariance @ (rows.T @ (weights[keep] * strain[keep]))
        residual = strain[keep] - rows @ values
        birge = max(1.0, float(np.sum(weights[keep] * residual**2)) / dof)
        prediction = float(design[index] @ values)
        variance = birge * (
            u_strain[index] ** 2 + float(design[index] @ covariance @ design[index])
        )
        deleted[index] = (strain[index] - prediction) / np.sqrt(variance)
    return deleted


def indices_of_orientations(
    peaks: Sequence[StressPeak],
    orientations: Iterable[tuple[float, float]],
    *,
    tolerance_deg: float = 1e-3,
) -> tuple[int, ...]:
    """Return the indices of the peaks measured at the given ``(phi, psi)``.

    Purpose
    -------
    Name a measurement by where it was taken rather than by its position in a
    list, so an exclusion survives re-running the analysis with a different
    peak-location method or elastic constants. Azimuths are compared modulo 360
    degrees; every peak within ``tolerance_deg`` of a pair is returned.

    Raises
    ------
    ValueError
        If a pair matches no measurement, which usually means a typing error in
        an angle and must not silently exclude nothing.
    """

    phi = np.array([peak.phi_deg for peak in peaks])
    psi = np.array([peak.psi_deg for peak in peaks])
    found: list[int] = []
    for target_phi, target_psi in orientations:
        azimuth = np.abs((phi - float(target_phi) + 180.0) % 360.0 - 180.0)
        matches = np.flatnonzero(
            (azimuth <= tolerance_deg) & (np.abs(psi - target_psi) <= tolerance_deg)
        )
        if matches.size == 0:
            raise ValueError(
                f"No measurement at phi = {target_phi:g}, psi = {target_psi:g} degrees to exclude."
            )
        found.extend(int(index) for index in matches)
    return tuple(sorted(set(found)))


def _solve_strain(
    phi: np.ndarray,
    psi: np.ndarray,
    d: np.ndarray,
    u_d: np.ndarray,
    d0: float,
    s1: float,
    half_s2: float,
    components: Sequence[str],
) -> np.ndarray:
    design = strain_design_matrix(
        phi, psi, s1_per_tpa=s1, half_s2_per_tpa=half_s2, components=components
    )
    values, _, _, _ = _weighted_least_squares(design, d / d0 - 1.0, u_d / d0)
    return values


def _solve_refined(
    phi: np.ndarray,
    psi: np.ndarray,
    d: np.ndarray,
    u_d: np.ndarray,
    s1: float,
    half_s2: float,
    components: Sequence[str],
) -> np.ndarray:
    design = strain_design_matrix(
        phi, psi, s1_per_tpa=s1, half_s2_per_tpa=half_s2, components=components
    )
    augmented = np.column_stack((np.ones(d.size), design))
    coefficients, _, _, _ = _weighted_least_squares(augmented, d, u_d)
    result: np.ndarray = coefficients[1:] / coefficients[0]
    return result


def _assemble_fit(
    stress_state: StressState,
    components: tuple[str, ...],
    values: np.ndarray,
    covariance: np.ndarray,
    reduced: float,
    dof: int,
    phi: np.ndarray,
    psi: np.ndarray,
    d: np.ndarray,
    u_d: np.ndarray,
    d0: float,
    u_d0: float | None,
    dec: DiffractionElasticConstants,
    monte_carlo_draws: int,
    seed: int,
    *,
    refine_d0: bool,
    external_only: bool = False,
) -> StressTensorFit:
    """Build the budget, the combined covariance and the Monte Carlo check."""

    # Birge scaling: scatter beyond the propagated uncertainties widens them,
    # and scatter below them is not allowed to narrow them. When the positions
    # carried only placeholder uncertainties the scatter is all there is, and
    # the scaling applies in both directions.
    birge = reduced if external_only else max(1.0, reduced)
    statistical = covariance * birge
    budget: dict[str, np.ndarray] = {"statistical": np.sqrt(np.diag(statistical))}
    combined = statistical.copy()

    def solve(d_values: np.ndarray, d0_value: float, s1: float, half_s2: float) -> np.ndarray:
        if refine_d0:
            return _solve_refined(phi, psi, d_values, u_d, s1, half_s2, components)
        return _solve_strain(phi, psi, d_values, u_d, d0_value, s1, half_s2, components)

    if not refine_d0 and u_d0 is not None:
        # The solution is linear in epsilon = d/d0 - 1, so the derivative is
        # exact: dx/dd0 = G depsilon/dd0 with depsilon_k/dd0 = -d_k/d0^2.
        design = strain_design_matrix(
            phi,
            psi,
            s1_per_tpa=dec.s1_per_tpa,
            half_s2_per_tpa=dec.half_s2_per_tpa,
            components=components,
        )
        weight = 1.0 / (u_d / d0) ** 2
        gain = covariance @ (design.T * weight)
        sensitivity = gain @ (-d / d0**2)
        budget["d0"] = np.abs(sensitivity) * u_d0
        combined = combined + np.outer(sensitivity, sensitivity) * u_d0**2
    if dec.relative_standard_uncertainty > 0.0:
        total = np.zeros((values.size, values.size))
        for which in ("s1", "half_s2"):
            base_s1, base_half = dec.s1_per_tpa, dec.half_s2_per_tpa
            u_value = dec.relative_standard_uncertainty * (
                abs(base_s1) if which == "s1" else base_half
            )
            step = 1e-4 * (abs(base_s1) if which == "s1" else base_half)
            if which == "s1":
                upper = solve(d, d0, base_s1 + step, base_half)
                lower = solve(d, d0, base_s1 - step, base_half)
            else:
                upper = solve(d, d0, base_s1, base_half + step)
                lower = solve(d, d0, base_s1, base_half - step)
            sensitivity = (upper - lower) / (2.0 * step)
            total = total + np.outer(sensitivity, sensitivity) * u_value**2
        budget["elastic constants"] = np.sqrt(np.diag(total))
        combined = combined + total

    design_final = strain_design_matrix(
        phi,
        psi,
        s1_per_tpa=dec.s1_per_tpa,
        half_s2_per_tpa=dec.half_s2_per_tpa,
        components=components,
    )
    fitted = design_final @ values
    residual = (d / d0 - 1.0) - fitted

    monte_carlo: np.ndarray | None = None
    draws = int(monte_carlo_draws)
    if draws > 0:
        generator = np.random.default_rng(seed)
        scale = math.sqrt(birge)
        d_draws = d + generator.standard_normal((draws, d.size)) * (u_d * scale)
        d0_draws = (
            d0 + generator.standard_normal(draws) * (u_d0 or 0.0)
            if not refine_d0
            else np.full(draws, d0)
        )
        relative = dec.relative_standard_uncertainty
        s1_draws = dec.s1_per_tpa + generator.standard_normal(draws) * relative * abs(
            dec.s1_per_tpa
        )
        half_draws = dec.half_s2_per_tpa * (1.0 + generator.standard_normal(draws) * relative)
        coefficients = _projection_coefficients(phi, psi)
        columns = [STRESS_COMPONENTS.index(name) for name in components]
        projection = coefficients[:, columns]
        trace = _TRACE_ROW[columns]
        # One batched solve for every draw: A_k = 1/2 S2_k P + S1_k T.
        design_draws = (
            half_draws[:, None, None] * projection[None, :, :]
            + s1_draws[:, None, None] * trace[None, None, :]
        ) * _PER_TPA_TO_PER_MPA
        if refine_d0:
            design_draws = np.concatenate((np.ones((draws, d.size, 1)), design_draws), axis=2)
            target = d_draws
            weight = 1.0 / u_d**2
        else:
            target = d_draws / d0_draws[:, None] - 1.0
            weight = 1.0 / (u_d / d0) ** 2
        normal = np.einsum("kni,n,knj->kij", design_draws, weight, design_draws)
        right = np.einsum("kni,n,kn->ki", design_draws, weight, target)
        solutions = np.linalg.solve(normal, right[..., None])[..., 0]
        if refine_d0:
            solutions = solutions[:, 1:] / solutions[:, :1]
        monte_carlo = np.std(solutions, axis=0, ddof=1)

    return StressTensorFit(
        stress_state=stress_state,
        component_names=components,
        values_mpa=np.asarray(values, dtype=float),
        covariance_internal_mpa2=covariance,
        reduced_chi_squared=float(reduced),
        degrees_of_freedom=int(dof),
        budget_mpa=budget,
        combined_covariance_mpa2=combined,
        fitted_strain=fitted,
        residual_strain=residual,
        monte_carlo_uncertainty_mpa=monte_carlo,
        monte_carlo_draws=draws,
    )
