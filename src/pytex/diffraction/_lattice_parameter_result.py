"""The lattice-parameter result and its propagated uncertainty.

Private part of :mod:`pytex.diffraction.xrd_lattice_parameter`, which re-exports
its public names.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

import numpy as np

from pytex.core._arrays import as_float_array
from pytex.core.lattice import Lattice
from pytex.diffraction._lattice_parameter_model import (
    _CITATION_COHEN,
    _CITATION_CULLITY,
    EXTRAPOLATION_FUNCTIONS,
    LATTICE_METHODS,
    LATTICE_PARAMETER_SCHEMA,
    ExtrapolationFunction,
    LatticeMethod,
    _cell_from_reciprocal_tensor,
    extrapolation_values,
)


def _labelled_correlation(correlation: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    """The correlation matrix, square with one row and column per name."""

    matrix = as_float_array(correlation)
    size = len(names)
    if matrix.shape != (size, size):
        raise ValueError(
            "parameter_correlation must be square and labelled by "
            "correlation_parameter_names."
        )
    return matrix


def _require_determined_cell(result: LatticeParameterResult) -> None:
    """A known method and extrapolation, a physical cell, and at least one reflection."""

    if result.method not in LATTICE_METHODS:
        raise ValueError(f"LatticeParameterResult.method must be one of {LATTICE_METHODS}.")
    if result.extrapolation not in EXTRAPOLATION_FUNCTIONS:
        raise ValueError(
            f"LatticeParameterResult.extrapolation must be one of {EXTRAPOLATION_FUNCTIONS}."
        )
    for name in ("a", "b", "c"):
        if getattr(result, name) <= 0.0:
            raise ValueError(f"Determined cell edge '{name}' must be strictly positive.")
    for name in ("alpha_deg", "beta_deg", "gamma_deg"):
        if not 0.0 < getattr(result, name) < 180.0:
            raise ValueError(f"Determined cell angle '{name}' must lie in (0, 180).")
    if result.reflection_count < 1:
        raise ValueError("A determination needs at least one reflection.")


def _fitted_profile(
    angles: np.ndarray | None, observed: np.ndarray | None, calculated: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """A whole-pattern fit's three profile arrays, all or none, of one shape."""

    profile = [angles, observed, calculated]
    if not any(item is not None for item in profile):
        return None
    if any(item is None for item in profile):
        raise ValueError(
            "A fitted profile needs all three of its arrays: angles, observed and "
            "calculated."
        )
    arrays = [as_float_array(item, shape=(None,)) for item in profile if item is not None]
    if arrays[0].shape != arrays[1].shape or arrays[0].shape != arrays[2].shape:
        raise ValueError("The fitted profile arrays must all have the same shape.")
    return arrays[0], arrays[1], arrays[2]


@dataclass(frozen=True, slots=True)
class LatticeParameterResult:
    """A determined unit cell, its uncertainties, and how it was obtained.

    Purpose
    -------
    Report a lattice parameter the way a measurement must be reported: with a
    standard uncertainty, with the systematic correction that was applied and
    how much it mattered, and with enough of the residual structure visible
    that a reader can judge whether to believe it.

    Attributes
    ----------
    method : str
        ``"cohen"``, ``"average"`` or ``"le_bail"``.
    phase_name : str
        The phase whose cell was determined.
    crystal_system : str
        The system that constrained the free parameters.
    a, b, c : float
        Determined cell edges in angstrom.
    alpha_deg, beta_deg, gamma_deg : float
        Determined cell angles in degrees.
    a_standard_uncertainty, b_standard_uncertainty, c_standard_uncertainty : float
        Standard uncertainties on the edges, in angstrom, propagated from the
        fit covariance.
    free_parameter_names : tuple[str, ...]
        The reciprocal-metric-tensor parameters that were varied.
    extrapolation : str
        The systematic-error function used, or ``"none"``.
    drift_coefficient, drift_standard_uncertainty : float
        The fitted ``D`` and its uncertainty. ``D`` is dimensionless and its
        physical meaning is direct: the fractional spacing error it removed at
        angle ``theta`` is ``-D f(theta) / 2``.
    reflection_count : int
        Number of indexed reflections used (or, for Le Bail, modelled).
    reduced_chi_squared : float
        Weighted residual sum of squares per degree of freedom.
    residual_two_theta_deg : np.ndarray
        Observed minus recalculated positions after determination, in degrees.
        Structure left here is structure the model did not describe.
    miller_indices : tuple[tuple[int, int, int], ...]
        The reflections behind ``residual_two_theta_deg``, in the same order.
    two_theta_deg : np.ndarray
        The observed positions those residuals belong to.
    reference_lattice : Lattice | None
        The starting cell, retained so a strain can be quoted against it.
    profile_two_theta_deg, profile_observed, profile_calculated : np.ndarray | None
        The fitted profile, present only for a whole-pattern method. A Le Bail
        fit has no per-reflection residual to report -- it never measures an
        individual peak position -- so its difference curve *is* its diagnostic,
        and it is carried here rather than left for the caller to recompute.
        ``None`` for the position methods, whose diagnostic is the residual
        column instead.
    settings : Mapping[str, float | str]
        The settings the determination ran with.
    parameter_correlation : np.ndarray | None
        Correlation matrix of every refined least-squares parameter -- the free
        reciprocal-cell parameters and, when refined, the drift coefficient
        ``D`` last -- or ``None`` when no joint fit was made. A correlation near
        +/-1 between a cell parameter and ``D`` means the scan cannot tell a
        change of cell from a systematic error, and the quoted uncertainty is
        then the honest price of refining both.
    correlation_parameter_names : tuple[str, ...]
        Labels of the rows and columns of :attr:`parameter_correlation`.
    """

    method: LatticeMethod
    phase_name: str
    crystal_system: str
    a: float
    b: float
    c: float
    alpha_deg: float
    beta_deg: float
    gamma_deg: float
    a_standard_uncertainty: float
    b_standard_uncertainty: float
    c_standard_uncertainty: float
    free_parameter_names: tuple[str, ...]
    extrapolation: ExtrapolationFunction
    drift_coefficient: float
    drift_standard_uncertainty: float
    reflection_count: int
    reduced_chi_squared: float
    residual_two_theta_deg: np.ndarray
    miller_indices: tuple[tuple[int, int, int], ...]
    two_theta_deg: np.ndarray
    reference_lattice: Lattice | None = None
    profile_two_theta_deg: np.ndarray | None = None
    profile_observed: np.ndarray | None = None
    profile_calculated: np.ndarray | None = None
    settings: Mapping[str, float | str] = field(default_factory=dict)
    parameter_correlation: np.ndarray | None = None
    correlation_parameter_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.parameter_correlation is not None:
            object.__setattr__(
                self,
                "parameter_correlation",
                _labelled_correlation(
                    self.parameter_correlation, self.correlation_parameter_names
                ),
            )
        elif self.correlation_parameter_names:
            raise ValueError("correlation_parameter_names needs a parameter_correlation matrix.")
        object.__setattr__(
            self, "correlation_parameter_names", tuple(self.correlation_parameter_names)
        )
        _require_determined_cell(self)
        residuals = as_float_array(self.residual_two_theta_deg, shape=(None,))
        positions = as_float_array(self.two_theta_deg, shape=(None,))
        if residuals.shape != positions.shape:
            raise ValueError("Residuals must align with the positions they belong to.")
        if len(self.miller_indices) != residuals.size:
            raise ValueError("Residuals must align with their Miller indices.")
        object.__setattr__(self, "residual_two_theta_deg", residuals)
        object.__setattr__(self, "two_theta_deg", positions)
        profile = _fitted_profile(
            self.profile_two_theta_deg, self.profile_observed, self.profile_calculated
        )
        if profile is not None:
            object.__setattr__(self, "profile_two_theta_deg", profile[0])
            object.__setattr__(self, "profile_observed", profile[1])
            object.__setattr__(self, "profile_calculated", profile[2])
        object.__setattr__(self, "settings", MappingProxyType(dict(self.settings)))

    @property
    def relative_uncertainty(self) -> float:
        """Return ``sigma(a) / a``, the figure that decides whether this is precise.

        A naive per-reflection average reaches about ``1e-3``; a Cohen
        determination or a Le Bail fit with a refined drift term reaches about
        ``1e-5``. Elastic strains of engineering interest are ``1e-4`` to
        ``1e-3``, so the difference is the difference between measuring a
        strain and not.
        """

        return float(self.a_standard_uncertainty / self.a)

    @property
    def weighted_profile_r(self) -> float | None:
        """Return ``R_wp`` for a whole-pattern fit, or ``None`` for the others.

        ``R_wp = sqrt(sum w (y_obs - y_calc)^2 / sum w y_obs^2)`` with
        ``w = 1 / y_obs``, the conventional Rietveld weighting. It belongs
        beside the reduced chi-squared rather than instead of it: ``R_wp``
        alone flatters a pattern with a large background, and the goodness of
        fit does not.

        One caveat, because the number invites comparison it cannot support:
        this ``R_wp`` is computed on the **background-subtracted** profile,
        since that is what this method fits. A Rietveld program quotes
        ``R_wp`` on the raw profile, where a large background inflates the
        denominator and lowers the ratio. The value here is therefore
        systematically *higher* than a published ``R_wp`` on the same data,
        and the two must not be compared.
        """

        if self.profile_observed is None or self.profile_calculated is None:
            return None
        observed = np.asarray(self.profile_observed, dtype=np.float64)
        calculated = np.asarray(self.profile_calculated, dtype=np.float64)
        weights = 1.0 / np.maximum(np.abs(observed), 1.0)
        denominator = float(np.sum(weights * np.square(observed)))
        if denominator <= 0.0:
            return None
        numerator = float(np.sum(weights * np.square(observed - calculated)))
        return float(np.sqrt(numerator / denominator))

    @property
    def axial_ratio(self) -> float:
        """Return ``c / a``, the quantity hexagonal and tetragonal work turns on."""

        return float(self.c / self.a)

    @property
    def strain_relative_to_reference(self) -> float | None:
        """Return ``(a - a_ref) / a_ref`` against the starting cell, if there is one.

        This is the lattice strain along the ``a`` axis relative to whatever
        cell the phase was defined with. It is a *strain*, not a stress: a
        symmetric theta-2theta scan measures the spacing of planes parallel to
        the specimen surface only, and converting that to a stress requires
        measurements at several specimen tilts and the X-ray elastic constants
        of the reflection used.
        """

        if self.reference_lattice is None:
            return None
        return float((self.a - self.reference_lattice.a) / self.reference_lattice.a)

    @property
    def systematic_shift_deg(self) -> np.ndarray:
        """Return the angular shift the drift term removed at each reflection.

        Purpose
        -------
        Make the correction auditable. A drift coefficient is abstract; the
        number of millidegrees it moved each peak is not, and comparing it with
        the position uncertainties says immediately whether refining it was
        worth doing.
        """

        if self.extrapolation == "none" or self.drift_coefficient == 0.0:
            return np.zeros_like(self.two_theta_deg)
        function = extrapolation_values(self.two_theta_deg, function=self.extrapolation)
        theta = np.deg2rad(0.5 * self.two_theta_deg)
        # Delta(sin^2 theta) = D sin^2(theta) f, and d(sin^2 theta)/d(2 theta)
        # = sin(2 theta) / 2, so the angular equivalent follows directly.
        delta_sin_squared = self.drift_coefficient * np.square(np.sin(theta)) * function
        shift: np.ndarray = np.rad2deg(2.0 * delta_sin_squared / np.sin(2.0 * theta))
        return shift

    def to_lattice(self) -> Lattice:
        """Return the determined cell as a :class:`~pytex.core.lattice.Lattice`.

        Raises
        ------
        ValueError
            If no reference lattice is carried, since the crystal frame must
            come from somewhere and inventing one would be a silent
            convention choice.
        """

        if self.reference_lattice is None:
            raise ValueError(
                "to_lattice needs the reference lattice for its crystal frame; this result was "
                "built without one."
            )
        return replace(
            self.reference_lattice,
            a=self.a,
            b=self.b,
            c=self.c,
            alpha_deg=self.alpha_deg,
            beta_deg=self.beta_deg,
            gamma_deg=self.gamma_deg,
        )

    def to_json(self) -> dict[str, Any]:
        """Return the JSON-serializable contract for this determination."""

        return {
            "schema": LATTICE_PARAMETER_SCHEMA,
            "method": self.method,
            "phase_name": self.phase_name,
            "crystal_system": self.crystal_system,
            "cell": {
                "a": float(self.a),
                "b": float(self.b),
                "c": float(self.c),
                "alpha_deg": float(self.alpha_deg),
                "beta_deg": float(self.beta_deg),
                "gamma_deg": float(self.gamma_deg),
            },
            "standard_uncertainty": {
                "a": float(self.a_standard_uncertainty),
                "b": float(self.b_standard_uncertainty),
                "c": float(self.c_standard_uncertainty),
            },
            "relative_uncertainty": self.relative_uncertainty,
            "axial_ratio": self.axial_ratio,
            "free_parameter_names": list(self.free_parameter_names),
            "extrapolation": self.extrapolation,
            "drift_coefficient": float(self.drift_coefficient),
            "drift_standard_uncertainty": float(self.drift_standard_uncertainty),
            "reflection_count": int(self.reflection_count),
            "reduced_chi_squared": float(self.reduced_chi_squared),
            "weighted_profile_r": self.weighted_profile_r,
            "strain_relative_to_reference": self.strain_relative_to_reference,
            "parameter_correlation": (
                None
                if self.parameter_correlation is None
                else {
                    "names": list(self.correlation_parameter_names),
                    "matrix": self.parameter_correlation.tolist(),
                }
            ),
            "reflections": [
                {
                    "miller_indices": list(indices),
                    "two_theta_deg": float(angle),
                    "residual_two_theta_deg": float(residual),
                    "systematic_shift_deg": float(shift),
                }
                for indices, angle, residual, shift in zip(
                    self.miller_indices,
                    self.two_theta_deg,
                    self.residual_two_theta_deg,
                    self.systematic_shift_deg,
                    strict=True,
                )
            ],
        }

    def describe(self) -> str:
        """Return convention-explicit scientific prose about this determination."""

        method_prose = {
            "cohen": (
                "weighted linear least squares in sin^2(theta), which is linear in the components "
                "of the reciprocal metric tensor G* and therefore has no starting guess, no local "
                "minimum, and an analytic covariance"
            ),
            "average": (
                "an unweighted mean of the lattice parameter computed separately from each "
                "reflection, which removes random scatter as 1/sqrt(N) but cannot remove a "
                "systematic error at all, because that error depends on theta"
            ),
            "le_bail": (
                "whole-pattern decomposition with iteratively extracted reflection intensities, "
                "so that every measured point contributes and neither texture nor the atomic "
                "basis can bias the cell"
            ),
        }[self.method]
        parameters = ", ".join(self.free_parameter_names)
        cell = f"a = {self.a:.6f} +/- {self.a_standard_uncertainty:.6f} angstrom"
        if self.crystal_system not in {"cubic"}:
            cell += f", c = {self.c:.6f} +/- {self.c_standard_uncertainty:.6f} angstrom"
            cell += f", c/a = {self.axial_ratio:.6f}"
        if self.crystal_system in {"orthorhombic", "monoclinic", "triclinic"}:
            cell += f", b = {self.b:.6f} +/- {self.b_standard_uncertainty:.6f} angstrom"
        if self.crystal_system in {"monoclinic", "triclinic"}:
            cell += f", beta = {self.beta_deg:.5f} degrees"

        shifts = self.systematic_shift_deg
        systematic = str(self.settings.get("systematic", "none"))
        if self.method == "le_bail":
            # A whole-pattern fit refines the aberration itself rather than a
            # drift coefficient, and reports it in its own physical units. The
            # extrapolation field is "none" for such a result because no
            # extrapolation function was used -- which is not the same thing as
            # no correction having been made, and saying so would be wrong.
            units = {"displacement": "mm", "zero": "degrees 2*theta"}.get(systematic, "")
            drift = (
                (
                    f" A specimen displacement of {self.drift_coefficient:.5f} {units} was "
                    f"refined as part of the whole-pattern fit, rather than absorbed into the "
                    f"cell."
                    if systematic == "displacement"
                    else f" A detector zero of {self.drift_coefficient:.5f} {units} was refined "
                    f"as part of the whole-pattern fit, rather than absorbed into the cell."
                )
                if systematic in {"displacement", "zero"}
                else " No instrumental aberration was refined, so any zero-point, specimen "
                "displacement or transparency error is inside the quoted cell rather than "
                "removed from it; compare the goodness of fit against a run that refines one."
            )
        elif self.extrapolation == "none":
            drift = (
                " No systematic-error term was refined, so any uncorrected zero-point, specimen "
                "displacement or transparency error is inside the quoted cell rather than "
                "removed from it."
            )
        else:
            largest = float(np.max(np.abs(shifts))) if shifts.size else 0.0
            significance = (
                "significantly different from zero"
                if abs(self.drift_coefficient) > 2.0 * self.drift_standard_uncertainty
                else "not significantly different from zero, so the specimen and instrument were "
                "already well aligned"
            )
            drift = (
                f" A systematic-error term was refined against the {self.extrapolation} "
                f"extrapolation function, giving D = {self.drift_coefficient:.3e} +/- "
                f"{self.drift_standard_uncertainty:.1e}, which is {significance}. It moved the "
                f"lowest-angle reflection by up to {1000.0 * largest:.1f} millidegrees; the "
                f"function vanishes at theta = 90 degrees, so the reported cell is the "
                f"extrapolated one."
            )

        precision = (
            "This reaches the 1e-5 level that thermal-expansion and strain work needs"
            if self.relative_uncertainty < 5.0e-5
            else (
                "This is about 1e-4, useful for phase and composition work but marginal for strain"
                if self.relative_uncertainty < 5.0e-4
                else "This is about 1e-3, which is phase-identification precision and is not "
                "sufficient for strain measurement"
            )
        )
        fit_quality = (
            "the model describes the positions within their stated uncertainties"
            if 0.3 <= self.reduced_chi_squared <= 3.0
            else (
                "the residuals are larger than the position uncertainties allow, so an "
                "aberration remains uncorrected, the phase is not quite right, or the "
                "uncertainties are underestimated"
                if self.reduced_chi_squared > 3.0
                else "the residuals are smaller than the stated uncertainties, which usually "
                "means the position uncertainties are overestimated"
            )
        )
        strain = self.strain_relative_to_reference
        strain_prose = (
            ""
            if strain is None
            else (
                f" Relative to the reference cell the lattice strain along a is "
                f"{strain:+.3e}. This is a strain along the scattering vector of a symmetric "
                f"scan, that is normal to the specimen surface; converting it to a stress needs "
                f"measurements at several specimen tilts and the X-ray elastic constants of the "
                f"reflections used, which this result does not attempt."
            )
        )
        return (
            f"Lattice parameters of '{self.phase_name}' determined by {method_prose}. The "
            f"{self.crystal_system} system leaves {len(self.free_parameter_names)} free "
            f"reciprocal-cell parameter{'' if len(self.free_parameter_names) == 1 else 's'} "
            f"({parameters}), determined from "
            f"{self.reflection_count} reflections. {cell}. The relative uncertainty is "
            f"{self.relative_uncertainty:.2e}. {precision}.{drift} The reduced chi-squared is "
            f"{self.reduced_chi_squared:.3f}, so {fit_quality}.{strain_prose} "
            f"{_CITATION_CULLITY} {_CITATION_COHEN}"
        )


def _propagate_cell_uncertainty(
    components: np.ndarray,
    covariance: np.ndarray,
    constraint: np.ndarray,
) -> tuple[float, float, float]:
    """Return ``sigma(a), sigma(b), sigma(c)`` by propagating the fit covariance.

    The map from the free reciprocal parameters to the direct cell edges is
    smooth but not linear (it goes through a matrix inversion), so the
    covariance is propagated with a numerically differentiated Jacobian:
    ``sigma^2 = J C J^T``. Finite differences are used rather than an analytic
    derivative because the analytic form differs per crystal system and the
    numerical one demonstrably does not.
    """

    free = covariance.shape[0]
    base = _cell_from_reciprocal_tensor(components)[:3]
    jacobian = np.zeros((3, free), dtype=np.float64)
    parameters = np.linalg.lstsq(constraint, components, rcond=None)[0]
    for index in range(free):
        step = max(abs(parameters[index]) * 1.0e-6, 1.0e-12)
        shifted = parameters.copy()
        shifted[index] += step
        moved = _cell_from_reciprocal_tensor(constraint @ shifted)[:3]
        jacobian[:, index] = (np.asarray(moved) - np.asarray(base)) / step
    variances = np.diag(jacobian @ covariance @ jacobian.T)
    safe = np.sqrt(np.maximum(variances, 0.0))
    return (float(safe[0]), float(safe[1]), float(safe[2]))
