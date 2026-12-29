"""Lattice parameters from indexed peak positions, and the Nelson-Riley
extrapolation.

Private part of :mod:`pytex.diffraction.xrd_lattice_parameter`, which re-exports
its public names.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pytex.core.lattice import Phase
from pytex.diffraction._lattice_parameter_model import (
    EXTRAPOLATION_FUNCTIONS,
    ExtrapolationFunction,
    LatticeMethod,
    _cell_from_reciprocal_tensor,
    _constraint_matrix,
    _quadratic_rows,
    crystal_system_of,
    extrapolation_values,
)
from pytex.diffraction._lattice_parameter_result import (
    LatticeParameterResult,
    _propagate_cell_uncertainty,
)
from pytex.diffraction.xrd import RadiationSpec
from pytex.diffraction.xrd_indexing import IndexedReflection, PeakIndexing


@dataclass(frozen=True)
class _CellFit:
    """A solved cell before conversion: free parameters of the reciprocal tensor and their fit."""

    parameters: np.ndarray
    covariance: np.ndarray
    drift: float
    drift_uncertainty: float
    extrapolation: ExtrapolationFunction
    residual_sin_squared: np.ndarray
    reduced_chi_squared: float
    count: int
    correlation: np.ndarray | None = None
    correlation_names: tuple[str, ...] = ()


def _lattice_radiation(
    indexing: PeakIndexing, *, method: LatticeMethod, extrapolation: ExtrapolationFunction
) -> RadiationSpec:
    """The indexing's radiation, once the method and the extrapolation are known to be solvable."""

    if method not in {"cohen", "average"}:
        raise ValueError(
            "determine_lattice_parameters handles 'cohen' and 'average'; for 'le_bail' call "
            "determine_lattice_parameters_le_bail, which needs the measured profile."
        )
    if extrapolation not in EXTRAPOLATION_FUNCTIONS:
        raise ValueError(
            f"determine_lattice_parameters requires extrapolation in {EXTRAPOLATION_FUNCTIONS}."
        )
    if indexing.radiation is None:
        raise ValueError("determine_lattice_parameters needs the indexing to carry a radiation.")
    return indexing.radiation


def _surviving_reflections(
    indexing: PeakIndexing, minimum_two_theta_deg: float | None
) -> list[IndexedReflection]:
    """The indexed reflections at or above the angular cut; at least one must survive."""

    reflections = list(indexing.reflections)
    if minimum_two_theta_deg is not None:
        reflections = [
            item
            for item in reflections
            if item.peak.two_theta_deg >= float(minimum_two_theta_deg)
        ]
    if not reflections:
        raise ValueError(
            "No indexed reflection survives the angular restriction, so there is nothing to "
            "determine a cell from."
        )
    return reflections


def _average_cell(
    indices: np.ndarray,
    constraint: np.ndarray,
    observed: np.ndarray,
    sigma: np.ndarray,
    *,
    wavelength: float,
    names: tuple[str, ...],
    system: str,
) -> _CellFit:
    """One parameter per reflection, then their mean: defined only when the cell has one."""

    if len(names) != 1:
        raise ValueError(
            f"The 'average' method is defined only for a cubic cell. The {system} system "
            f"has {len(names)} free cell parameters, and a single reflection cannot "
            "determine more than one, so a lattice parameter per reflection does not exist. "
            "Use method='cohen'."
        )
    # One reflection, one parameter: solve each independently, then average.
    rows = _quadratic_rows(indices) @ constraint
    per_reflection = observed / (0.25 * wavelength**2 * rows[:, 0])
    parameters = np.array([float(np.mean(per_reflection))])
    count = per_reflection.size
    spread = float(np.std(per_reflection, ddof=1)) if count > 1 else 0.0
    standard_error = spread / np.sqrt(count) if count > 1 else float("inf")
    calculated = 0.25 * wavelength**2 * rows[:, 0] * parameters[0]
    residual_sin_squared = observed - calculated
    return _CellFit(
        parameters=parameters,
        covariance=np.array([[standard_error**2]]),
        drift=0.0,
        drift_uncertainty=0.0,
        extrapolation="none",
        residual_sin_squared=residual_sin_squared,
        reduced_chi_squared=(
            float(np.sum(np.square(residual_sin_squared / sigma)) / max(count - 1, 1))
            if count > 1
            else float("nan")
        ),
        count=count,
    )


def _parameter_correlation(full_covariance: np.ndarray) -> np.ndarray:
    """The correlation matrix of the fitted parameters, with undefined entries set to zero.

    The correlation, not only the variances: a cell parameter strongly correlated with D is one
    the scan cannot separate from the systematic error, which the per-parameter uncertainty
    states only implicitly.
    """

    scale = np.sqrt(np.maximum(np.diag(full_covariance), 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        correlation = full_covariance / np.outer(scale, scale)
    correlation = np.where(np.isfinite(correlation), correlation, 0.0)
    np.fill_diagonal(correlation, 1.0)
    clipped: np.ndarray = np.clip(correlation, -1.0, 1.0)
    return clipped


def _cohen_cell(
    indices: np.ndarray,
    constraint: np.ndarray,
    observed: np.ndarray,
    sigma: np.ndarray,
    *,
    angles: np.ndarray,
    wavelength: float,
    names: tuple[str, ...],
    system: str,
    extrapolation: ExtrapolationFunction,
) -> _CellFit:
    """Cohen's weighted least squares, with a drift column D when an extrapolation is used."""

    design = 0.25 * wavelength**2 * (_quadratic_rows(indices) @ constraint)
    if extrapolation != "none":
        drift_column = observed * extrapolation_values(angles, function=extrapolation)
        design = np.column_stack([design, drift_column])
    free = design.shape[1]
    if angles.size < free:
        raise ValueError(
            f"A {system} determination with the '{extrapolation}' term needs at least "
            f"{free} indexed reflections and was given {angles.size}."
        )
    weights = 1.0 / sigma
    weighted_design = design * weights[:, None]
    weighted_observed = observed * weights
    solution, *_ = np.linalg.lstsq(weighted_design, weighted_observed, rcond=None)
    residual_sin_squared = observed - design @ solution
    degrees_of_freedom = max(angles.size - free, 1)
    reduced_chi_squared = float(
        np.sum(np.square(residual_sin_squared / sigma)) / degrees_of_freedom
    )
    normal = weighted_design.T @ weighted_design
    try:
        full_covariance = np.linalg.inv(normal) * reduced_chi_squared
    except np.linalg.LinAlgError as error:  # pragma: no cover - singular designs
        raise ValueError(
            "The least-squares design matrix is singular: the indexed reflections do not "
            "determine every free cell parameter. This happens when, for example, no "
            "reflection with a non-zero l index was indexed in a hexagonal pattern."
        ) from error
    correlation = _parameter_correlation(full_covariance)
    correlation_names = tuple(names) + (("D",) if extrapolation != "none" else ())
    if extrapolation != "none":
        return _CellFit(
            parameters=solution[:-1],
            covariance=full_covariance[:-1, :-1],
            drift=float(solution[-1]),
            drift_uncertainty=float(np.sqrt(max(full_covariance[-1, -1], 0.0))),
            extrapolation=extrapolation,
            residual_sin_squared=residual_sin_squared,
            reduced_chi_squared=reduced_chi_squared,
            count=int(angles.size),
            correlation=correlation,
            correlation_names=correlation_names,
        )
    return _CellFit(
        parameters=solution,
        covariance=full_covariance,
        drift=0.0,
        drift_uncertainty=0.0,
        extrapolation=extrapolation,
        residual_sin_squared=residual_sin_squared,
        reduced_chi_squared=reduced_chi_squared,
        count=int(angles.size),
        correlation=correlation,
        correlation_names=correlation_names,
    )


def determine_lattice_parameters(
    indexing: PeakIndexing,
    phase: Phase,
    *,
    method: LatticeMethod = "cohen",
    extrapolation: ExtrapolationFunction = "nelson_riley",
    minimum_two_theta_deg: float | None = None,
    name: str | None = None,
) -> LatticeParameterResult:
    """Determine a unit cell from indexed peak positions.

    Purpose
    -------
    Produce the most precise lattice parameter the measured positions support,
    with a standard uncertainty that can be compared against another
    measurement, and with the systematic error removed rather than averaged
    over.

    Method
    ------
    Bragg's law in the form that makes this a *linear* problem:

    ``sin^2(theta) = (lambda^2 / 4) h^T G* h``

    where ``G*`` is the reciprocal metric tensor. The quadratic form expands as
    a dot product with the six independent components of ``G*`` against the row
    ``[h^2, k^2, l^2, 2hk, 2hl, 2kl]``, and the crystal system supplies a
    constraint matrix reducing those six to the one (cubic) to six (triclinic)
    genuinely free parameters. For the hexagonal system, ``a* = b*`` and
    ``gamma* = 60`` degrees give ``G*12 = G*11 / 2``, and the quadratic form
    collapses to the familiar ``A (h^2 + hk + k^2) + C l^2`` -- obtained as a
    consequence of the symmetry rather than written in as a special case.

    A systematic-error column is appended:

    ``sin^2(theta)_obs = (lambda^2 / 4) h^T G* h + D sin^2(theta) f(theta)``

    Observations are weighted by ``1 / sigma^2(sin^2 theta)``, with
    ``sigma(sin^2 theta) = sin(2 theta) sigma(2 theta) / 2`` propagated from
    each peak's own fitted position uncertainty. High-angle reflections
    therefore dominate, which is correct: ``Delta d / d = -cot(theta)
    Delta theta`` makes them intrinsically more informative, and this weighting
    is the quantitative form of that fact.

    The normal equations are solved once. The covariance is
    ``(X^T W X)^-1`` scaled by the reduced chi-squared, and the cell
    uncertainties are propagated through the reciprocal-to-direct inversion
    with a numerically differentiated Jacobian.

    ``method="average"`` instead computes ``a`` separately from every
    reflection and takes the unweighted mean, reporting the standard error of
    that mean. It is offered for comparison and is available for cubic cells
    only, because outside the cubic system one reflection cannot determine two
    cell parameters and a "lattice parameter per reflection" does not exist.

    Parameters
    ----------
    indexing
        Indexed reflections, from
        :func:`~pytex.diffraction.xrd_indexing.index_peaks`.
    phase
        The phase whose symmetry constrains the cell, and whose lattice is
        retained as the reference for a strain.
    method
        ``"cohen"`` (default) or ``"average"``. For ``"le_bail"`` call
        :func:`determine_lattice_parameters_le_bail`, which needs the whole
        profile rather than a peak list.
    extrapolation
        The systematic-error function, one of
        :data:`EXTRAPOLATION_FUNCTIONS`. Ignored by ``"average"``, which by
        construction cannot correct a systematic error.
    minimum_two_theta_deg
        Discard reflections below this angle. Restricting a determination to
        high angles is the crudest systematic-error defence and is worth
        comparing against a refined drift term.
    name
        Ignored placeholder for symmetry with the other constructors; the
        phase name is used.

    Returns
    -------
    LatticeParameterResult
        The determined cell, its uncertainties, the drift term, and the
        per-reflection residuals.

    Raises
    ------
    ValueError
        If the method or extrapolation is unknown, the indexing carries no
        radiation, ``"average"`` is asked for a non-cubic cell, or there are
        fewer reflections than free parameters.

    See Also
    --------
    determine_lattice_parameters_le_bail : the whole-pattern alternative.
    nelson_riley_extrapolation : the classical graphical form of the same idea.

    Notes
    -----
    Read :attr:`LatticeParameterResult.systematic_shift_deg` before believing
    the result. If the drift term moved the peaks by far more than their
    position uncertainties, it did real work and the uncorrected cell would
    have been wrong; if it moved them by less, the specimen was well aligned
    and the two answers should agree.
    """

    radiation = _lattice_radiation(indexing, method=method, extrapolation=extrapolation)
    reflections = _surviving_reflections(indexing, minimum_two_theta_deg)

    system = crystal_system_of(phase)
    names, constraint = _constraint_matrix(system)
    wavelength = float(radiation.wavelength_angstrom)

    angles = np.array([item.peak.two_theta_deg for item in reflections], dtype=np.float64)
    uncertainties = np.array(
        [item.peak.two_theta_standard_uncertainty_deg for item in reflections],
        dtype=np.float64,
    )
    indices = np.array([item.miller_indices for item in reflections], dtype=np.float64)
    miller = tuple(item.miller_indices for item in reflections)

    theta = np.deg2rad(0.5 * angles)
    observed = np.square(np.sin(theta))
    # sigma(sin^2 theta) = |d(sin^2 theta) / d(2 theta)| sigma(2 theta)
    #                    = sin(2 theta) sigma(2 theta) / 2, in radians.
    sigma = 0.5 * np.abs(np.sin(2.0 * theta)) * np.deg2rad(uncertainties)
    sigma = np.maximum(sigma, 1.0e-12)

    if method == "average":
        fit = _average_cell(
            indices, constraint, observed, sigma, wavelength=wavelength, names=names, system=system
        )
    else:
        fit = _cohen_cell(
            indices,
            constraint,
            observed,
            sigma,
            angles=angles,
            wavelength=wavelength,
            names=names,
            system=system,
            extrapolation=extrapolation,
        )
    parameters = fit.parameters
    covariance = fit.covariance
    residual_sin_squared = fit.residual_sin_squared

    components = constraint @ parameters
    cell = _cell_from_reciprocal_tensor(components)
    sigma_a, sigma_b, sigma_c = _propagate_cell_uncertainty(components, covariance, constraint)

    # Residuals converted back to degrees for a reader who thinks in angles.
    residual_deg = np.rad2deg(
        2.0 * residual_sin_squared / np.maximum(np.abs(np.sin(2.0 * theta)), 1.0e-12)
    )

    return LatticeParameterResult(
        method=method,
        phase_name=indexing.phase_name,
        crystal_system=system,
        a=cell[0],
        b=cell[1],
        c=cell[2],
        alpha_deg=cell[3],
        beta_deg=cell[4],
        gamma_deg=cell[5],
        a_standard_uncertainty=sigma_a,
        b_standard_uncertainty=sigma_b,
        c_standard_uncertainty=sigma_c,
        free_parameter_names=names,
        extrapolation=fit.extrapolation,
        drift_coefficient=fit.drift,
        drift_standard_uncertainty=fit.drift_uncertainty,
        reflection_count=fit.count,
        reduced_chi_squared=fit.reduced_chi_squared,
        residual_two_theta_deg=residual_deg,
        miller_indices=miller,
        two_theta_deg=angles,
        reference_lattice=phase.lattice,
        settings={
            "wavelength_angstrom": wavelength,
            "source_indexing": indexing.name,
            "minimum_two_theta_deg": float(minimum_two_theta_deg or 0.0),
        },
        parameter_correlation=fit.correlation,
        correlation_parameter_names=fit.correlation_names,
    )


def nelson_riley_extrapolation(
    indexing: PeakIndexing,
    phase: Phase,
    *,
    function: ExtrapolationFunction = "nelson_riley",
) -> dict[str, np.ndarray | float]:
    """Return the classical ``a`` versus ``f(theta)`` extrapolation, for teaching.

    Purpose
    -------
    Reproduce the plot that made precise parameter measurement possible before
    least squares was routine, and that still explains *why* it works better
    than any amount of prose: the per-reflection values fall on a straight
    line, and where that line meets ``f(theta) = 0`` is the answer.

    Method
    ------
    A lattice parameter is computed from each reflection independently and
    plotted against the extrapolation function. The straight-line fit is
    unweighted, exactly as the graphical construction is, and its intercept is
    the extrapolated parameter. Comparing that intercept with the value from
    :func:`determine_lattice_parameters` shows what weighting and a joint
    solution buy.

    Parameters
    ----------
    indexing
        Indexed reflections.
    phase
        The phase; must be cubic, since a per-reflection lattice parameter
        exists only when the cell has one free parameter.
    function
        The extrapolation function for the abscissa.

    Returns
    -------
    dict
        ``"extrapolation_function"`` and ``"lattice_parameter"`` arrays for the
        plot, plus the fitted ``"intercept"`` and ``"slope"``.

    Raises
    ------
    ValueError
        If the phase is not cubic, or fewer than two reflections are indexed.
    """

    system = crystal_system_of(phase)
    if system != "cubic":
        raise ValueError(
            f"A per-reflection lattice parameter exists only for a cubic cell; the {system} "
            "system needs a joint solution. Use determine_lattice_parameters."
        )
    if indexing.radiation is None:
        raise ValueError("nelson_riley_extrapolation needs the indexing to carry a radiation.")
    if len(indexing.reflections) < 2:
        raise ValueError("An extrapolation needs at least two indexed reflections.")

    wavelength = float(indexing.radiation.wavelength_angstrom)
    angles = np.array(
        [item.peak.two_theta_deg for item in indexing.reflections], dtype=np.float64
    )
    sums = np.array(
        [sum(value**2 for value in item.miller_indices) for item in indexing.reflections],
        dtype=np.float64,
    )
    spacings = wavelength / (2.0 * np.sin(np.deg2rad(0.5 * angles)))
    per_reflection = spacings * np.sqrt(sums)
    abscissa = extrapolation_values(angles, function=function)
    slope, intercept = np.polyfit(abscissa, per_reflection, 1)
    return {
        "extrapolation_function": abscissa,
        "lattice_parameter": per_reflection,
        "two_theta_deg": angles,
        "intercept": float(intercept),
        "slope": float(slope),
    }
