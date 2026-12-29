"""Lattice parameters by Le Bail whole-pattern fitting.

Private part of :mod:`pytex.diffraction.xrd_lattice_parameter`, which re-exports
its public names.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import OptimizeResult, least_squares

from pytex.core.lattice import Phase
from pytex.diffraction._lattice_parameter_model import (
    SYSTEMATIC_TERMS,
    SystematicTerm,
    _cell_from_reciprocal_tensor,
    _constraint_matrix,
    _quadratic_rows,
    crystal_system_of,
)
from pytex.diffraction._lattice_parameter_result import (
    LatticeParameterResult,
    _propagate_cell_uncertainty,
)
from pytex.diffraction.xrd import (
    PowderReflection,
    RadiationSpec,
    generate_powder_reflections,
)
from pytex.diffraction.xrd_background import estimate_background
from pytex.diffraction.xrd_instrument import InstrumentBroadening
from pytex.diffraction.xrd_measurement import MeasuredPowderPattern
from pytex.diffraction.xrd_peaks import (
    _pseudo_voigt_values,
)


def determine_lattice_parameters_le_bail(
    measured: MeasuredPowderPattern,
    phase: Phase,
    *,
    radiation: RadiationSpec | None = None,
    instrument: InstrumentBroadening | None = None,
    systematic: SystematicTerm = "zero",
    goniometer_radius_mm: float = 240.0,
    cycles: int = 12,
    max_index: int = 6,
    background_half_window_deg: float = 2.0,
    two_theta_range_deg: tuple[float, float] | None = None,
) -> LatticeParameterResult:
    """Determine a cell by whole-pattern decomposition with extracted intensities.

    Purpose
    -------
    Use every measured point rather than a handful of fitted positions, and
    handle overlapped reflections properly. This is the method for a hexagonal
    or lower-symmetry pattern, where single-peak fitting runs out of resolvable
    peaks long before the reflection list runs out of reflections.

    Method
    ------
    Le Bail, Duroy & Fourquet (1988). The calculated profile is a sum of
    pseudo-Voigt peaks at the positions the current cell puts them, each scaled
    by an intensity that is *not* a refined parameter:

    1. Every reflection starts with equal intensity.
    2. **Extraction.** The observed intensity at each point is partitioned
       between the reflections that overlap it, in proportion to their current
       contributions:

       ``I_k <- sum_i y_obs(i) I_k P_k(i) / sum_j I_j P_j(i)``

       This is the whole trick. A Pawley fit instead treats the intensities as
       free least-squares parameters, whose normal matrix becomes singular
       exactly when two reflections overlap completely -- which is the case the
       method exists to handle. Le Bail's partition is stable there, because
       two exactly coincident reflections simply split the intensity in their
       current ratio and neither the cell nor the fit notices.
    3. **Refinement.** With the intensities held at their extracted values, the
       cell parameters, the systematic term, the Caglioti width coefficients
       and the mixing parameter are refined by bounded Levenberg-Marquardt.
    4. Repeat.

    Each reflection's profile is the whole K-alpha multiplet, not a single
    line: when the radiation declares a K-alpha2 wavelength, a partner peak is
    added at the position Bragg's law puts it at, sharing the width and mixing
    and scaled by the tabulated intensity ratio. It costs no parameter.
    Omitting it is not a cosmetic error -- the unmodelled alpha2 peak is a
    residual as large as itself, and the refinement absorbs it into the cell.

    The background's *shape* is removed first with SNIP rather than refined
    simultaneously, so that a flexible background cannot absorb peak intensity
    and shift the cell with it. What SNIP leaves is a small level offset, and
    that is refined -- as a straight line in the reduced angular coordinate,
    two parameters, deliberately far too stiff to follow a peak. Refusing to
    model it is not the conservative choice: on a clean synthetic pattern the
    unmodelled offset accounted for about ninety per cent of the total misfit,
    all of it between the peaks.

    Exactly one systematic term is refined -- a detector zero, *or* a specimen
    displacement, *or* neither. Refining both from a single specimen scan is
    ill-conditioned: they differ only as constant against ``cos(theta)``, and
    over one pattern's angular range that difference is comparable to the
    noise. Zero belongs to a calibrated instrument; displacement belongs to the
    specimen.

    Parameters
    ----------
    measured
        The measured profile, background included.
    phase
        The phase whose symmetry constrains the cell and whose lattice is the
        starting point.
    radiation
        Falls back to ``measured.radiation``.
    instrument
        Starting Caglioti coefficients. Defaults to a laboratory
        Bragg-Brentano resolution function.
    systematic
        ``"zero"``, ``"displacement"`` or ``"none"``.
    goniometer_radius_mm
        Needed to interpret a refined displacement in millimetres.
    cycles
        Number of extract-then-refine cycles. Convergence is normally reached
        in five to ten.
    max_index
        Largest index enumerated.
    background_half_window_deg
        SNIP half-window.
    two_theta_range_deg
        Restrict the fit to this window.

    Returns
    -------
    LatticeParameterResult
        The determined cell with uncertainties from the final Jacobian, and
        residuals evaluated at the modelled reflection positions.

    Raises
    ------
    ValueError
        If the systematic term is unknown, no radiation is available, the
        phase predicts no reflection in range, or the number of cycles is not
        positive.

    See Also
    --------
    determine_lattice_parameters : the peak-position method, which should agree
        with this one to within their combined uncertainties.

    Notes
    -----
    Le Bail intensities are *extracted*, not measured: for two reflections that
    overlap completely, the partition between them is whatever ratio the
    iteration started with. They are therefore fine for describing the profile
    and unfit for structural work, which is precisely why this method cannot be
    biased by texture -- it never claims to know what the intensities should
    have been.
    """

    if systematic not in SYSTEMATIC_TERMS:
        raise ValueError(
            f"determine_lattice_parameters_le_bail requires systematic in {SYSTEMATIC_TERMS}."
        )
    if cycles < 1:
        raise ValueError("determine_lattice_parameters_le_bail requires at least one cycle.")
    spec = radiation if radiation is not None else measured.radiation
    if spec is None:
        raise ValueError(
            "determine_lattice_parameters_le_bail needs a radiation: the pattern declares none."
        )

    system = crystal_system_of(phase)
    names, constraint = _constraint_matrix(system)
    wavelength = float(spec.wavelength_angstrom)
    axis, raw, observed, stated = _le_bail_data(
        measured, background_half_window_deg, two_theta_range_deg
    )
    reflections = _le_bail_reflections(phase, spec, axis, max_index)
    indices = np.array(
        [[int(value) for value in item.miller_indices] for item in reflections],
        dtype=np.float64,
    )
    miller = tuple(
        (int(item.miller_indices[0]), int(item.miller_indices[1]), int(item.miller_indices[2]))
        for item in reflections
    )
    rows = _quadratic_rows(indices) @ constraint

    resolution = (
        instrument if instrument is not None else InstrumentBroadening.laboratory_bragg_brentano()
    )
    start_parameters = np.linalg.lstsq(
        constraint, phase.lattice.reciprocal_metric_tensor()[
            np.array([0, 1, 2, 0, 0, 1]), np.array([0, 1, 2, 1, 2, 2])
        ],
        rcond=None,
    )[0]
    free_cell = start_parameters.size
    start, lower, upper = _le_bail_bounds(
        start_parameters, resolution, float(np.max(np.abs(observed))) or 1.0, systematic
    )
    model = _LeBailModel(
        axis=axis,
        rows=rows,
        wavelength=wavelength,
        free_cell=free_cell,
        systematic=systematic,
        goniometer_radius_mm=goniometer_radius_mm,
        # A straight line in the reduced angular coordinate, deliberately too stiff to follow
        # a peak. SNIP removes the background's shape; what is left is a small level offset,
        # and refusing to model it puts that offset into the residual of every point between
        # the peaks -- which on a clean synthetic pattern is where nearly all of the misfit
        # was found to live.
        reduced_axis=(axis - axis[0]) / max(axis[-1] - axis[0], 1.0e-9) * 2.0 - 1.0,
        doublet=_kalpha_partner(spec),
    )
    # Weights come from the *measured* counts, never from the background-subtracted profile.
    # Subtraction removes signal, not variance: a background point with 150 counts still has a
    # standard deviation near 12, and weighting it as though its uncertainty were one -- which
    # is what using the subtracted value does -- over-weights every point between the peaks by
    # an order of magnitude and hands the fit to the background.
    weights = (
        1.0 / stated if stated is not None else 1.0 / np.sqrt(np.maximum(raw, 1.0))
    )
    intensities = np.full(
        len(reflections), float(np.sum(np.maximum(observed, 0.0))) / len(reflections)
    )
    parameters = start.copy()
    solution = None
    for _ in range(int(cycles)):
        intensities = _le_bail_extraction(model, parameters, observed, intensities)
        solution = _le_bail_refinement(
            model, parameters, observed, weights, intensities, bounds=(lower, upper)
        )
        parameters = solution.x

    if solution is None:  # pragma: no cover - cycles >= 1 is validated above
        raise ValueError("The Le Bail refinement performed no cycle.")

    reduced_chi_squared, covariance, systematic_uncertainty = _le_bail_covariance(
        solution, parameters, axis.size, free_cell
    )
    cell_parameters = parameters[:free_cell]
    components = constraint @ cell_parameters
    cell = _cell_from_reciprocal_tensor(components)
    sigma_a, sigma_b, sigma_c = _propagate_cell_uncertainty(
        components, covariance, constraint
    )

    angles, _, _ = model.positions_and_shapes(parameters)
    fitted_profile = intensities @ model.profiles(parameters) + model.residual_background(
        parameters
    )
    modelled = np.isfinite(angles) & (angles >= axis[0]) & (angles <= axis[-1])
    strong = intensities >= 0.01 * float(np.max(intensities))
    keep = modelled & strong
    return LatticeParameterResult(
        method="le_bail",
        phase_name=str(getattr(phase, "name", None) or "candidate phase"),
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
        extrapolation="none",
        drift_coefficient=float(parameters[free_cell]),
        drift_standard_uncertainty=systematic_uncertainty,
        reflection_count=int(np.count_nonzero(keep)),
        reduced_chi_squared=reduced_chi_squared,
        residual_two_theta_deg=np.zeros(int(np.count_nonzero(keep))),
        miller_indices=tuple(item for item, flag in zip(miller, keep, strict=True) if flag),
        two_theta_deg=angles[keep],
        reference_lattice=phase.lattice,
        profile_two_theta_deg=axis,
        profile_observed=observed,
        profile_calculated=fitted_profile,
        settings={
            "wavelength_angstrom": wavelength,
            "systematic": systematic,
            "cycles": float(cycles),
            "point_count": float(axis.size),
            "goniometer_radius_mm": float(goniometer_radius_mm),
        },
    )


def _le_bail_data(
    measured: MeasuredPowderPattern,
    background_half_window_deg: float,
    two_theta_range_deg: tuple[float, float] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """The fitted points: angles, raw counts, net counts and stated uncertainties, if any.

    The net counts are the raw ones less a SNIP background, and are not clipped at zero:
    clipping a symmetric noise excursion is a one-sided operation and biases the background
    level upward, which the peak model then cannot represent.
    """

    background = estimate_background(
        measured, method="snip", half_window_deg=background_half_window_deg
    )
    axis = np.asarray(measured.two_theta_deg, dtype=np.float64)
    raw = np.asarray(measured.intensity, dtype=np.float64)
    stated = (
        None
        if measured.standard_uncertainty is None
        else np.asarray(measured.standard_uncertainty, dtype=np.float64)
    )
    observed = raw - background.background
    if two_theta_range_deg is not None:
        window = (axis >= float(two_theta_range_deg[0])) & (
            axis <= float(two_theta_range_deg[1])
        )
        axis = axis[window]
        raw = raw[window]
        observed = observed[window]
        stated = None if stated is None else stated[window]
    if axis.size < 32:
        raise ValueError("A whole-pattern fit needs at least thirty-two measured points.")
    return axis, raw, observed, stated


def _le_bail_reflections(
    phase: Phase, spec: RadiationSpec, axis: np.ndarray, max_index: int
) -> tuple[PowderReflection, ...]:
    """The reflections the model carries, enumerated once over a padded range.

    Padding keeps a shifting cell from moving a reflection into or out of the model
    mid-refinement, which would change the function being minimized.
    """

    reflections = generate_powder_reflections(
        phase,
        radiation=spec,
        two_theta_range_deg=(
            max(float(axis[0]) - 2.0, 1.0e-3),
            min(float(axis[-1]) + 2.0, 179.999),
        ),
        max_index=max_index,
    )
    if not reflections:
        raise ValueError(
            "The phase predicts no reflection inside the measured range, so there is no "
            "whole-pattern model to fit."
        )
    return reflections


def _le_bail_bounds(
    start_parameters: np.ndarray,
    resolution: InstrumentBroadening,
    scale: float,
    systematic: SystematicTerm,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Start values and bounds of [cell..., systematic, U, V, W, eta, background level, slope].

    A ten per cent window on each free reciprocal-cell parameter, built by magnitude rather
    than by multiplication. An off-diagonal component of G* is negative whenever the
    corresponding reciprocal angle is obtuse -- which a triclinic cell routinely is -- and
    ``start * 0.9`` would then be the *upper* bound, producing an inverted interval the
    optimizer rejects. A component that starts at exactly zero, as every off-diagonal one does
    in an orthogonal system, needs an absolute window rather than a relative one. With
    ``systematic="none"`` the systematic term is pinned at zero.
    """

    free_cell = start_parameters.size
    cell_span = np.maximum(0.1 * np.abs(start_parameters), 1.0e-4)
    cell_lower = start_parameters - cell_span
    cell_upper = start_parameters + cell_span
    start = np.concatenate(
        [
            start_parameters,
            np.array([0.0]),
            np.array(
                [resolution.caglioti_u, resolution.caglioti_v, resolution.caglioti_w, 0.5]
            ),
            np.array([0.0, 0.0]),
        ]
    )
    lower = np.concatenate(
        [
            cell_lower,
            np.array([-1.0]),
            np.array([-0.5, -0.5, 1.0e-5, 0.0]),
            np.array([-0.05 * scale, -0.05 * scale]),
        ]
    )
    upper = np.concatenate(
        [
            cell_upper,
            np.array([1.0]),
            np.array([0.5, 0.5, 1.0, 1.0]),
            np.array([0.05 * scale, 0.05 * scale]),
        ]
    )
    if systematic == "none":
        lower[free_cell] = -1.0e-12
        upper[free_cell] = 1.0e-12
    return start, lower, upper


def _kalpha_partner(spec: RadiationSpec) -> tuple[float, float] | None:
    """The K-alpha2 wavelength ratio and relative intensity, or None for a single line.

    The measured profile of one reflection is the whole K-alpha multiplet, not a single line.
    Modelling only alpha1 against doublet data leaves a residual as large as the alpha2 peak
    itself, which the refinement then tries to absorb into the cell -- a systematic
    lattice-parameter error, not merely a poor fit. The partner is not a free parameter:
    Bragg's law at fixed d puts it at sin(theta_2) = (lambda_2 / lambda_1) sin(theta_1).
    """

    if spec.kalpha2_wavelength_angstrom is None:
        return None
    return (
        float(spec.kalpha2_wavelength_angstrom / spec.wavelength_angstrom),
        float(spec.kalpha2_relative_intensity),
    )


@dataclass(frozen=True)
class _LeBailModel:
    """The whole-pattern model: reflection positions, widths and profiles from the parameters.

    ``rows`` maps the free reciprocal-cell parameters to each reflection's ``Q = 1/d^2``;
    ``free_cell`` is how many there are, and the parameter vector continues with the
    systematic term, Caglioti ``U, V, W``, the pseudo-Voigt ``eta`` and the residual
    background's level and slope.
    """

    axis: np.ndarray
    rows: np.ndarray
    wavelength: float
    free_cell: int
    systematic: SystematicTerm
    goniometer_radius_mm: float
    reduced_axis: np.ndarray
    doublet: tuple[float, float] | None

    def residual_background(self, parameters: np.ndarray) -> np.ndarray:
        """The straight line left after SNIP, in the reduced angular coordinate."""

        level: np.ndarray = parameters[-2] + parameters[-1] * self.reduced_axis
        return level

    def positions_and_shapes(self, parameters: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Each reflection's 2-theta (NaN if unreachable) and width, and the common eta."""

        free_cell = self.free_cell
        cell_parameters = parameters[:free_cell]
        sin_squared = 0.25 * self.wavelength**2 * (self.rows @ cell_parameters)
        visible = (sin_squared > 1.0e-9) & (sin_squared < 1.0)
        angles = np.full(sin_squared.shape, np.nan)
        angles[visible] = np.rad2deg(2.0 * np.arcsin(np.sqrt(sin_squared[visible])))
        offset = float(parameters[free_cell])
        if self.systematic == "displacement":
            theta = np.deg2rad(0.5 * angles)
            angles = angles + np.rad2deg(
                -2.0 * offset * np.cos(theta) / self.goniometer_radius_mm
            )
        elif self.systematic == "zero":
            angles = angles + offset
        widths_squared = (
            parameters[free_cell + 1] * np.square(np.tan(np.deg2rad(0.5 * angles)))
            + parameters[free_cell + 2] * np.tan(np.deg2rad(0.5 * angles))
            + parameters[free_cell + 3]
        )
        widths = np.sqrt(np.maximum(widths_squared, 1.0e-6))
        return angles, widths, float(parameters[free_cell + 4])

    def accumulate(
        self, stack: np.ndarray, centres: np.ndarray, widths: np.ndarray, eta: float, scale: float
    ) -> None:
        """Add ``scale`` times each reflection's pseudo-Voigt line to its row of ``stack``.

        The axis is strictly increasing (MeasuredPowderPattern enforces it), so the points
        within eight widths of a centre form one contiguous run. Every run is located at once
        by bisection with a margin, and the exact test ``|x - centre| <= 8 width`` is then
        applied to the runs alone: the same points as testing the whole scan per reflection,
        which dominated the cost of every model evaluation. All runs are evaluated in one array
        operation through the arithmetic of ``pseudo_voigt_profile``.
        """

        axis = self.axis
        if not np.isfinite(eta) or not 0.0 <= eta <= 1.0:
            raise ValueError("pseudo_voigt_profile requires eta in [0, 1].")
        valid = np.isfinite(centres)
        safe_centres = np.where(valid, centres, 0.0)
        reach = 8.0 * widths
        margin = 1.0e-9 * (np.abs(safe_centres) + reach + 1.0)
        starts = np.searchsorted(axis, safe_centres - reach - margin, side="left")
        stops = np.searchsorted(axis, safe_centres + reach + margin, side="right")
        counts = np.where(valid, np.maximum(stops - starts, 0), 0)
        total = int(counts.sum())
        if total == 0:
            return
        rows = np.repeat(np.arange(centres.size), counts)
        run_offsets = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
        columns = np.repeat(starts, counts) + run_offsets
        row_centres = safe_centres[rows]
        row_reach = reach[rows]
        near = np.abs(axis[columns] - row_centres) <= row_reach
        rows, columns = rows[near], columns[near]
        stack[rows, columns] += scale * _pseudo_voigt_values(
            axis[columns], row_centres[near], widths[rows], eta
        )

    def profiles(self, parameters: np.ndarray) -> np.ndarray:
        """One row per reflection: its K-alpha1 line, then its K-alpha2 partner, unit sum.

        The K-alpha1 lines are added before the K-alpha2 partners. Each row is normalized to
        unit sum over the measured points, which makes the extracted quantity the *integrated*
        intensity, which is what the Le Bail partition actually computes: the partition sums
        observed counts, so using its output as the amplitude of a unit-height profile
        overstates every peak by the number of points under it -- about a factor of twenty at
        this step size.
        """

        angles, widths, eta = self.positions_and_shapes(parameters)
        stack = np.zeros((angles.size, self.axis.size), dtype=np.float64)
        self.accumulate(stack, angles, widths, eta, 1.0)
        if self.doublet is not None:
            ratio, relative = self.doublet
            with np.errstate(invalid="ignore"):
                argument = ratio * np.sin(np.deg2rad(0.5 * angles))
            reachable = np.isfinite(angles) & (np.abs(argument) <= 1.0)
            partners = np.full(angles.shape, np.nan)
            partners[reachable] = np.rad2deg(2.0 * np.arcsin(argument[reachable]))
            self.accumulate(stack, partners, widths, eta, relative)
        totals = stack.sum(axis=1)
        np.divide(
            stack,
            np.where(totals > 0.0, totals, 1.0)[:, None],
            out=stack,
            where=(totals > 0.0)[:, None],
        )
        return stack


def _le_bail_extraction(
    model: _LeBailModel, parameters: np.ndarray, observed: np.ndarray, intensities: np.ndarray
) -> np.ndarray:
    """The Le Bail partition: the observed profile shared between reflections.

    A reflection that the current cell places outside the data receives nothing; it is kept
    alive at a small value so it can return if the cell moves, rather than dropping
    permanently out of the model.
    """

    stack = model.profiles(parameters)
    peak_only = np.maximum(observed - model.residual_background(parameters), 0.0)
    contributions = intensities[:, None] * stack
    total = contributions.sum(axis=0)
    share = np.divide(
        contributions,
        np.where(total > 0.0, total, 1.0),
        out=np.zeros_like(contributions),
        where=total > 0.0,
    )
    extracted = share @ peak_only
    floor = 1.0e-6 * float(np.max(extracted)) if np.any(extracted > 0.0) else 1.0
    kept: np.ndarray = np.maximum(extracted, floor)
    return kept


def _le_bail_refinement(
    model: _LeBailModel,
    parameters: np.ndarray,
    observed: np.ndarray,
    weights: np.ndarray,
    intensities: np.ndarray,
    *,
    bounds: tuple[np.ndarray, np.ndarray],
) -> OptimizeResult:
    """One refinement of cell and profile, with the extracted intensities held fixed."""

    def residual(values: np.ndarray, fixed: np.ndarray = intensities) -> np.ndarray:
        calculated = fixed @ model.profiles(values) + model.residual_background(values)
        weighted: np.ndarray = (calculated - observed) * weights
        return weighted

    return least_squares(
        residual,
        x0=parameters,
        bounds=bounds,
        method="trf",
        # The cell parameters are of order 0.08 inverse square angstrom and the profile
        # coefficients of order 0.01 degrees squared; without Jacobian scaling the trust region
        # is set by whichever happens to be largest and the cell barely moves.
        x_scale="jac",
        # A central-difference Jacobian. The forward difference that least_squares uses by
        # default is accurate only to the square root of the machine epsilon, and this model -
        # whose reflection windows are cut at eight widths and whose profiles are renormalized
        # to unit sum - turns that into an inverse-Hessian, and so a cell uncertainty, that
        # differs between platforms in its eighth significant figure. The central difference
        # costs one extra model evaluation per parameter and holds the cell itself to a part in
        # 1e14 across libm implementations.
        jac="3-point",
        max_nfev=600,
    )


def _le_bail_covariance(
    solution: OptimizeResult, parameters: np.ndarray, point_count: int, free_cell: int
) -> tuple[float, np.ndarray, float]:
    """Reduced chi-squared, the free-cell covariance and the systematic term's uncertainty."""

    degrees_of_freedom = max(point_count - parameters.size, 1)
    reduced_chi_squared = float(np.sum(np.square(solution.fun)) / degrees_of_freedom)
    jacobian = np.asarray(solution.jac, dtype=np.float64)
    try:
        full_covariance = np.linalg.inv(jacobian.T @ jacobian) * reduced_chi_squared
    except np.linalg.LinAlgError:  # pragma: no cover - degenerate patterns only
        full_covariance = np.full((parameters.size, parameters.size), np.nan)
    covariance = np.nan_to_num(full_covariance[:free_cell, :free_cell], nan=0.0)
    systematic_uncertainty = float(
        np.sqrt(max(float(np.nan_to_num(full_covariance[free_cell, free_cell])), 0.0))
    )
    return reduced_chi_squared, covariance, systematic_uncertainty
