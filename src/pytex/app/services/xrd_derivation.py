# ruff: noqa: RUF001, RUF002
"""Step-by-step derivations for the powder-XRD analyses.

What it does
    Turns the intermediate quantities of an XRD analysis into the
    ``derivation`` section of its result: each step's equation, the values of
    this run substituted into it, and the number it produced, typeset and
    numbered once across the derivation. A researcher can check any number on
    the page by hand; a student can follow the method from the measured widths
    to the quoted size without opening a textbook.

Which analyses
    :func:`size_strain_derivation` -- the Caglioti calibration of the
    instrument, removal of the instrumental width, the Williamson-Hall line,
    the size and strain it yields, and the per-reflection Scherrer check.

How the numbers are kept honest
    Every displayed number is computed here from the same arrays the analysis
    used (the sums of the least-squares line are recomputed from its
    coordinates, and must reproduce the fitted slope and intercept); nothing is
    transcribed. The tests hold the displayed values to the analysis.
"""

from __future__ import annotations

import math
from typing import Any, cast

import numpy as np

from pytex.app import mathml as mm
from pytex.app.derivation import (
    Equations,
    column_matrix,
    degrees,
    quantity,
    sig,
    stage,
    term,
    transpose,
)
from pytex.app.results import Column, ResultMetric, ResultStage, ResultTable

__all__ = ["lattice_derivation", "size_strain_derivation"]


def _s(name: str) -> mm.Node:
    return mm.symbol(name)


def _indexed(name: str, index: int | str) -> mm.Node:
    """A registered symbol with a reflection index: ``θ₁``, ``Hₘ,₁``."""

    node = _s(name)
    script: mm.Node = mm.mn(str(index)) if isinstance(index, int) else mm.mi(str(index))
    if node.get("tag") == "msub":
        base, existing = node["children"]
        return mm.sub(base, mm.row(existing, mm.mo(","), script))
    return mm.sub(node, script)


def _theta() -> mm.Node:
    return _s("bragg_angle")


def _fn(name: str, argument: mm.Node) -> mm.Node:
    """``cos θ``, preceded by a thin space so ``β cos θ`` never reads ``βcos θ``."""

    return mm.row(mm.space(0.17), mm.function(name, argument))


def _sq(node: mm.Node) -> mm.Node:
    """``x²``; a quantity with a unit is parenthesized first: ``(0.4167°)²``."""

    children = node.get("children") or [{}]
    already_fenced = children[0].get("tag") == "mo" and children[0].get("text") == "("
    if node.get("tag") == "mrow" and not already_fenced:
        node = mm.fenced(node)
    return mm.sup(node, mm.mn("2"))


def _fn_sq(name: str, argument: mm.Node) -> mm.Node:
    """``tan²θ``: the power written on the function name, as print writes it."""

    head = mm.sup(mm.mi(name, font="upright"), mm.mn("2"))
    return mm.row(mm.space(0.17), head, mm.mo("\u2061"), mm.space(0.17), argument)


def _bar(node: mm.Node) -> mm.Node:
    """``x̄``: the mean of a sample."""

    return {
        "tag": "mover",
        "attrs": {"accent": "true"},
        "children": [node, mm.mo("¯", stretchy="true")],
    }


def _sum(body: mm.Node) -> mm.Node:
    """``Σᵢ body``, summed over the reflections."""

    return mm.row(mm.under(mm.mo("∑", largeop="true"), mm.mi("i")), body)


def size_strain_derivation(
    *,
    standard_angles: np.ndarray,
    standard_widths: np.ndarray,
    instrument: Any,
    two_theta: np.ndarray,
    observed: np.ndarray,
    instrumental: np.ndarray,
    sample: np.ndarray,
    abscissa: np.ndarray,
    ordinate: np.ndarray,
    slope: float,
    intercept: float,
    r_squared: float,
    wavelength: float,
    shape_factor: float,
    mode: str,
    statistics: dict[str, float],
    scherrer_nm: np.ndarray,
) -> tuple[ResultStage, ...]:
    """The derivation of a Williamson-Hall size-strain analysis, in six steps.

    Parameters are the arrays the analysis computed, sorted by angle, so every
    number shown is one the analysis used. ``observed``, ``instrumental`` and
    ``sample`` are FWHM in degrees of 2θ at ``two_theta``.
    """

    eq = Equations()
    stages: list[ResultStage] = []
    theta = _theta()
    lam = _s("wavelength")
    big_k = _s("scherrer_constant")
    size = _s("crystallite_size")
    strain = _s("microstrain")
    beta = _s("fwhm_specimen")
    h_m = _s("fwhm_measured")
    h_i = _s("fwhm_instrument")
    u_, v_, w_ = _s("caglioti_u"), _s("caglioti_v"), _s("caglioti_w")

    # -- Step 1: the instrument ------------------------------------------------------
    std_angles = np.asarray(standard_angles, dtype=float)
    std_widths = np.asarray(standard_widths, dtype=float)
    order = np.argsort(std_angles)
    std_angles, std_widths = std_angles[order], std_widths[order]
    std_tan = np.tan(np.deg2rad(0.5 * std_angles))
    design = np.column_stack((std_tan**2, std_tan, np.ones_like(std_tan)))
    fitted_std = np.asarray(instrument.gaussian_fwhm_deg(std_angles), dtype=float)
    u, v, w = instrument.caglioti_u, instrument.caglioti_v, instrument.caglioti_w
    rms = float(np.sqrt(np.mean((fitted_std - std_widths) ** 2)))

    eq.add(
        _sq(h_i),
        "=",
        u_,
        _fn_sq("tan", theta),
        "+",
        v_,
        _fn("tan", theta),
        "+",
        w_,
        lead=(
            "A line-profile standard has crystallites large and strain-free enough that its "
            "peaks are as narrow as the diffractometer can make them, so its widths are the "
            "instrument's. Caglioti's function describes how that width varies with angle:"
        ),
        note="θ is half the peak position 2θ; widths are in degrees of 2θ.",
    )
    tag_system = eq.add(
        column_matrix(design.tolist(), figures=5),
        mm.matrix_of([[u_], [v_], [w_]]),
        "=",
        column_matrix([[value] for value in std_widths**2], figures=5),
        lead=(
            f"It is linear in U, V and W, so the {std_angles.size} standard peaks give an "
            "over-determined linear system, one row (tan²θ, tanθ, 1) per peak against the "
            "squared measured width:"
        ),
    )
    eq.add(
        mm.matrix_of([[u_], [v_], [w_]]),
        "=",
        mm.sup(
            mm.fenced(mm.row(transpose(mm.mi("A", font="bold")), mm.mi("A", font="bold"))),
            mm.row(mm.mo(mm.MINUS), mm.mn("1")),
        ),
        transpose(mm.mi("A", font="bold")),
        mm.mi("h", font="bold"),
        "=",
        mm.matrix_of([[sig(u, 6)], [sig(v, 6)], [sig(w, 6)]]),
        lead=(
            f"Its least-squares solution, with A the matrix and h the vector of Eq. "
            f"({tag_system}), is"
        ),
        note="U, V and W are all in deg² (tan θ is a pure number). No starting values and no "
        "iteration: the fit is exact linear algebra.",
    )
    stages.append(
        stage(
            "derivation-instrument",
            "Step 1. The instrument's own width (Caglioti fit to the standard)",
            f"{std_angles.size} standard peaks fix the instrument's width at every angle. The "
            f"fitted function reproduces the measured standard widths to {_plain(rms)}° (root "
            "mean square).",
            eq,
            metrics=(
                ResultMetric("U", float(u), "deg²"),
                ResultMetric("V", float(v), "deg²"),
                ResultMetric("W", float(w), "deg²"),
                ResultMetric("RMS misfit to the standard", rms, "°"),
            ),
            table=ResultTable(
                columns=(
                    Column("two_theta", "2θ", "°", numeric=True, digits=3),
                    Column("tan_theta", "tan θ", numeric=True, digits=5),
                    Column("measured", "Measured FWHM", "°", numeric=True, digits=5),
                    Column("fitted", "Caglioti FWHM", "°", numeric=True, digits=5),
                    Column("residual", "Residual", "°", numeric=True, digits=5),
                ),
                rows=tuple(
                    {
                        "two_theta": float(std_angles[i]),
                        "tan_theta": float(std_tan[i]),
                        "measured": float(std_widths[i]),
                        "fitted": float(fitted_std[i]),
                        "residual": float(fitted_std[i] - std_widths[i]),
                    }
                    for i in range(std_angles.size)
                ),
                caption="Every standard peak, with the width the fitted function gives it.",
            ),
            explanation=(
                "Residuals that wander systematically with angle mean the standard was measured "
                "in a different configuration, or that U, V, W cannot describe this instrument; "
                "random residuals of a few thousandths of a degree are normal."
            ),
        )
    )

    # -- Step 2: removing the instrument -------------------------------------------------
    k = 0
    theta_k = 0.5 * float(two_theta[k])
    tan_k = math.tan(math.radians(theta_k))
    lead_sub = (
        f"For the first reflection, at 2θ = {two_theta[k]:.3f}° (θ = {theta_k:.4f}°), the "
        "instrument contributes"
    )
    eq.add(
        _indexed("fwhm_instrument", 1),
        "=",
        _sqrt(
            mm.row(
                sig(u, 5),
                mm.mo("⋅"),
                _sq(sig(tan_k, 5)),
                *term(v, 5),
                mm.mo("⋅"),
                sig(tan_k, 5),
                *term(w, 5),
            )
        ),
        "=",
        degrees(float(instrumental[k]), 5),
        lead=lead_sub,
    )
    measured_k, instrument_k, sample_k = (
        float(observed[k]),
        float(instrumental[k]),
        float(sample[k]),
    )
    if mode == "gaussian":
        eq.add(
            beta,
            "=",
            _sqrt(mm.row(_sq(h_m), mm.mo(mm.MINUS), _sq(h_i))),
            lead=(
                "A peak is the convolution of the specimen's profile with the instrument's. For "
                "two Gaussians the squared widths add, so the specimen's own width is"
            ),
        )
        eq.add(
            _indexed("fwhm_specimen", 1),
            "=",
            _sqrt(
                mm.row(_sq(degrees(measured_k, 5)), mm.mo(mm.MINUS), _sq(degrees(instrument_k, 5)))
            ),
            "=",
            degrees(sample_k, 5),
            lead="and for the first reflection",
        )
    elif mode == "lorentzian":
        eq.add(
            beta,
            "=",
            h_m,
            mm.mo(mm.MINUS),
            h_i,
            lead=(
                "A peak is the convolution of the specimen's profile with the instrument's. For "
                "two Lorentzians the widths add, so the specimen's own width is"
            ),
        )
        eq.add(
            _indexed("fwhm_specimen", 1),
            "=",
            degrees(measured_k, 5),
            mm.mo(mm.MINUS),
            degrees(instrument_k, 5),
            "=",
            degrees(sample_k, 5),
            lead="and for the first reflection",
        )
    else:
        eta = float(instrument.eta(np.asarray([two_theta[k]]))[0])
        eq.add(
            beta,
            "=",
            mm.mi("TCH", font="upright"),
            mm.fenced(
                mm.row(
                    _sqrt(
                        mm.row(
                            _sq(mm.sub(h_m, mm.mi("G", font="upright"))),
                            mm.mo(mm.MINUS),
                            _sq(mm.sub(h_i, mm.mi("G", font="upright"))),
                        )
                    ),
                    mm.mo(","),
                    mm.space(0.2),
                    mm.sub(h_m, mm.mi("L", font="upright")),
                    mm.mo(mm.MINUS),
                    mm.sub(h_i, mm.mi("L", font="upright")),
                )
            ),
            lead=(
                "A pseudo-Voigt peak is split into its Gaussian (G) and Lorentzian (L) parts with "
                f"the instrument's own mixing, η = {eta:.4f} here; each part is deconvolved in its "
                "own algebra (squares for G, widths for L) and the two are recombined by the "
                "Thompson-Cox-Hastings relation:"
            ),
        )
        eq.add(
            _indexed("fwhm_specimen", 1),
            "=",
            degrees(sample_k, 5),
            lead="which for the first reflection gives",
        )
    beta_rad_k = math.radians(sample_k)
    eq.add(
        _indexed("fwhm_specimen", 1),
        "=",
        degrees(sample_k, 5),
        mm.mo("×"),
        mm.frac(mm.mi("π"), degrees(180.0, 3)),
        "=",
        quantity(beta_rad_k, "rad", 5),
        lead="Size and strain are computed from widths in radians:",
    )
    stages.append(
        stage(
            "derivation-deconvolution",
            "Step 2. The specimen's own width (instrument removed)",
            f"Every measured width minus the instrument's, by the {_MODE_NAMES.get(mode, mode)} "
            "rule. Only what is left belongs to the specimen; quoting a size from a raw width "
            "measures the diffractometer.",
            eq,
            table=ResultTable(
                columns=(
                    Column("two_theta", "2θ", "°", numeric=True, digits=3),
                    Column("measured", "Measured FWHM", "°", numeric=True, digits=5),
                    Column("instrument", "Instrument FWHM", "°", numeric=True, digits=5),
                    Column("sample_deg", "Specimen FWHM", "°", numeric=True, digits=5),
                    Column("sample_rad", "Specimen FWHM", "rad", numeric=True, digits=6),
                ),
                rows=tuple(
                    {
                        "two_theta": float(two_theta[i]),
                        "measured": float(observed[i]),
                        "instrument": float(instrumental[i]),
                        "sample_deg": float(sample[i]),
                        "sample_rad": math.radians(float(sample[i])),
                    }
                    for i in range(two_theta.size)
                ),
                caption="Each reflection's measured, instrumental and specimen-only width.",
            ),
            explanation=(
                "When Hₘ is only slightly larger than Hᵢ the difference is small and uncertain: "
                "a specimen whose peaks are barely broader than the instrument's has crystallites "
                "too large for line broadening to measure."
            ),
        )
    )

    # -- Step 3: Williamson-Hall coordinates ------------------------------------------
    cos_k = math.cos(math.radians(theta_k))
    eq.add(
        beta,
        _fn("cos", theta),
        "=",
        mm.frac(mm.row(big_k, lam), size),
        "+",
        strain,
        mm.mo("⋅"),
        mm.fenced(mm.row(mm.mn("4"), _fn("sin", theta))),
        lead=(
            "Small crystallites broaden a peak as 1/cos θ (Scherrer); a spread of lattice "
            "spacings broadens it as tan θ. Multiplying by cos θ turns the sum of the two into a "
            "straight line (Williamson & Hall 1953):"
        ),
        note="Intercept Kλ/D: the size. Slope ε: the strain.",
    )
    x_node, y_node = mm.mi("x"), mm.mi("y")
    eq.add(
        mm.sub(x_node, mm.mn("1")),
        "=",
        mm.mn("4"),
        _fn("sin", degrees(theta_k, 6)),
        "=",
        sig(float(abscissa[k]), 6),
        lead="Each reflection becomes one point (x, y) = (4 sin θ, β cos θ). For the first,",
    )
    eq.add(
        mm.sub(y_node, mm.mn("1")),
        "=",
        _indexed("fwhm_specimen", 1),
        _fn("cos", degrees(theta_k, 6)),
        "=",
        sig(beta_rad_k, 5),
        mm.mo("×"),
        sig(cos_k, 6),
        "=",
        quantity(float(ordinate[k]), "rad", 5),
    )
    stages.append(
        stage(
            "derivation-coordinates",
            "Step 3. Each reflection as a point on the Williamson-Hall line",
            f"{two_theta.size} reflections become {two_theta.size} points. Size alone would "
            "put them on a horizontal line; strain tilts it.",
            eq,
            table=ResultTable(
                columns=(
                    Column("two_theta", "2θ", "°", numeric=True, digits=3),
                    Column("x", "x = 4 sin θ", numeric=True, digits=6),
                    Column("y", "y = β cos θ", "rad", numeric=True, digits=7),
                ),
                rows=tuple(
                    {
                        "two_theta": float(two_theta[i]),
                        "x": float(abscissa[i]),
                        "y": float(ordinate[i]),
                    }
                    for i in range(two_theta.size)
                ),
                caption="The Williamson-Hall coordinates of every reflection.",
            ),
            explanation=(
                "These are the points of the Williamson-Hall plot. A point well off the trend "
                "of the others is a reflection whose width was mismeasured or is broadened by "
                "something other than size and uniform strain (stacking faults, anisotropy)."
            ),
        )
    )

    # -- Step 4: the least-squares line ------------------------------------------------
    n = int(abscissa.size)
    x_mean, y_mean = float(np.mean(abscissa)), float(np.mean(ordinate))
    sxx = float(np.sum((abscissa - x_mean) ** 2))
    sxy = float(np.sum((abscissa - x_mean) * (ordinate - y_mean)))
    m_check = sxy / sxx
    c_check = y_mean - m_check * x_mean
    ss_res = float(np.sum((ordinate - (slope * abscissa + intercept)) ** 2))
    ss_tot = float(np.sum((ordinate - y_mean) ** 2))
    xi, yi = mm.sub(x_node, mm.mi("i")), mm.sub(y_node, mm.mi("i"))
    eq.add(
        _bar(x_node),
        "=",
        mm.frac(mm.mn("1"), mm.mi("n")),
        _sum(xi),
        "=",
        sig(x_mean, 6),
        mm.mo(","),
        mm.space(1.0),
        _bar(y_node),
        "=",
        mm.frac(mm.mn("1"), mm.mi("n")),
        _sum(yi),
        "=",
        sig(y_mean, 6),
        lead=f"The line is fitted by ordinary least squares over the n = {n} points. The means:",
    )
    dx = mm.fenced(mm.row(xi, mm.mo(mm.MINUS), _bar(x_node)))
    dy = mm.fenced(mm.row(yi, mm.mo(mm.MINUS), _bar(y_node)))
    sxx_node = mm.sub(mm.mi("S"), mm.row(mm.mi("x"), mm.mi("x")))
    sxy_node = mm.sub(mm.mi("S"), mm.row(mm.mi("x"), mm.mi("y")))
    eq.add(
        sxx_node,
        "=",
        _sum(_sq(dx)),
        "=",
        sig(sxx, 6),
        mm.mo(","),
        mm.space(1.0),
        sxy_node,
        "=",
        _sum(mm.row(dx, dy)),
        "=",
        sig(sxy, 6),
        lead="The sums of squares and of cross-products about the means:",
    )
    tag_slope = eq.add(
        strain,
        "=",
        mm.frac(sxy_node, sxx_node),
        "=",
        mm.frac(sig(sxy, 6), sig(sxx, 6)),
        "=",
        sig(m_check, 6),
        lead="The slope is the strain,",
    )
    tag_intercept = eq.add(
        mm.mi("c"),
        "=",
        _bar(y_node),
        mm.mo(mm.MINUS),
        strain,
        _bar(x_node),
        "=",
        sig(y_mean, 6),
        mm.mo(mm.MINUS),
        sig(m_check, 6),
        mm.mo("×"),
        sig(x_mean, 6),
        "=",
        sig(c_check, 6),
        lead="and the intercept c is",
    )
    eq.add(
        mm.sup(mm.mi("R"), mm.mn("2")),
        "=",
        mm.mn("1"),
        mm.mo(mm.MINUS),
        mm.frac(
            _sum(_sq(mm.fenced(mm.row(yi, mm.mo(mm.MINUS), mm.sub(_hat(y_node), mm.mi("i")))))),
            _sum(_sq(dy)),
        ),
        "=",
        mm.mn("1"),
        mm.mo(mm.MINUS),
        mm.frac(sig(ss_res, 4), sig(ss_tot, 4)),
        "=",
        mm.number(r_squared, 6),
        lead="How straight the points are: the fraction of their spread the line explains,",
        note="ŷᵢ = c + ε xᵢ is the line's value at each point.",
    )
    sigma_m = statistics.get("sigma_slope", float("nan"))
    sigma_c = statistics.get("sigma_intercept", float("nan"))
    if n > 2 and math.isfinite(sigma_m) and math.isfinite(sigma_c):
        eq.add(
            mm.sup(mm.mi("s"), mm.mn("2")),
            "=",
            mm.frac(
                _sum(_sq(mm.sub(mm.mi("r"), mm.mi("i")))),
                mm.row(mm.mi("n"), mm.mo(mm.MINUS), mm.mn("2")),
            ),
            "=",
            sig(ss_res / (n - 2), 4),
            mm.mo(","),
            mm.space(0.6),
            mm.row(mm.mi("u"), mm.fenced(strain)),
            "=",
            _sqrt(mm.frac(mm.sup(mm.mi("s"), mm.mn("2")), sxx_node)),
            "=",
            sig(sigma_m, 3),
            lead=(
                "The scatter of the residuals rᵢ = yᵢ − ŷᵢ about the line gives the standard "
                "uncertainties of the slope"
            ),
        )
        eq.add(
            mm.row(mm.mi("u"), mm.fenced(mm.mi("c"))),
            "=",
            _sqrt(
                mm.row(
                    mm.sup(mm.mi("s"), mm.mn("2")),
                    mm.fenced(
                        mm.row(
                            mm.frac(mm.mn("1"), mm.mi("n")),
                            "+",
                            mm.frac(_sq(_bar(x_node)), sxx_node),
                        )
                    ),
                )
            ),
            "=",
            sig(sigma_c, 3),
            lead="and of the intercept:",
        )
    stages.append(
        stage(
            "derivation-line",
            "Step 4. The straight line through the points",
            f"Slope ε = {m_check:.6g}, intercept c = {c_check:.6g} rad, R² = {r_squared:.5f}. "
            "The sums are recomputed here from the plotted points and reproduce the fitted line.",
            eq,
            metrics=(
                ResultMetric("Slope (Eq. " + tag_slope + ")", m_check),
                ResultMetric("Intercept (Eq. " + tag_intercept + ")", c_check, "rad"),
                ResultMetric("R²", float(r_squared)),
            ),
            explanation=(
                "With two reflections a line always fits perfectly and nothing is learned about "
                "its uncertainty; with points that curve, the uniform-strain model does not "
                "hold and size and strain should not be quoted."
            ),
            status="ok" if r_squared >= 0.8 else "warning",
        )
    )

    # -- Step 5: size and strain --------------------------------------------------------
    size_angstrom = shape_factor * wavelength / intercept
    eq.add(
        size,
        "=",
        mm.frac(mm.row(big_k, lam), mm.mi("c")),
        "=",
        mm.frac(
            mm.row(sig(shape_factor, 3), mm.mo("×"), quantity(wavelength, "Å", 5)),
            sig(intercept, 6),
        ),
        "=",
        quantity(size_angstrom, "Å", 5),
        "=",
        quantity(size_angstrom / 10.0, "nm", 5),
        lead="The intercept is Kλ/D, so the crystallite size is",
    )
    eq.add(
        strain,
        "=",
        sig(slope, 5),
        "=",
        mm.row(sig(100.0 * slope, 4), mm.mo("%")),
        lead="and the microstrain is the slope itself,",
        note="The abscissa is already 4 sin θ, so the slope is ε, not 4ε.",
    )
    sigma_d = statistics.get("sigma_size_nm", float("nan"))
    if math.isfinite(sigma_d):
        eq.add(
            mm.row(mm.mi("u"), mm.fenced(size)),
            "=",
            size,
            mm.frac(mm.row(mm.mi("u"), mm.fenced(mm.mi("c"))), mm.mi("c")),
            "=",
            quantity(sigma_d, "nm", 3),
            lead="An uncertainty in the intercept is a relative uncertainty in the size:",
        )
    stages.append(
        stage(
            "derivation-size-strain",
            "Step 5. Crystallite size and microstrain",
            f"D = {size_angstrom / 10.0:.4g} nm and ε = {slope:.4g} ({100.0 * slope:.3g}%).",
            eq,
            metrics=(
                ResultMetric("Crystallite size D", size_angstrom / 10.0, "nm"),
                ResultMetric("Microstrain ε", float(slope)),
                ResultMetric("Scherrer constant K", float(shape_factor)),
                ResultMetric("Wavelength λ", float(wavelength), "Å"),
            ),
            explanation=(
                "D is a volume-weighted apparent size along the diffraction vector, not a grain "
                "size: a grain can hold many coherently diffracting domains. K = 0.9 assumes "
                "equiaxed crystallites; a different shape changes D in proportion to K."
            ),
        )
    )

    # -- Step 6: Scherrer, reflection by reflection ------------------------------------
    eq.add(
        mm.sub(size, mm.mi("i")),
        "=",
        mm.frac(
            mm.row(big_k, lam),
            mm.row(mm.sub(beta, mm.mi("i")), _fn("cos", mm.sub(theta, mm.mi("i")))),
        ),
        lead=(
            "Scherrer's equation attributes all of a reflection's breadth to size. Applied to "
            "each reflection alone:"
        ),
    )
    first_nm = float(scherrer_nm[k])
    eq.add(
        mm.sub(size, mm.mn("1")),
        "=",
        mm.frac(
            mm.row(sig(shape_factor, 3), mm.mo("×"), quantity(wavelength, "Å", 5)),
            mm.row(sig(beta_rad_k, 5), mm.mo("×"), sig(cos_k, 6)),
        ),
        "=",
        quantity(first_nm * 10.0, "Å", 5),
        "=",
        quantity(first_nm, "nm", 4),
        lead="For the first reflection",
    )
    low, high = float(np.min(scherrer_nm)), float(np.max(scherrer_nm))
    falling = bool(scherrer_nm[-1] < scherrer_nm[0])
    stages.append(
        stage(
            "derivation-scherrer",
            "Step 6. Cross-check: the Scherrer size of each reflection",
            f"Scherrer sizes run from {low:.4g} to {high:.4g} nm against the Williamson-Hall "
            f"{size_angstrom / 10.0:.4g} nm."
            + (
                " They fall with angle: part of the breadth is strain, which Scherrer "
                "misreads as size, so each is a lower bound."
                if falling
                else ""
            ),
            eq,
            table=ResultTable(
                columns=(
                    Column("two_theta", "2θ", "°", numeric=True, digits=3),
                    Column("scherrer", "Scherrer D", "nm", numeric=True, digits=3),
                ),
                rows=tuple(
                    {"two_theta": float(two_theta[i]), "scherrer": float(scherrer_nm[i])}
                    for i in range(two_theta.size)
                ),
                caption="The size each reflection implies on its own.",
            ),
            explanation=(
                "If the Scherrer sizes agree with each other and with D, the broadening is "
                "size alone. If they fall steadily with angle, strain is present and only the "
                "Williamson-Hall separation gives a meaningful size."
            ),
        )
    )
    return tuple(stages)


_MODE_NAMES = {"gaussian": "Gaussian", "lorentzian": "Lorentzian", "pseudo_voigt": "pseudo-Voigt"}


def _plain(value: float, figures: int = 2) -> str:
    """A number for prose: ``2.9 × 10⁻⁵`` rather than ``2.9e-05``."""

    text = f"{value:.{figures}g}"
    if "e" not in text:
        return text
    mantissa, exponent = text.split("e")
    power = str(int(exponent)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{mantissa} × 10{power}"


def _sqrt(content: mm.Node) -> mm.Node:
    return {"tag": "msqrt", "children": [content]}


def _hat(node: mm.Node) -> mm.Node:
    return {
        "tag": "mover",
        "attrs": {"accent": "true"},
        "children": [node, mm.mo("ˆ", stretchy="false")],
    }


# -- lattice parameters --------------------------------------------------------------

#: The free reciprocal-metric parameters of each crystal system, as mathtext.
_PARAMETER_MATHTEXT = {
    "a*^2": r"a^{*2}",
    "b*^2": r"b^{*2}",
    "c*^2": r"c^{*2}",
}

_PARAMETER_PRODUCTS = {
    "a*b*cos(gamma*)": ("a", "b", "gamma"),
    "a*c*cos(beta*)": ("a", "c", "beta"),
    "b*c*cos(alpha*)": ("b", "c", "alpha"),
}

#: The quadratic form h^T G* h, reduced by each system's constraints.
_QUADRATIC_FORMS = {
    "cubic": r"(h^2+k^2+l^2)\,a^{*2}",
    "tetragonal": r"(h^2+k^2)\,a^{*2}+l^2\,c^{*2}",
    "hexagonal": r"(h^2+hk+k^2)\,a^{*2}+l^2\,c^{*2}",
    "trigonal": r"(h^2+hk+k^2)\,a^{*2}+l^2\,c^{*2}",
    "orthorhombic": r"h^2\,a^{*2}+k^2\,b^{*2}+l^2\,c^{*2}",
}

#: f(θ) of each extrapolation, as the derivation writes it.
_EXTRAPOLATION_NAMES = {
    "nelson_riley": "Nelson–Riley",
    "bradley_jay": "Bradley–Jay",
    "cos_squared_over_sin": "cos²θ/sin θ",
    "cot_theta": "cot θ",
}


def _parameter_node(name: str) -> mm.Node:
    """``a*²``, ``a*c* cos β*``: a free parameter of the reciprocal metric."""

    if name in _PARAMETER_MATHTEXT:
        return mm.from_mathtext(_PARAMETER_MATHTEXT[name])
    if name == "D":
        return mm.mi("D")
    if name in _PARAMETER_PRODUCTS:
        first, second, angle = _PARAMETER_PRODUCTS[name]
        star = mm.mo("*")
        return mm.row(
            mm.sup(mm.mi(first), star),
            mm.sup(mm.mi(second), star),
            _fn("cos", mm.sup(mm.from_mathtext("\\" + angle), star)),
        )
    return mm.mtext(name)


def _extrapolation_function(function: str) -> mm.Node:
    """The right-hand side of ``f(θ) = …`` for the chosen extrapolation."""

    theta = _theta()
    cos2 = _fn_sq("cos", theta)
    if function == "nelson_riley":
        return mm.row(
            mm.frac(mm.mn("1"), mm.mn("2")),
            mm.fenced(
                mm.row(
                    mm.frac(cos2, _fn("sin", theta)),
                    "+",
                    mm.frac(cos2, theta),
                )
            ),
        )
    if function == "bradley_jay":
        return cos2
    if function == "cos_squared_over_sin":
        return mm.frac(cos2, _fn("sin", theta))
    if function == "cot_theta":
        return _fn("cot", theta)
    return mm.mn("0")


def _bold(letter: str) -> mm.Node:
    """A bold letter: the symbol of a matrix or a vector."""

    return mm.mi(letter, font="bold")


def _average_system(
    eq: Equations,
    *,
    observed: np.ndarray,
    quadratic: np.ndarray,
    wavelength: float,
    n: int,
    sin2: mm.Node,
    lam: mm.Node,
) -> tuple[ResultStage, np.ndarray, np.ndarray]:
    """Step 3 of the average method: a*² from each reflection alone, then their mean.

    Returns the stage, the one parameter and its variance.
    """

    per = observed / (0.25 * wavelength**2 * quadratic[:, 0])
    mean = float(np.mean(per))
    eq.add(
        mm.sup(mm.mi("a"), mm.row(mm.mo("*"), mm.mn("2"))),
        "=",
        mm.frac(
            mm.row(mm.mn("4"), sin2),
            mm.row(_sq(lam), mm.fenced(mm.from_mathtext("h^2+k^2+l^2"))),
        ),
        lead=(
            "The average method solves each reflection on its own for the one free "
            "parameter of a cubic cell, a*² = 1/a²,"
        ),
    )
    eq.add(
        mm.from_mathtext(r"\langle a^{*2} \rangle"),
        "=",
        mm.frac(mm.mn("1"), mm.mi("n")),
        _sum(mm.sup(mm.sub(mm.mi("a"), mm.mi("i")), mm.row(mm.mo("*"), mm.mn("2")))),
        "=",
        sig(mean, 8),
        mm.space(0.17),
        mm.sup(mm.mi("Å", font="upright"), mm.row(mm.mo(mm.MINUS), mm.mn("2"))),
        lead=f"and takes the mean over the n = {n} reflections:",
        note="No systematic error is modelled: a bias shared by every reflection survives "
        "the averaging untouched.",
    )
    system_stage = stage(
        "derivation-system",
        "Step 3. One parameter per reflection, averaged",
        "Each reflection gives its own a*²; their mean is the estimate.",
        eq,
        explanation=(
            "Averaging removes random scatter but not a bias shared by every "
            "reflection; compare with the Cohen result to see how large that bias is."
        ),
    )
    parameters = np.array([mean])
    covariance = np.array([[float(np.std(per, ddof=1)) ** 2 / n if n > 1 else float("nan")]])
    return system_stage, parameters, covariance


def _cohen_system(
    eq: Equations,
    *,
    result: Any,
    system: str,
    names: tuple[str, ...],
    quadratic: np.ndarray,
    observed: np.ndarray,
    sigma_s2: np.ndarray,
    angles: np.ndarray,
    wavelength: float,
    n: int,
    theta: mm.Node,
    lam: mm.Node,
    two_theta_sym: mm.Node,
    sin2: mm.Node,
    gstar: mm.Node,
    h_vec: mm.Node,
) -> tuple[ResultStage, np.ndarray, np.ndarray]:
    """Step 3 of Cohen's method: the weighted least-squares system in sin²θ, written out.

    Returns the stage, the reciprocal-metric parameters and their covariance (the systematic
    term, when refined, is dropped from both).
    """

    from pytex.diffraction.xrd_lattice_parameter import extrapolation_values

    extrapolation = str(result.extrapolation)
    columns = [0.25 * wavelength**2 * quadratic]
    if extrapolation != "none":
        drift_column = observed * extrapolation_values(
            angles, function=cast(Any, extrapolation)
        )
        columns.append(drift_column[:, None])
    design = np.column_stack(columns)
    weights = 1.0 / sigma_s2
    solution, *_ = np.linalg.lstsq(design * weights[:, None], observed * weights, rcond=None)
    residual = observed - design @ solution
    dof = max(n - design.shape[1], 1)
    chi2 = float(np.sum(np.square(residual / sigma_s2)) / dof)
    normal = (design * weights[:, None]).T @ (design * weights[:, None])
    full_covariance = np.linalg.inv(normal) * chi2
    free_names = [*names, *(["D"] if extrapolation != "none" else [])]
    form = _QUADRATIC_FORMS.get(system)
    drift_terms: list[mm.Node | str] = (
        ["+", mm.mi("D"), sin2, mm.mi("f"), mm.fenced(theta)] if extrapolation != "none" else []
    )
    general = mm.row(
        sin2,
        "=",
        mm.frac(_sq(lam), mm.mn("4")),
        transpose(h_vec),
        gstar,
        h_vec,
        *drift_terms,
    )
    eq.add(
        general,
        lead=(
            "Squaring Bragg's law makes the cell a linear unknown. With G* the reciprocal "
            "metric tensor and h = (h, k, l),"
        )
        + (
            f" and a systematic-error term D sin²θ f(θ) for the "
            f"{_EXTRAPOLATION_NAMES.get(extrapolation, extrapolation)} extrapolation,"
            if extrapolation != "none"
            else ""
        ),
        note=(
            "f(θ) vanishes at θ = 90°, where the geometric aberrations do; refining D "
            "removes the systematic error instead of averaging over it."
            if extrapolation != "none"
            else "No systematic-error term: any aberration is absorbed into the cell."
        ),
    )
    if form is not None:
        eq.add(
            transpose(h_vec),
            gstar,
            h_vec,
            "=",
            mm.from_mathtext(form),
            lead=f"The {system} symmetry reduces the quadratic form to",
        )
    if extrapolation != "none":
        eq.add(
            mm.mi("f"),
            mm.fenced(theta),
            "=",
            _extrapolation_function(extrapolation),
            lead="with",
        )
    parameter_vector = mm.matrix_of([[_parameter_node(name)] for name in free_names])
    tag_system = eq.add(
        column_matrix(design.tolist(), figures=6),
        parameter_vector,
        "=",
        column_matrix([[value] for value in observed], figures=7),
        lead=(
            f"One row per reflection gives the system Xp = y (n = {n} equations, "
            f"{design.shape[1]} unknowns); the columns of X are λ²/4 times the "
            "quadratic-form coefficients"
            + (" and sin²θ f(θ)" if extrapolation != "none" else "")
            + ":"
        ),
    )
    eq.add(
        mm.mi("p", font="bold"),
        "=",
        mm.sup(
            mm.fenced(mm.row(transpose(_bold("X")), _bold("W"), _bold("X"))),
            mm.row(mm.mo(mm.MINUS), mm.mn("1")),
        ),
        transpose(_bold("X")),
        _bold("W"),
        _bold("y"),
        mm.mo(","),
        mm.space(0.6),
        mm.sub(mm.mi("W"), mm.row(mm.mi("i"), mm.mi("i"))),
        "=",
        mm.frac(mm.mn("1"), _sq(mm.sub(mm.mi("σ"), mm.mi("i")))),
        mm.mo(","),
        mm.space(0.6),
        mm.sub(mm.mi("σ"), mm.mi("i")),
        "=",
        mm.frac(mm.mn("1"), mm.mn("2")),
        _fn("sin", mm.row(mm.mn("2"), mm.sub(theta, mm.mi("i")))),
        mm.space(0.17),
        mm.row(mm.mi("u"), mm.fenced(mm.sub(two_theta_sym, mm.mi("i")))),
        lead=(
            f"Each equation of Eq. ({tag_system}) is weighted by the inverse variance of its "
            "sin²θ, propagated from the peak's fitted position uncertainty:"
        ),
        note="High-angle reflections, with the smallest σ, dominate — as they should.",
    )
    eq.add(
        parameter_vector,
        "=",
        mm.matrix_of(
            [
                [mm.row(sig(solution[j], 7), "±", sig(math.sqrt(full_covariance[j, j]), 2))]
                for j in range(len(free_names))
            ]
        ),
        lead="Solving gives, with standard uncertainties from (XᵀWX)⁻¹ scaled by χ²ν,",
    )
    system_stage = stage(
        "derivation-system",
        "Step 3. The cell as a weighted least-squares problem",
        f"{n} reflections, {design.shape[1]} unknowns, {dof} degrees of freedom; "
        f"χ²ν = {chi2:.3g}.",
        eq,
        explanation=(
            "The solution vector is the whole answer: the cell lives in the reciprocal "
            "metric parameters, the systematic error in D. A D whose uncertainty is as "
            "large as D itself was not needed by the data."
        ),
        metrics=tuple(
            ResultMetric(
                name.replace("*^2", "*²"),
                float(solution[j]),
                "Å⁻²" if name.endswith("*^2") else None,
            )
            for j, name in enumerate(free_names)
        ),
    )
    parameters = solution[: len(names)]
    covariance = full_covariance[: len(names), : len(names)]
    return system_stage, parameters, covariance


def lattice_derivation(
    *,
    result: Any,
    indexing: Any,
    radiation: Any,
    system: str,
    labels: list[str],
    display_indices: list[tuple[int, int, int]] | None = None,
) -> tuple[ResultStage, ...]:
    """The derivation of a Cohen or averaged lattice-parameter determination.

    Five steps: one fitted peak profile written out in full, Bragg's law from
    that position to a spacing, the weighted least-squares system in sin²θ (or
    the per-reflection average), the cell from the solved reciprocal metric, and
    the residuals that judge the fit. Every matrix and vector is rebuilt here
    from the reflections the determination used and must reproduce its cell;
    the tests hold it to that. Returns nothing for a whole-pattern (Le Bail)
    determination, which measures no individual peak.
    """

    from pytex.diffraction._lattice_parameter_model import (
        _cell_from_reciprocal_tensor,
        _constraint_matrix,
        _quadratic_rows,
        _reciprocal_tensor,
    )

    if indexing is None or result.method not in {"cohen", "average"}:
        return ()
    by_angle = {round(float(item.peak.two_theta_deg), 9): item for item in indexing.reflections}
    found = [by_angle.get(round(float(angle), 9)) for angle in result.two_theta_deg]
    if any(item is None for item in found):
        return ()
    items: list[Any] = [item for item in found if item is not None]

    eq = Equations()
    stages: list[ResultStage] = []
    theta = _theta()
    lam = _s("wavelength")
    two_theta_sym = _s("two_theta")

    wavelength = float(radiation.wavelength_angstrom)
    angles = np.asarray(result.two_theta_deg, dtype=float)
    sigmas = np.asarray([item.peak.two_theta_standard_uncertainty_deg for item in items])
    indices = np.asarray(result.miller_indices, dtype=float)
    n = int(angles.size)

    # -- Step 1: one peak, fitted ------------------------------------------------------
    worked = int(np.argmax(angles))
    peak = items[worked].peak
    hkl = tuple(int(value) for value in (display_indices or result.miller_indices)[worked])
    x = mm.mi("x")
    centre = mm.sub(two_theta_sym, mm.mn("0"))
    width = mm.mi("H")
    eta = mm.mi("η")
    offset = mm.frac(_sq(mm.fenced(mm.row(x, mm.mo(mm.MINUS), centre))), _sq(width))
    reduced = mm.row(mm.mn("4"), offset)
    eq.add(
        mm.row(mm.mi("I"), mm.fenced(x)),
        "=",
        mm.sub(mm.mi("b"), mm.mn("0")),
        "+",
        mm.sub(mm.mi("b"), mm.mn("1")),
        mm.fenced(mm.row(x, mm.mo(mm.MINUS), centre)),
        "+",
        mm.sub(mm.mi("I"), mm.mn("0")),
        mm.fenced(
            mm.row(
                eta,
                mm.mi("L", font="upright"),
                "+",
                mm.fenced(mm.row(mm.mn("1"), mm.mo(mm.MINUS), eta)),
                mm.mi("G", font="upright"),
            ),
            "[",
            "]",
        ),
        lead=(
            "Each peak is fitted in its own window by a sloping background plus a pseudo-Voigt: "
            "a mixture, in proportion η, of a Lorentzian and a Gaussian of the same full width H "
            "at half maximum, centred at 2θ₀. With x the scan angle 2θ,"
        ),
    )
    eq.add(
        mm.mi("G", font="upright"),
        "=",
        mm.function(
            "exp",
            mm.row(mm.mo(mm.MINUS), mm.mn("4"), mm.function("ln", mm.mn("2")), mm.mo("⋅"), offset),
        ),
        mm.mo(","),
        mm.space(1.0),
        mm.mi("L", font="upright"),
        "=",
        mm.frac(mm.mn("1"), mm.row(mm.mn("1"), "+", reduced)),
        lead="Both shapes are normalized to one at the centre:",
        note="So I₀ is the peak height above the background, and G and L both fall to ½ at "
        "x − 2θ₀ = ±H/2.",
    )
    ratio = None
    partner = None
    if peak.doublet_modelled and radiation.kalpha2_wavelength_angstrom:
        ratio = float(radiation.kalpha2_wavelength_angstrom) / wavelength
        partner = 2.0 * math.degrees(
            math.asin(min(1.0, ratio * math.sin(math.radians(0.5 * peak.two_theta_deg))))
        )
        eq.add(
            mm.sub(two_theta_sym, mm.mn("0,2")),
            "=",
            mm.mn("2"),
            mm.function(
                "arcsin",
                mm.row(
                    mm.frac(mm.sub(lam, mm.mn("2")), mm.sub(lam, mm.mn("1"))),
                    _fn("sin", mm.sub(theta, mm.mn("0"))),
                ),
            ),
            "=",
            mm.mn("2"),
            mm.function(
                "arcsin",
                mm.row(sig(ratio, 7), mm.mo("×"), _fn("sin", degrees(0.5 * peak.two_theta_deg, 7))),
            ),
            "=",
            degrees(partner, 7),
            lead=(
                "The Kα₂ line diffracts from the same planes, so it is not fitted freely: a "
                f"second profile of height {radiation.kalpha2_relative_intensity:g} I₀ sits "
                f"where Bragg's law puts it. For the {labels[worked]} peak worked here,"
            ),
        )
    eq.add(
        centre,
        "=",
        degrees(peak.two_theta_deg, 7),
        "±",
        mm.row(mm.number(peak.two_theta_standard_uncertainty_deg, 5), mm.mo("°")),
        mm.mo(","),
        mm.space(0.6),
        width,
        "=",
        degrees(peak.fwhm_deg, 5),
        mm.mo(","),
        mm.space(0.6),
        eta,
        "=",
        sig(peak.eta, 4),
        mm.mo(","),
        mm.space(0.6),
        mm.sub(mm.mi("I"), mm.mn("0")),
        "=",
        sig(peak.height, 5),
        lead=(
            f"Least squares over the {peak.point_count} points of the window "
            f"{peak.window_deg[0]:.3f}–{peak.window_deg[1]:.3f}° gives, for {labels[worked]}:"
        ),
        note=(
            f"Reduced χ² of the window {peak.reduced_chi_squared:.3g}. The ± is the position's "
            "standard uncertainty from the fit covariance, scaled by that χ²; it is the weight "
            "this reflection gets below."
        ),
    )
    stages.append(
        stage(
            "derivation-peak-fit",
            "Step 1. A peak position from its profile",
            f"Every one of the {n} reflections was fitted this way; the highest-angle one, "
            f"{labels[worked]}, is written out because it carries the most weight in the cell.",
            eq,
            table=ResultTable(
                columns=(
                    Column("hkl", "hkl"),
                    Column("two_theta", "Fitted 2θ₀", "°", numeric=True, digits=5),
                    Column("sigma", "u(2θ₀)", "m°", numeric=True, digits=2),
                    Column("fwhm", "FWHM", "°", numeric=True, digits=4),
                    Column("eta", "η", numeric=True, digits=3),
                    Column("chi", "χ²ν of the window", numeric=True, digits=2),
                ),
                rows=tuple(
                    {
                        "hkl": labels[i],
                        "two_theta": float(angles[i]),
                        "sigma": 1000.0 * float(sigmas[i]),
                        "fwhm": float(items[i].peak.fwhm_deg),
                        "eta": float(items[i].peak.eta),
                        "chi": float(items[i].peak.reduced_chi_squared),
                    }
                    for i in range(n)
                ),
                caption="The fitted profile of every reflection used for the cell.",
            ),
            explanation=(
                "The position, not the height or width, is what a lattice parameter needs. A "
                "window χ²ν far above one means the profile shape or the background is wrong "
                "for that peak, and its position is less certain than its ± claims."
            ),
        )
    )

    # -- Step 2: Bragg's law ------------------------------------------------------------
    theta_w = 0.5 * float(angles[worked])
    d_w = wavelength / (2.0 * math.sin(math.radians(theta_w)))
    u_theta = math.radians(0.5 * float(sigmas[worked]))
    u_d = d_w * u_theta / math.tan(math.radians(theta_w))
    eq.add(
        _s("d_spacing"),
        "=",
        mm.frac(lam, mm.row(mm.mn("2"), _fn("sin", theta))),
        lead="Bragg's law turns a position into a plane spacing,",
    )
    eq.add(
        mm.sub(_s("d_spacing"), mm.miller(hkl)),
        "=",
        mm.frac(
            quantity(wavelength, "Å", 7),
            mm.row(mm.mn("2"), mm.mo("×"), _fn("sin", degrees(theta_w, 7))),
        ),
        "=",
        quantity(d_w, "Å", 7),
        lead=f"which for {labels[worked]} is",
    )
    eq.add(
        mm.frac(mm.row(mm.mi("u"), mm.fenced(_s("d_spacing"))), _s("d_spacing")),
        "=",
        _fn("cot", theta),
        mm.space(0.17),
        mm.row(mm.mi("u"), mm.fenced(theta)),
        "=",
        _fn("cot", degrees(theta_w, 6)),
        mm.mo("×"),
        sig(u_theta, 3),
        "=",
        sig(u_d / d_w, 3),
        lead=(
            "Differentiating it shows why high angles matter: an angular uncertainty becomes a "
            "relative spacing uncertainty multiplied by cot θ, which vanishes at θ = 90°,"
        ),
        note="u(θ) is half of u(2θ), in radians.",
    )
    if system == "cubic":
        sums = indices[:, 0] ** 2 + indices[:, 1] ** 2 + indices[:, 2] ** 2
        eq.add(
            mm.sub(mm.mi("a"), mm.miller(hkl)),
            "=",
            _s("d_spacing"),
            _sqrt(mm.from_mathtext("h^2+k^2+l^2")),
            "=",
            quantity(d_w, "Å", 7),
            mm.mo("×"),
            _sqrt(mm.mn(str(int(sums[worked])))),
            "=",
            quantity(d_w * math.sqrt(float(sums[worked])), "Å", 7),
            lead="For a cubic cell each reflection alone implies a lattice parameter:",
            note="These per-reflection values drift with angle when a systematic error is "
            "present; the next step removes that drift instead of averaging over it.",
        )
    spacings = wavelength / (2.0 * np.sin(np.deg2rad(0.5 * angles)))
    stages.append(
        stage(
            "derivation-bragg",
            "Step 2. From position to plane spacing (Bragg's law)",
            f"λ = {wavelength:.6f} Å (Kα₁). Each fitted position gives one spacing.",
            eq,
            table=ResultTable(
                columns=(
                    Column("hkl", "hkl"),
                    Column("two_theta", "2θ", "°", numeric=True, digits=5),
                    Column("d", "d", "Å", numeric=True, digits=6),
                    Column("rel", "u(d)/d", numeric=True),
                ),
                rows=tuple(
                    {
                        "hkl": labels[i],
                        "two_theta": float(angles[i]),
                        "d": float(spacings[i]),
                        "rel": float(
                            math.radians(0.5 * sigmas[i]) / math.tan(math.radians(0.5 * angles[i]))
                        ),
                    }
                    for i in range(n)
                ),
                caption="Spacing and its relative uncertainty for every reflection.",
            ),
            explanation=(
                "The last column shows why high-angle reflections dominate the cell: the same "
                "angular uncertainty is a smaller spacing uncertainty there, by cot θ."
            ),
        )
    )

    # -- Step 3: the least-squares system ---------------------------------------------------
    names, constraint = _constraint_matrix(system)
    quadratic = _quadratic_rows(indices) @ constraint
    observed = np.square(np.sin(np.deg2rad(0.5 * angles)))
    sigma_s2 = np.maximum(0.5 * np.abs(np.sin(np.deg2rad(angles))) * np.deg2rad(sigmas), 1.0e-12)
    sin2 = _fn_sq("sin", theta)
    gstar = mm.sup(mm.mi("G", font="bold"), mm.mo("*"))
    h_vec = mm.mi("h", font="bold")
    if result.method == "average":
        system_stage, parameters, covariance = _average_system(
            eq,
            observed=observed,
            quadratic=quadratic,
            wavelength=wavelength,
            n=n,
            sin2=sin2,
            lam=lam,
        )
    else:
        system_stage, parameters, covariance = _cohen_system(
            eq,
            result=result,
            system=system,
            names=names,
            quadratic=quadratic,
            observed=observed,
            sigma_s2=sigma_s2,
            angles=angles,
            wavelength=wavelength,
            n=n,
            theta=theta,
            lam=lam,
            two_theta_sym=two_theta_sym,
            sin2=sin2,
            gstar=gstar,
            h_vec=h_vec,
        )
    stages.append(system_stage)
    # -- Step 4: the cell ---------------------------------------------------------------
    components = constraint @ parameters
    reciprocal = _reciprocal_tensor(components)
    direct = np.linalg.inv(reciprocal)
    cell = _cell_from_reciprocal_tensor(components)
    if system == "cubic":
        p = float(parameters[0])
        a_value = 1.0 / math.sqrt(p)
        u_p = math.sqrt(max(float(covariance[0, 0]), 0.0))
        eq.add(
            mm.mi("a"),
            "=",
            mm.frac(mm.mn("1"), _sqrt(mm.from_mathtext("a^{*2}"))),
            "=",
            mm.frac(mm.mn("1"), _sqrt(sig(p, 8))),
            "=",
            quantity(a_value, "Å", 8),
            lead="For a cubic cell G* = a*² I, so",
        )
        eq.add(
            mm.row(mm.mi("u"), mm.fenced(mm.mi("a"))),
            "=",
            mm.frac(mm.mi("a"), mm.mn("2")),
            mm.frac(
                mm.row(mm.mi("u"), mm.fenced(mm.from_mathtext("a^{*2}"))),
                mm.from_mathtext("a^{*2}"),
            ),
            "=",
            quantity(0.5 * a_value * u_p / p, "Å", 2),
            lead="and its uncertainty propagates as",
        )
    else:
        eq.add(
            gstar,
            "=",
            mm.matrix(reciprocal, digits=7),
            lead="The solved parameters fill the reciprocal metric tensor,",
        )
        eq.add(
            mm.mi("G", font="bold"),
            "=",
            mm.sup(gstar, mm.row(mm.mo(mm.MINUS), mm.mn("1"))),
            "=",
            mm.matrix(direct, digits=5),
            lead="whose inverse is the direct metric tensor, from which the cell reads off:",
        )
        eq.add(
            mm.mi("a"),
            "=",
            _sqrt(mm.sub(mm.mi("G"), mm.mn("11"))),
            "=",
            quantity(cell[0], "Å", 7),
            mm.mo(","),
            mm.space(0.6),
            mm.mi("b"),
            "=",
            _sqrt(mm.sub(mm.mi("G"), mm.mn("22"))),
            "=",
            quantity(cell[1], "Å", 7),
            mm.mo(","),
            mm.space(0.6),
            mm.mi("c"),
            "=",
            _sqrt(mm.sub(mm.mi("G"), mm.mn("33"))),
            "=",
            quantity(cell[2], "Å", 7),
            note="cos α = G₂₃/(bc), cos β = G₁₃/(ac), cos γ = G₁₂/(ab).",
        )
    stages.append(
        stage(
            "derivation-cell",
            "Step 4. From the reciprocal metric to the cell",
            "The determined cell: "
            + (
                f"a = {cell[0]:.6f} Å"
                if system == "cubic"
                else ", ".join(
                    f"{label} = {value:.6f} Å"
                    for label, value in zip(("a", "b", "c"), cell[:3], strict=True)
                )
            )
            + (
                ""
                if system == "cubic"
                else f"; α = {cell[3]:.4f}°, β = {cell[4]:.4f}°, γ = {cell[5]:.4f}°"
            )
            + ".",
            eq,
            explanation=(
                "Going through the metric tensor rather than a formula per crystal system means "
                "one inversion serves every system; the angles of a cubic, tetragonal or "
                "hexagonal cell come out at their symmetry values to rounding."
            ),
            metrics=(
                ResultMetric("a", float(cell[0]), "Å"),
                *(
                    ()
                    if system == "cubic"
                    else (
                        ResultMetric("b", float(cell[1]), "Å"),
                        ResultMetric("c", float(cell[2]), "Å"),
                    )
                ),
            ),
        )
    )

    # -- Step 5: residuals -------------------------------------------------------------------
    residual_deg = np.asarray(result.residual_two_theta_deg, dtype=float)
    eq.add(
        mm.row(mm.mi("Δ"), mm.fenced(mm.sub(two_theta_sym, mm.mi("i")))),
        "=",
        mm.frac(
            mm.row(mm.mn("2"), mm.mi("Δ"), mm.fenced(mm.sub(sin2, mm.mi("i")))),
            _fn("sin", mm.row(mm.mn("2"), mm.sub(theta, mm.mi("i")))),
        ),
        lead=(
            "Each reflection's misfit in sin²θ is converted back to an angle, which is what a "
            "diffractometer measures:"
        ),
    )
    if result.method != "average":
        eq.add(
            mm.sub(mm.sup(mm.mi("χ"), mm.mn("2")), mm.mi("ν")),
            "=",
            mm.frac(mm.mn("1"), mm.row(mm.mi("n"), mm.mo(mm.MINUS), mm.mi("m"))),
            _sum(
                _sq(
                    mm.fenced(
                        mm.frac(
                            mm.row(
                                mm.sub(mm.mi("y"), mm.mi("i")),
                                mm.mo(mm.MINUS),
                                mm.sub(mm.fenced(mm.row(_bold("X"), _bold("p"))), mm.mi("i")),
                            ),
                            mm.sub(mm.mi("σ"), mm.mi("i")),
                        )
                    )
                )
            ),
            "=",
            sig(float(result.reduced_chi_squared), 4),
            lead="and the residuals, in units of their own uncertainties, give",
            note="χ²ν ≈ 1: the positions agree with the cell to within their stated "
            "uncertainties. Much larger: something the model lacks (a second phase, strain, an "
            "unmodelled aberration) or optimistic peak uncertainties.",
        )
    stages.append(
        stage(
            "derivation-residuals",
            "Step 5. How well the cell reproduces every position",
            f"Largest misfit {1000.0 * float(np.max(np.abs(residual_deg))):.2f} m°.",
            eq,
            table=ResultTable(
                columns=(
                    Column("hkl", "hkl"),
                    Column("residual", "Δ2θ", "m°", numeric=True, digits=2),
                    Column("sigma", "u(2θ)", "m°", numeric=True, digits=2),
                    Column("ratio", "Δ2θ / u(2θ)", numeric=True, digits=2),
                ),
                rows=tuple(
                    {
                        "hkl": labels[i],
                        "residual": 1000.0 * float(residual_deg[i]),
                        "sigma": 1000.0 * float(sigmas[i]),
                        "ratio": float(residual_deg[i] / sigmas[i]),
                    }
                    for i in range(n)
                ),
                caption="Observed minus calculated position, and the same in standard "
                "uncertainties.",
            ),
            explanation=(
                "Residuals that trend with angle mean the extrapolation function does not match "
                "the aberration actually present; try another, or refine the systematic term "
                "that does."
            ),
        )
    )
    return tuple(stages)
