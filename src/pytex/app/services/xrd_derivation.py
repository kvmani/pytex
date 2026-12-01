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
from typing import Any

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

__all__ = ["size_strain_derivation"]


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
