"""The registered display symbols, in the one form a screen can render.

Purpose
-------
:mod:`pytex.core.notation` writes Miller indices; this module writes everything
else the symbol registry names --- the Bunge angles, the lattice parameters, the
diffraction angles, the tilt axes --- as the international literature writes
them, so a control in the workbench is labelled ``φ₁`` rather than ``phi1`` and
a figure axis and a form label cannot disagree about which quantity they mean.

Why a module rather than a literal
----------------------------------
``AGENTS.md`` fixes symbol meaning centrally
(``docs/standards/terminology_and_symbol_registry.md``) and forbids formatting
notation inline. A Greek letter typed into a service declaration is inline
formatting: it is unreviewable against the registry, it is spelled three
different ways within a week (``phi1``, ``Phi 1``, ``φ1``), and nothing fails
when it drifts. Naming the *registered symbol* instead makes the spelling a
lookup, and an unregistered name a construction-time error rather than a typo
that ships.

Why the label survives
----------------------
A symbol is a shorthand for people who already know the quantity, and the
workbench is also used by people meeting it for the first time. So a symbol
never replaces the words: it is what the control *shows*, and the words are what
the control is *called* --- carried into the accessible name, the tooltip and the
help text. Compactness on screen is not bought with a form that cannot be read
by a newcomer or by a screen reader.

Two rendered forms
------------------
``text`` is Unicode, for HTML labels, plain-text output and log messages.
``latex`` is a mathtext body without delimiters, for matplotlib axis labels and
MyST prose. Both are given explicitly rather than one derived from the other,
because the mapping is not mechanical: ``φ₁`` is ``\\varphi_1`` and not
``\\phi_1``, the registry having fixed the variant form for the first Bunge
angle.

Examples
--------
>>> from pytex.core.symbols import symbol, symbol_text
>>> symbol_text("phi_1")
'φ₁'
>>> symbol("two_theta").latex
'2\\\\theta'
>>> symbol("alpha_tilt").meaning
'Primary (α) holder tilt of a double-tilt TEM stage.'
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

__all__ = [
    "Symbol",
    "has_symbol",
    "registered_symbols",
    "symbol",
    "symbol_latex",
    "symbol_text",
]


@dataclass(frozen=True)
class Symbol:
    """One registered symbol in its renderable forms.

    Attributes
    ----------
    name : str
        Registry key. Lower-case ASCII with underscores, so it can be typed in
        a service declaration and matched against the registry mechanically.
    text : str
        Unicode display form, e.g. ``"φ₁"``. Safe in HTML text content, in a
        terminal, and in a log line.
    latex : str
        Mathtext body without ``$`` delimiters, e.g. ``r"\\varphi_1"``.
    meaning : str
        One sentence, taken from the terminology and symbol registry, saying
        what the quantity is. Read by tests that check the two documents agree.
    """

    name: str
    text: str
    latex: str
    meaning: str


def _entry(name: str, text: str, latex: str, meaning: str) -> tuple[str, Symbol]:
    return name, Symbol(name=name, text=text, latex=latex, meaning=meaning)


#: Every symbol the application may name. Adding one here is the act of
#: registering it; ``docs/standards/terminology_and_symbol_registry.md`` remains
#: the prose definition and the two are checked against each other in tests.
_SYMBOLS: Mapping[str, Symbol] = MappingProxyType(
    dict(
        (
            # -- orientation -------------------------------------------------
            _entry(
                "phi_1", "φ₁", r"\varphi_1", "First Bunge Euler angle, about the specimen z axis."
            ),
            _entry("Phi", "Φ", r"\Phi", "Second Bunge Euler angle, about the new x axis."),
            _entry("phi_2", "φ₂", r"\varphi_2", "Third Bunge Euler angle, about the new z axis."),
            _entry("omega", "ω", r"\omega", "Rotation angle of an axis-angle pair."),
            _entry(
                "euler_alpha",
                "α",
                r"\alpha",
                "First Matthies (ZYZ) Euler angle, about the specimen z axis.",
            ),
            _entry(
                "euler_beta",
                "β",
                r"\beta",
                "Second Matthies (ZYZ) Euler angle, about the new y axis.",
            ),
            _entry(
                "euler_gamma",
                "γ",
                r"\gamma",
                "Third Matthies (ZYZ) Euler angle, about the new z axis.",
            ),
            # -- variant identification from one measured pair ----------------
            _entry(
                "orientation_parent",
                "P",
                r"\mathbf{P}",
                "Parent orientation matrix, taking parent crystal components to specimen ones.",
            ),
            _entry(
                "orientation_child",
                "C",
                r"\mathbf{C}",
                "Child orientation matrix, taking child crystal components to specimen ones.",
            ),
            _entry(
                "elementary_rotation",
                "R",
                r"\mathbf{R}",
                "Elementary rotation about one coordinate axis, a factor of an Euler product.",
            ),
            _entry(
                "or_rotation",
                "R",
                r"\mathbf{R}",
                "Parent-to-child rotation of an orientation relationship, crystal to crystal.",
            ),
            _entry(
                "measured_rotation",
                "Vm",
                r"\mathbf{V}_{\mathrm{m}}",
                "Measured parent-to-child rotation of one orientation pair, C transposed times P.",
            ),
            _entry(
                "variant_rotation",
                "Vk",
                r"\mathbf{V}_{k}",
                "Parent-to-child rotation of transformation variant k.",
            ),
            _entry(
                "parent_operator",
                "Sp",
                r"\mathbf{S}_{p}",
                "A proper rotation of the parent crystal point group.",
            ),
            _entry(
                "child_operator",
                "Sc",
                r"\mathbf{S}_{c}",
                "A proper rotation of the child crystal point group.",
            ),
            _entry(
                "parent_point_group",
                "Gp",
                "G_{p}",
                "Parent crystal point group, as a set of proper rotations.",
            ),
            _entry(
                "child_point_group",
                "Gc",
                "G_{c}",
                "Child crystal point group, as a set of proper rotations.",
            ),
            _entry(
                "variant_misfit",
                "θk",
                r"\theta_{k}",
                "Misfit of variant k: its smallest rotation from the measured child orientation.",
            ),
            _entry(
                "identified_misfit",
                "θ*",
                r"\theta^{*}",
                "Misfit of the identified variant, the smallest misfit over all variants.",
            ),
            _entry(
                "assignment_tolerance",
                "τ",
                r"\tau",
                "Misfit inside which a variant is accepted as the measured child's.",
            ),
            _entry(
                "residual_rotation",
                "Δg",
                r"\Delta\mathbf{g}",
                "Residual rotation between a predicted and a measured child orientation.",
            ),
            _entry(
                "statement_triad",
                "F",
                r"\mathbf{F}",
                "Orthonormal triad of a plane-and-direction statement, as matrix columns.",
            ),
            _entry(
                "unit_normal",
                "n̂",
                r"\hat{\mathbf{n}}",
                "Unit normal of a lattice plane in its crystal Cartesian frame.",
            ),
            _entry(
                "unit_direction",
                "d̂",
                r"\hat{\mathbf{d}}",
                "Unit vector along a lattice direction in its crystal Cartesian frame.",
            ),
            _entry(
                "triad_x",
                "x̂",
                r"\hat{\mathbf{x}}",
                "First triad axis: the stated direction made normal to the plane, normalized.",
            ),
            _entry(
                "triad_y",
                "ŷ",
                r"\hat{\mathbf{y}}",
                "Second triad axis, the unit plane normal crossed with the first axis.",
            ),
            _entry(
                "parallelism_deviation",
                "δ",
                r"\delta",
                "Angle between the specimen images of two members a variant holds parallel.",
            ),
            # -- lattice -----------------------------------------------------
            _entry("a", "a", "a", "Direct-lattice edge length along the a axis."),
            _entry("b", "b", "b", "Direct-lattice edge length along the b axis."),
            _entry("c", "c", "c", "Direct-lattice edge length along the c axis."),
            _entry("alpha", "α", r"\alpha", "Lattice angle between the b and c axes."),
            _entry("beta", "β", r"\beta", "Lattice angle between the c and a axes."),
            _entry("gamma", "γ", r"\gamma", "Lattice angle between the a and b axes."),
            _entry("d_spacing", "d", "d", "Interplanar spacing of a reflecting plane family."),
            # -- diffraction -------------------------------------------------
            _entry("wavelength", "λ", r"\lambda", "Radiation wavelength."),
            _entry(
                "camera_constant", "Lλ", r"L\lambda", "Camera constant of a diffraction pattern."
            ),
            _entry("camera_length", "L", "L", "Effective camera length of a diffraction geometry."),
            _entry(
                "accelerating_voltage", "V", "V", "Accelerating voltage of the electron source."
            ),
            _entry("s_1", "s₁", "s_{1}", "Deviation parameter of the first CBED fringe minimum."),
            _entry("s_2", "s₂", "s_{2}", "Deviation parameter of the second CBED fringe minimum."),
            _entry("s_3", "s₃", "s_{3}", "Deviation parameter of the third CBED fringe minimum."),
            _entry("s_4", "s₄", "s_{4}", "Deviation parameter of the fourth CBED fringe minimum."),
            _entry("s_5", "s₅", "s_{5}", "Deviation parameter of the fifth CBED fringe minimum."),
            _entry("foil_thickness", "t", "t", "Foil thickness along the beam."),
            _entry(
                "defocus",
                "Δf",
                r"\Delta f",
                "Objective lens defocus in high-resolution transmission electron microscopy.",
            ),
            _entry(
                "spherical_aberration",
                "Cs",
                "C_{s}",
                "Spherical aberration coefficient of the objective lens.",
            ),
            _entry(
                "chromatic_aberration",
                "Cc",
                "C_{c}",
                "Chromatic aberration coefficient of the objective lens.",
            ),
            _entry(
                "semiangle_cutoff",
                "αₒ",
                r"\alpha_{\mathrm{obj}}",
                "Objective aperture semiangle cutoff in HRTEM.",
            ),
            _entry(
                "focal_spread",
                "Δ",
                r"\Delta",
                "Focal spread of the illumination, the width of the temporal coherence envelope.",
            ),
            _entry(
                "spherical_aberration_5th",
                "C₅",
                "C_{5}",
                "Fifth-order spherical aberration coefficient of the objective lens.",
            ),
            _entry(
                "astigmatism_2fold",
                "C₁₂",
                "C_{12}",
                "Two-fold astigmatism amplitude of the objective lens.",
            ),
            _entry(
                "astigmatism_2fold_azimuth",
                "φ₁₂",
                r"\varphi_{12}",
                "Azimuth of the two-fold astigmatism axis in the back focal plane.",
            ),
            _entry(
                "axial_coma",
                "C₂₁",
                "C_{21}",
                "Axial coma amplitude of the objective lens.",
            ),
            _entry(
                "axial_coma_azimuth",
                "φ₂₁",
                r"\varphi_{21}",
                "Azimuth of the axial coma axis in the back focal plane.",
            ),
            _entry(
                "trefoil",
                "C₂₃",
                "C_{23}",
                "Three-fold astigmatism (trefoil) amplitude of the objective lens.",
            ),
            _entry(
                "trefoil_azimuth",
                "φ₂₃",
                r"\varphi_{23}",
                "Azimuth of the trefoil axis in the back focal plane.",
            ),
            _entry(
                "slice_thickness",
                "Δz",
                r"\Delta z",
                "Slice thickness of a multislice calculation.",
            ),
            _entry(
                "thermal_displacement",
                "uₜₕ",
                r"u_{\mathrm{th}}",
                "One-axis RMS thermal displacement of an atom.",
            ),
            _entry(
                "ctf_azimuth",
                "θ",
                r"\theta_{q}",
                "Azimuth in the back focal plane at which a transfer profile is cut.",
            ),
            # -- stage and detector -------------------------------------------
            _entry(
                "alpha_tilt", "α", r"\alpha", "Primary (α) holder tilt of a double-tilt TEM stage."
            ),
            _entry(
                "beta_tilt", "β", r"\beta", "Secondary (β) holder tilt of a double-tilt TEM stage."
            ),
            _entry(
                "pattern_centre_x",
                "x*",
                "x^{*}",
                "Pattern-centre abscissa in detector-width fractions.",
            ),
            _entry(
                "pattern_centre_y",
                "y*",
                "y^{*}",
                "Pattern-centre ordinate in detector-height fractions.",
            ),
            _entry(
                "detector_distance", "z*", "z^{*}", "Detector distance in detector-width fractions."
            ),
            # -- residual stress (sin^2 psi) ------------------------------------
            _entry(
                "stress_tilt",
                "ψ",
                r"\psi",
                "Tilt of the scattering vector from the specimen surface normal.",
            ),
            _entry(
                "stress_azimuth",
                "φ",
                r"\varphi",
                "Azimuth of the tilt plane in the specimen surface, from S1 towards S2.",
            ),
            _entry("sigma_11", "σ₁₁", r"\sigma_{11}", "Normal stress along specimen axis S1."),
            _entry("sigma_22", "σ₂₂", r"\sigma_{22}", "Normal stress along specimen axis S2."),
            _entry("sigma_33", "σ₃₃", r"\sigma_{33}", "Normal stress along the surface normal S3."),
            _entry("sigma_12", "σ₁₂", r"\sigma_{12}", "In-plane shear stress on the S1-S2 axes."),
            _entry("sigma_13", "σ₁₃", r"\sigma_{13}", "Out-of-plane shear stress on S1 and S3."),
            _entry("sigma_23", "σ₂₃", r"\sigma_{23}", "Out-of-plane shear stress on S2 and S3."),
            _entry(
                "sigma_phi",
                "σφ",
                r"\sigma_{\varphi}",
                "Normal stress along an azimuth in the specimen surface.",
            ),
            _entry(
                "dec_s1",
                "S₁",
                "S_{1}",
                "First diffraction elastic constant of a reflection, -nu/E when isotropic.",
            ),
            _entry(
                "dec_half_s2",
                "½S₂",
                r"\frac{1}{2}S_{2}",
                "Second diffraction elastic constant of a reflection, (1 + nu)/E when isotropic.",
            ),
            _entry("d_zero", "d₀", "d_{0}", "Stress-free interplanar spacing of a reflection."),
            _entry("a_zero", "a₀", "a_{0}", "Stress-free lattice parameter along the a axis."),
            _entry("c_zero", "c₀", "c_{0}", "Stress-free lattice parameter along the c axis."),
            _entry("youngs_modulus", "E", "E", "Young's modulus of an isotropic solid."),
            _entry("poisson_ratio", "ν", r"\nu", "Poisson's ratio of an isotropic solid."),
            _entry("stiffness_c11", "C₁₁", "C_{11}", "Single-crystal stiffness C11 in Voigt form."),
            _entry("stiffness_c12", "C₁₂", "C_{12}", "Single-crystal stiffness C12 in Voigt form."),
            _entry("stiffness_c44", "C₄₄", "C_{44}", "Single-crystal stiffness C44 in Voigt form."),
            # -- FIB lamella planning -------------------------------------------
            _entry(
                "lamella_residual",
                "ε*",
                r"\varepsilon^{*}",
                "Angle of the best target zone-axis member out of the surface plane, the residual "
                "TEM tilt of a vertically milled lamella.",
            ),
            _entry(
                "lamella_azimuth",
                "θS",
                r"\theta_{S}",
                "Azimuth of the lamella normal in the FIB sample frame, from X_s towards Y_s.",
            ),
            _entry(
                "lamella_image_azimuth",
                "θI",
                r"\theta_{I}",
                "Azimuth of the lamella normal in the SEM image frame.",
            ),
            _entry(
                "ion_azimuth",
                "θion",
                r"\theta_{\mathrm{ion}}",
                "Pattern rotation entered into the FIB for the lamella normal.",
            ),
            _entry(
                "column_angle",
                "T",
                "T",
                "Angle between the electron and ion columns of a FIB-SEM, the milling stage tilt.",
            ),
            _entry(
                "rotation_sense",
                "sR",
                "s_{R}",
                "Calibrated sense (+1 or -1) of the FIB pattern rotation against the azimuth.",
            ),
            _entry(
                "rotation_offset",
                "R₀",
                "R_{0}",
                "Calibrated offset of the FIB pattern rotation at sample azimuth zero.",
            ),
            _entry(
                "stage_rotation",
                "Rst",
                r"R_{\mathrm{st}}",
                "Stage rotation reading at which a lamella is milled.",
            ),
            _entry(
                "mount_rotation",
                "φ",
                r"\phi",
                "Unknown in-plane rotation of a lamella about its normal on the TEM grid.",
            ),
            _entry("lamella_length", "L", "L", "Length of a lamella along its long axis t_L."),
            _entry(
                "lamella_width",
                "W",
                "W",
                "Trench-to-trench width of a lamella along its normal n_L.",
            ),
            _entry("mill_depth", "D", "D", "Milling depth of a lamella below the surface."),
            _entry(
                "coverage_factor",
                "k",
                "k",
                "Coverage factor of an expanded uncertainty U = k u.",
            ),
            # -- powder diffraction and line-profile analysis -------------------
            _entry(
                "two_theta",
                "2θ",
                r"2\theta",
                "Scattering angle of a powder reflection, twice its Bragg angle.",
            ),
            _entry(
                "bragg_angle",
                "θ",
                r"\theta",
                "Bragg angle of a reflection, half its scattering angle.",
            ),
            _entry(
                "fwhm_measured",
                "Hₘ",
                r"H_{\mathrm{m}}",
                "Measured full width at half maximum of a specimen peak, in degrees of 2θ.",
            ),
            _entry(
                "fwhm_instrument",
                "Hᵢ",
                r"H_{\mathrm{i}}",
                "Instrumental full width at half maximum at a reflection's angle, in degrees.",
            ),
            _entry(
                "fwhm_specimen",
                "β",
                r"\beta",
                "Specimen-only full width at half maximum of a reflection, the instrument removed.",
            ),
            _entry(
                "caglioti_u",
                "U",
                r"U",
                "Caglioti coefficient of the tan-squared term of the instrumental width.",
            ),
            _entry(
                "caglioti_v",
                "V",
                r"V",
                "Caglioti coefficient of the tan term of the instrumental width.",
            ),
            _entry(
                "caglioti_w",
                "W",
                r"W",
                "Caglioti constant term of the instrumental width.",
            ),
            _entry(
                "scherrer_constant",
                "K",
                r"K",
                "Scherrer shape factor relating breadth to crystallite size, 0.9 by convention.",
            ),
            _entry(
                "crystallite_size",
                "D",
                r"D",
                "Apparent crystallite size from line broadening.",
            ),
            _entry(
                "microstrain",
                "ε",
                r"\varepsilon",
                "Microstrain from line broadening, the Williamson-Hall slope.",
            ),
            # -- texture -------------------------------------------------------
            _entry("halfwidth", "ψ", r"\psi", "Halfwidth of an ODF kernel."),
            # -- misc ----------------------------------------------------------
        )
    )
)


def registered_symbols() -> Mapping[str, Symbol]:
    """Return the whole registry, keyed by name.

    When to use
    -----------
    In tests and in tooling that must enumerate what is registered --- the
    manifest test that checks every symbol a parameter names exists, and the
    documentation test that checks the registry and this module agree. Callers
    that want one symbol should use :func:`symbol`, which fails usefully.

    Returns
    -------
    Mapping[str, Symbol]
        A read-only view. The registry is immutable at runtime: a symbol is
        added by editing this module, which is the reviewable act.
    """

    return _SYMBOLS


def has_symbol(name: str) -> bool:
    """Whether ``name`` is a registered symbol."""

    return name in _SYMBOLS


def symbol(name: str) -> Symbol:
    """Look one symbol up by its registered name.

    Parameters
    ----------
    name : str
        Registry key, e.g. ``"phi_1"``.

    Returns
    -------
    Symbol
        Its Unicode form, its mathtext form, and its one-line meaning.

    Raises
    ------
    KeyError
        If the name is not registered. The message lists the near matches,
        because the usual cause is a spelling (``"phi1"`` for ``"phi_1"``) and
        the usual fix is one character.

    Examples
    --------
    >>> symbol("Phi").text
    'Φ'
    """

    try:
        return _SYMBOLS[name]
    except KeyError:
        stem = name.lower().replace("_", "")
        near = sorted(key for key in _SYMBOLS if key.lower().replace("_", "").startswith(stem[:3]))
        hint = f" Did you mean: {', '.join(near)}?" if near else ""
        raise KeyError(
            f"{name!r} is not a registered symbol. Register it in "
            f"pytex.core.symbols and in docs/standards/"
            f"terminology_and_symbol_registry.md before using it.{hint}"
        ) from None


def symbol_text(name: str) -> str:
    """The Unicode display form of a registered symbol."""

    return symbol(name).text


def symbol_latex(name: str) -> str:
    """The mathtext body of a registered symbol, without ``$`` delimiters."""

    return symbol(name).latex
