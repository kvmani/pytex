# ruff: noqa: RUF001
"""Residual stress by the sin²ψ method.

Registers ``xrd.residual_stress``.
Private part of :mod:`pytex.app.services.xrd_stress`, which imports it.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, cast

import numpy as np

from pytex.app.errors import InvalidInputError
from pytex.app.phases import phase_from_request
from pytex.app.radiation import radiation_from_request, radiation_parameters
from pytex.app.registry import (
    REGISTRY,
    BooleanParameter,
    ChoiceParameter,
    DocumentationLink,
    IndicesParameter,
    IntegerParameter,
    NumberParameter,
    TextParameter,
)
from pytex.app.services._xrd_stress_inputs import (
    _CITATION_DOELLE,
    _CITATION_GUM,
    _CITATION_HAUK,
    _CITATION_MACHERAUCH,
    _CITATION_NOYAN_COHEN,
    _CITATION_NPL,
    _CITATION_WELZEL,
    _DEMO_PHIS,
    _DEMO_PSIS,
    _MATERIAL_LABELS,
    _METHOD_LABELS,
    _MODEL_LABELS,
    _STATE_LABELS,
    _angles,
    _demonstration_stress,
    _elastic_constants,
    _excluded_indices,
    _orientation_pairs,
)
from pytex.app.services._xrd_stress_result import _build_result
from pytex.app.services.calculator import phase_parameter, plane_label
from pytex.diffraction.xrd_residual_stress import (
    SINGLE_CRYSTAL_STIFFNESS_GPA,
    ResidualStressResult,
    Sin2PsiMeasurement,
    determine_residual_stress,
    parse_stress_peak_positions,
    parse_stress_scans,
    residual_stress_pipeline,
    simulate_sin2psi_measurement,
)


def _stress_reflection(request: dict[str, Any]) -> tuple[int, int, int]:
    """The (hkl) whose spacing is measured: exactly three Miller indices."""

    hkl = tuple(int(value) for value in request["reflection"])
    if len(hkl) != 3:
        raise InvalidInputError(
            "The stress reflection needs three Miller indices.", field="reflection"
        )
    return (hkl[0], hkl[1], hkl[2])


def _stress_free_spacing(
    request: dict[str, Any],
    lattice: Any,
    reflection: tuple[int, int, int],
    *,
    cubic: bool,
    radiation: Any,
    label: str,
) -> tuple[float, float, float, float]:
    """The stress-free spacing d₀ of the reflection, from the given or tabulated cell.

    Returns d₀, the spacing of the tabulated cell, u(d₀), and the Bragg angle 2θ at d₀.
    """

    a0 = request.get("a0_angstrom")
    c0 = request.get("c0_angstrom")
    scale_a = 1.0 if a0 is None else float(a0) / lattice.a
    scale_c = scale_a if c0 is None else float(c0) / lattice.c
    if cubic:
        scale_c = scale_a
    stress_free = replace(
        lattice, a=lattice.a * scale_a, b=lattice.b * scale_a, c=lattice.c * scale_c
    )
    reciprocal = stress_free.reciprocal_basis().matrix @ np.asarray(reflection, dtype=float)
    magnitude = float(np.linalg.norm(reciprocal))
    if magnitude == 0.0:
        raise InvalidInputError("The reflection (0 0 0) has no spacing.", field="reflection")
    d0 = 1.0 / magnitude
    tabulated_reciprocal = lattice.reciprocal_basis().matrix @ np.asarray(reflection, dtype=float)
    d0_tabulated = 1.0 / float(np.linalg.norm(tabulated_reciprocal))
    u_d0 = d0 * float(request["a0_uncertainty_angstrom"]) / stress_free.a
    if radiation.wavelength_angstrom >= 2.0 * d0:
        raise InvalidInputError(
            f"The {label} reflection (d₀ = {d0:.4f} Å) cannot diffract "
            f"{radiation.name} (λ = {radiation.wavelength_angstrom:.4f} Å): λ > 2d.",
            field="reflection",
            hint="Choose a lower-index reflection or a shorter wavelength.",
        )
    bragg = float(np.rad2deg(2.0 * np.arcsin(radiation.wavelength_angstrom / (2.0 * d0))))
    return d0, d0_tabulated, u_d0, bragg


def _stress_determination(
    request: dict[str, Any],
    *,
    source: str,
    geometry: Any,
    radiation: Any,
    d0: float,
    d0_tabulated: float,
    bragg: float,
    pairs: Any,
    common: dict[str, Any],
    name: str,
) -> tuple[ResidualStressResult, Sin2PsiMeasurement | None, np.ndarray | None]:
    """The stress from pasted peak positions, pasted scans, or a generated demonstration.

    Returns the result, the scans it was measured from (none for positions), and the
    demonstration's true stress (none for a measurement).
    """

    measurement: Sin2PsiMeasurement | None = None
    true_stress: np.ndarray | None = None
    if source == "positions":
        peaks = parse_stress_peak_positions(str(request.get("measurement") or ""))
        result = determine_residual_stress(
            peaks,
            wavelength_angstrom=radiation.wavelength_angstrom,
            d0_angstrom=d0,
            excluded=_excluded_indices(peaks, pairs),
            **common,
        )
        return result, measurement, true_stress
    if source == "demonstration":
        true_stress = _demonstration_stress(request)
        measurement = simulate_sin2psi_measurement(
            d0_angstrom=d0_tabulated,
            stress_mpa=true_stress,
            dec=common["dec"],
            phi_deg=_angles(request["demo_azimuths"], field="demo_azimuths"),
            psi_deg=_angles(request["demo_tilts"], field="demo_tilts"),
            radiation=radiation,
            fwhm_deg=float(request["demo_fwhm_deg"]),
            geometry=geometry,
            apply_lpa=True,
            seed=int(request["demo_seed"]),
            name=name,
            corrupted=_orientation_pairs(
                request.get("demo_bad_points"), field="demo_bad_points"
            ),
        )
    else:
        measurement = parse_stress_scans(
            str(request.get("measurement") or ""),
            radiation=radiation,
            geometry=geometry,
            name="pasted measurement",
        )
    result = residual_stress_pipeline(
        measurement,
        d0_angstrom=d0,
        excluded=_excluded_indices(measurement.scans, pairs),
        expected_two_theta_deg=bragg,
        window_deg=float(request["window_deg"]),
        peak_method=cast(Any, request["peak_method"]),
        expected_fwhm_deg=float(request["expected_fwhm_deg"]),
        lpa_correction=bool(request["lpa_correction"]),
        **common,
    )
    return result, measurement, true_stress


def _stress_failure_field(message: str, *, source: str, bragg: float) -> tuple[str, str]:
    """The request field a failed determination points at, and what to change there."""

    field = "measurement" if source != "demonstration" else "demo_tilts"
    hint = (
        "Check the table: angles in degrees, one row per point (scans) or per tilt "
        "(positions), at least three tilts."
    )
    if "below the" in message:
        field, hint = "geometry", "Use χ-tilting or smaller tilts for this reflection."
    elif "triaxial" in message:
        field, hint = "refine_d0", "Switch off the d₀ refinement for a triaxial evaluation."
    elif "remain after the exclusions" in message:
        field, hint = "excluded_points", "Include some of the excluded measurements again."
    elif "cover the reflection" in message:
        field, hint = (
            "window_deg",
            f"The scans must include the reflection near 2θ = {bragg:.2f}°; check the "
            "reflection, the radiation and the stress-free lattice parameter.",
        )
    return field, hint


@REGISTRY.operation(
    "xrd.residual_stress",
    title="Residual stress (sin²ψ)",
    summary=(
        "The in-plane stress tensor from peak shifts at several tilts and azimuths, with every "
        "intermediate result, its uncertainty budget, and a downloadable report."
    ),
    help_text=(
        "A symmetric θ–2θ scan sees only the planes parallel to the surface, and a stress in "
        "the surface reaches them only through the Poisson contraction — small, and "
        "indistinguishable from a change of composition. Tilting the specimen by ψ brings "
        "inclined planes into reflection, and it is the *change* of their spacing with "
        "inclination that measures the stress.\n\n"
        "The fundamental equation: the strain along the scattering vector at azimuth φ and "
        "tilt ψ is ε = ½S₂·(m·σ·m) + S₁·tr σ, which under plane stress is "
        "ε = ½S₂·σφ·sin²ψ + S₁·(σ11 + σ22). So **d is linear in sin²ψ and the slope is "
        "d₀·½S₂·σφ**. Because the stress comes from a slope, an error in d₀ only rescales it; "
        "d₀ matters for the absolute strain, and so for σ11 + σ22 through S₁.\n\n"
        "Three azimuths not 180° apart give the three in-plane components. Tilts of both "
        "signs expose out-of-plane shear, which splits the ψ > 0 and ψ < 0 branches "
        "(ψ-splitting). The **diffraction elastic constants** S₁ and ½S₂ belong to the "
        "reflection: computed here from single-crystal stiffness under the Reuss, Voigt, "
        "Neerfeld–Hill or Kröner grain-interaction model, or from E and ν.\n\n"
        "Each peak is located by a Kα1/Kα2 pseudo-Voigt fit (or, as a cross-check, by a "
        "parabola or a centroid after Kα2 stripping) with a standard uncertainty. All positions "
        "then enter one weighted least-squares fit for the tensor, beside the classical line "
        "per azimuth. The uncertainty budget separates the statistical part from d₀ and the "
        "elastic constants, and a Monte Carlo propagation checks it.\n\n"
        "**Data.** The demonstration generates a measurement of a *known* stress, so every "
        "number can be checked. Measured data are pasted or opened as a table: either whole "
        "scans (four columns φ ψ 2θ intensity, one row per point) or peak positions already "
        "located elsewhere (φ ψ 2θ and optionally u(2θ))."
    ),
    parameters=(
        phase_parameter(
            help_text=(
                "The phase the stress is measured in. Its cell, with the stress-free lattice "
                "parameter below, gives d₀ of the reflection; its symmetry decides how the "
                "elastic constants are averaged."
            ),
            builtin="fe_bcc",
        ),
        IndicesParameter(
            name="reflection",
            label="Stress reflection",
            help_text=(
                "The (hkl) measured at every tilt. Choose a reflection at high 2θ — strain "
                "sensitivity grows as tanθ — such as ferrite (211) with Cr Kα at 156°."
            ),
            default=[2, 1, 1],
        ),
        *radiation_parameters(
            help_text=(
                "Cr Kα is conventional for ferritic steel, Co or Mn Kα for austenite, Cu Kα for "
                "nickel alloys at (420). The wavelength converts every angle to a spacing."
            ),
            default="cr_ka_doublet",
        ),
        NumberParameter(
            name="a0_angstrom",
            label="Stress-free lattice parameter a",
            help_text=(
                "a₀ of the unstressed material, from which d₀ of the reflection is computed. "
                "Leave empty to use the phase's tabulated cell. Measure it on stress-free "
                "material of the same composition: a d₀ error moves σ11 + σ22 through S₁."
            ),
            units="Å",
            required=False,
            minimum=0.5,
            maximum=50.0,
            symbol="a_zero",
            row="stress_free_cell",
            group="Stress-free reference",
        ),
        NumberParameter(
            name="c0_angstrom",
            label="Stress-free lattice parameter c",
            help_text=(
                "c₀ for a hexagonal, tetragonal or orthorhombic cell. Leave empty to scale the "
                "tabulated c with a₀. Ignored for cubic phases."
            ),
            units="Å",
            required=False,
            minimum=0.5,
            maximum=50.0,
            symbol="c_zero",
            row="stress_free_cell",
            group="Stress-free reference",
        ),
        NumberParameter(
            name="a0_uncertainty_angstrom",
            label="Standard uncertainty of the stress-free lattice parameter",
            help_text=(
                "u(a₀), carried into the budget as u(d₀)/d₀ = u(a₀)/a₀. A part in 10⁴ is a "
                "good laboratory d₀; composition differences are often worse."
            ),
            units="Å",
            default=0.0003,
            minimum=0.0,
            maximum=0.1,
            group="Stress-free reference",
        ),
        BooleanParameter(
            name="refine_d0",
            label="Determine d₀ from the data (plane stress)",
            help_text=(
                "Refine d₀ with the stress under the assumption σ33 = 0, instead of using the "
                "value above. Useful when no stress-free reference exists; not possible with "
                "the triaxial evaluation, where σ33 and d₀ are inseparable."
            ),
            default=False,
            group="Stress-free reference",
        ),
        ChoiceParameter(
            name="dec_model",
            label="Elastic-constant model",
            help_text=(
                "How S₁ and ½S₂ of the reflection are obtained. Kröner's self-consistent model "
                "is usually closest to measurement for untextured cubic metals; Reuss and Voigt "
                "bound it; the isotropic constants ignore the reflection entirely."
            ),
            options=tuple(
                (key, _MODEL_LABELS[key], description)
                for key, description in (
                    ("kroener", "Eshelby sphere in the self-consistent effective medium."),
                    ("reuss", "Every grain carries the macroscopic stress."),
                    ("voigt", "Every grain carries the macroscopic strain."),
                    ("hill", "The mean of the Reuss and Voigt constants."),
                    ("isotropic", "From Young's modulus and Poisson's ratio."),
                    ("user", "Enter S₁ and ½S₂ directly."),
                )
            ),
            default="kroener",
            group="Elastic constants",
        ),
        ChoiceParameter(
            name="stiffness_source",
            label="Single-crystal stiffness",
            help_text=(
                "The single-crystal constants the grain-interaction models average. "
                "'From the phase' uses the tabulated constants of the built-in phase chosen."
            ),
            options=(
                ("auto", "From the phase", "Tabulated for Fe, Ni, Al, Cu, W and α-Ti."),
                *(
                    (key, _MATERIAL_LABELS[key], "Tabulated at room temperature.")
                    for key in SINGLE_CRYSTAL_STIFFNESS_GPA
                ),
                ("custom", "Cubic, entered below", "C₁₁, C₁₂ and C₄₄ from the fields below."),
            ),
            default="auto",
            group="Elastic constants",
        ),
        NumberParameter(
            name="dec_uncertainty_percent",
            label="Relative uncertainty of the elastic constants",
            help_text=(
                "u(S)/S for both constants, carried into the budget. The spread between the "
                "Reuss and Voigt constants of the reflection is a fair guide; 5 % is typical."
            ),
            units="%",
            default=5.0,
            minimum=0.0,
            maximum=50.0,
            group="Elastic constants",
        ),
        NumberParameter(
            name="c11_gpa",
            label="Single-crystal stiffness C11",
            help_text="For the 'Cubic, entered below' stiffness.",
            units="GPa",
            default=231.4,
            minimum=1.0,
            maximum=2000.0,
            symbol="stiffness_c11",
            row="cubic_stiffness",
            advanced=True,
            group="Elastic constants",
        ),
        NumberParameter(
            name="c12_gpa",
            label="Single-crystal stiffness C12",
            help_text="For the 'Cubic, entered below' stiffness.",
            units="GPa",
            default=134.7,
            minimum=0.0,
            maximum=2000.0,
            symbol="stiffness_c12",
            row="cubic_stiffness",
            advanced=True,
            group="Elastic constants",
        ),
        NumberParameter(
            name="c44_gpa",
            label="Single-crystal stiffness C44",
            help_text="For the 'Cubic, entered below' stiffness.",
            units="GPa",
            default=116.4,
            minimum=1.0,
            maximum=2000.0,
            symbol="stiffness_c44",
            row="cubic_stiffness",
            advanced=True,
            group="Elastic constants",
        ),
        NumberParameter(
            name="youngs_modulus_gpa",
            label="Young's modulus",
            help_text="For the isotropic model.",
            units="GPa",
            default=210.0,
            minimum=1.0,
            maximum=2000.0,
            symbol="youngs_modulus",
            row="isotropic_constants",
            advanced=True,
            group="Elastic constants",
        ),
        NumberParameter(
            name="poisson_ratio",
            label="Poisson's ratio",
            help_text="For the isotropic model.",
            default=0.28,
            minimum=-0.99,
            maximum=0.49,
            symbol="poisson_ratio",
            row="isotropic_constants",
            advanced=True,
            group="Elastic constants",
        ),
        NumberParameter(
            name="s1_per_tpa",
            label="Diffraction elastic constant S1",
            help_text="For entering the constants directly, in 1/TPa (10⁻⁶/MPa).",
            units="TPa⁻¹",
            default=-1.25,
            minimum=-50.0,
            maximum=0.0,
            symbol="dec_s1",
            row="direct_constants",
            advanced=True,
            group="Elastic constants",
        ),
        NumberParameter(
            name="half_s2_per_tpa",
            label="Diffraction elastic constant half S2",
            help_text="For entering the constants directly, in 1/TPa (10⁻⁶/MPa).",
            units="TPa⁻¹",
            default=5.8,
            minimum=0.01,
            maximum=100.0,
            symbol="dec_half_s2",
            row="direct_constants",
            advanced=True,
            group="Elastic constants",
        ),
        ChoiceParameter(
            name="data_source",
            label="Data",
            help_text=(
                "A demonstration of a known stress, or your own measurement pasted (or opened "
                "with **Open a measurement file**) in the box below."
            ),
            options=(
                (
                    "demonstration",
                    "Generate a demonstration measurement",
                    "Synthetic scans of a known stress, with counting noise.",
                ),
                (
                    "scans",
                    "Measured scans (φ ψ 2θ intensity)",
                    "One row per measured point; the peaks are located here.",
                ),
                (
                    "positions",
                    "Measured peak positions (φ ψ 2θ [u])",
                    "Peaks already located elsewhere; optional fourth column u(2θ).",
                ),
            ),
            default="demonstration",
            group="Measurement",
        ),
        ChoiceParameter(
            name="geometry",
            label="Tilt geometry",
            help_text=(
                "ω-tilting tilts in the diffraction plane, so absorption changes across the "
                "profile and the peak broadens with tilt; χ-tilting tilts about the line of "
                "the diffraction plane and the surface, and does neither."
            ),
            options=(
                ("omega", "ω (iso-inclination)", "Tilt in the diffraction plane."),
                ("chi", "χ (side-inclination)", "Tilt perpendicular to it."),
            ),
            default="omega",
            group="Measurement",
        ),
        TextParameter(
            name="measurement",
            label="Measured data",
            help_text=(
                "Scans: four numbers per line, φ ψ 2θ intensity, one line per measured point "
                "(a scan is the lines sharing φ and ψ). Peak positions: φ ψ 2θ and optionally "
                "u(2θ), one line per tilt. Angles in degrees; whitespace, commas or "
                "semicolons separate; `#` starts a comment; a header line is skipped. Ignored "
                "for the demonstration."
            ),
            multiline=True,
            required=False,
            default="",
            placeholder="0  -45  155.20  412\n0  -45  155.25  436",
            advanced=True,
            group="Measurement",
        ),
        NumberParameter(
            name="true_sigma_11_mpa",
            label="Demonstration stress sigma 11",
            help_text="The stress the demonstration is generated with, along S1.",
            units="MPa",
            default=-350.0,
            minimum=-3000.0,
            maximum=3000.0,
            symbol="sigma_11",
            row="true_in_plane",
            group="Demonstration",
        ),
        NumberParameter(
            name="true_sigma_22_mpa",
            label="Demonstration stress sigma 22",
            help_text="The stress the demonstration is generated with, along S2.",
            units="MPa",
            default=-150.0,
            minimum=-3000.0,
            maximum=3000.0,
            symbol="sigma_22",
            row="true_in_plane",
            group="Demonstration",
        ),
        NumberParameter(
            name="true_sigma_12_mpa",
            label="Demonstration stress sigma 12",
            help_text="The in-plane shear the demonstration is generated with.",
            units="MPa",
            default=60.0,
            minimum=-3000.0,
            maximum=3000.0,
            symbol="sigma_12",
            row="true_in_plane",
            group="Demonstration",
        ),
        NumberParameter(
            name="true_sigma_13_mpa",
            label="Demonstration stress sigma 13",
            help_text=(
                "Out-of-plane shear in the demonstration. Non-zero values split the ψ > 0 and "
                "ψ < 0 branches."
            ),
            units="MPa",
            default=0.0,
            minimum=-1000.0,
            maximum=1000.0,
            symbol="sigma_13",
            row="true_shear",
            advanced=True,
            group="Demonstration",
        ),
        NumberParameter(
            name="true_sigma_23_mpa",
            label="Demonstration stress sigma 23",
            help_text="Out-of-plane shear in the demonstration.",
            units="MPa",
            default=0.0,
            minimum=-1000.0,
            maximum=1000.0,
            symbol="sigma_23",
            row="true_shear",
            advanced=True,
            group="Demonstration",
        ),
        TextParameter(
            name="demo_azimuths",
            label="Demonstration azimuths",
            help_text="Azimuths φ in degrees, comma separated.",
            default=_DEMO_PHIS,
            max_length=120,
            advanced=True,
            group="Demonstration",
        ),
        TextParameter(
            name="demo_tilts",
            label="Demonstration tilts",
            help_text=(
                "Tilts ψ in degrees, comma separated. The default steps equally in sin²ψ from "
                "0 to 0.5 on both sides."
            ),
            default=_DEMO_PSIS,
            max_length=200,
            advanced=True,
            group="Demonstration",
        ),
        NumberParameter(
            name="demo_fwhm_deg",
            label="Demonstration peak width",
            help_text="FWHM at ψ = 0; it grows as 1/cosψ under ω-tilting.",
            units="° 2θ",
            default=1.2,
            minimum=0.05,
            maximum=6.0,
            advanced=True,
            group="Demonstration",
        ),
        TextParameter(
            name="demo_bad_points",
            label="Demonstration bad measurements",
            help_text=(
                "φ ψ pairs (degrees, separated by semicolons) at which the demonstration's peak is "
                "displaced by 0.25° 2θ, as a specimen-height error at that one tilt would do: a "
                "known bad point to find in the plot and exclude."
            ),
            required=False,
            default="",
            max_length=400,
            placeholder="45 30",
            advanced=True,
            group="Demonstration",
        ),
        IntegerParameter(
            name="demo_seed",
            label="Demonstration noise seed",
            help_text="Seed of the counting noise, so a demonstration is reproducible.",
            default=20260924,
            minimum=0,
            maximum=2**31 - 1,
            advanced=True,
            group="Demonstration",
            field_width="short",
        ),
        ChoiceParameter(
            name="stress_state",
            label="Stress state",
            help_text=(
                "Biaxial assumes no stress on the free surface's normal (σi3 = 0), which holds "
                "within the few micrometres X-rays reach. Add the out-of-plane shear when the "
                "branches split; the triaxial evaluation also frees σ33 and needs an exact d₀."
            ),
            options=tuple(
                (key, _STATE_LABELS[key], description)
                for key, description in (
                    ("biaxial", "Needs three azimuths."),
                    ("biaxial_shear", "Needs tilts of both signs."),
                    ("triaxial", "Needs an exact d₀."),
                )
            ),
            default="biaxial",
            group="Evaluation",
        ),
        ChoiceParameter(
            name="peak_method",
            label="Peak location",
            help_text=(
                "The profile fit models the Kα doublet and is the default. The parabola and the "
                "centroid are classical cross-checks, applied after Kα2 stripping."
            ),
            options=(
                ("pseudo_voigt", _METHOD_LABELS["pseudo_voigt"], "Recommended."),
                ("parabola", _METHOD_LABELS["parabola"], "The top 20 % of the stripped peak."),
                ("centroid", _METHOD_LABELS["centroid"], "Continuous window at half maximum."),
            ),
            default="pseudo_voigt",
            group="Evaluation",
        ),
        TextParameter(
            name="excluded_points",
            label="Excluded measurements",
            help_text=(
                "Measurements left out of every fit, as φ ψ pairs in degrees separated by "
                "semicolons, e.g. `0 -45; 90 30`. Click a point in the d against sin²ψ plot to "
                "add or remove it, then press Refit. An excluded point stays in the plot and the "
                "report, with the strain the tensor fitted without it predicts, so the decision "
                "can be checked and reversed. Exclude a bad peak location; do not exclude a "
                "point only because it disagrees with a straight line — curvature is information."
            ),
            required=False,
            default="",
            max_length=4000,
            placeholder="0 -45; 90 30",
            group="Evaluation",
        ),
        BooleanParameter(
            name="lpa_correction",
            label="Correct for Lorentz-polarization and absorption",
            help_text=(
                "Divide each profile by the LPA factor before locating the peak. Broad peaks "
                "are skewed by it, differently at each tilt under ω-tilting."
            ),
            default=True,
            group="Evaluation",
        ),
        NumberParameter(
            name="window_deg",
            label="Fit window",
            help_text=(
                "Width of scan, centred on the expected peak, that the peak is located in. "
                "Wide enough for the peak and some background on both sides."
            ),
            units="° 2θ",
            default=8.0,
            minimum=0.5,
            maximum=40.0,
            advanced=True,
            group="Evaluation",
        ),
        NumberParameter(
            name="expected_fwhm_deg",
            label="Expected peak width",
            help_text="Starting width of the profile fit; right to within a factor of two.",
            units="° 2θ",
            default=1.2,
            minimum=0.02,
            maximum=8.0,
            advanced=True,
            group="Evaluation",
        ),
        IntegerParameter(
            name="monte_carlo_draws",
            label="Monte Carlo draws",
            help_text=(
                "Draws of every input from its uncertainty, refitted each time, as a check on "
                "the linear propagation. Zero skips it."
            ),
            default=2000,
            minimum=0,
            maximum=100000,
            advanced=True,
            group="Evaluation",
            field_width="short",
        ),
    ),
    returns=(
        "The stress tensor with its uncertainty budget, the per-azimuth d against sin²ψ lines, "
        "every located peak, and a staged report with publication figures."
    ),
    panel="xrd",
    citations=(
        _CITATION_MACHERAUCH,
        _CITATION_NOYAN_COHEN,
        _CITATION_HAUK,
        _CITATION_DOELLE,
        _CITATION_WELZEL,
        _CITATION_NPL,
        _CITATION_GUM,
    ),
    tags=(
        "XRD",
        "residual stress",
        "stress",
        "strain",
        "sin2psi",
        "sin²ψ",
        "X-ray elastic constants",
        "psi splitting",
        "Kröner",
    ),
    documentation=DocumentationLink(
        "Residual stress by the sin²ψ method", "algorithms/residual_stress_sin2psi"
    ),
)
def _residual_stress(request: dict[str, Any]) -> dict[str, Any]:
    spec, phase = phase_from_request(request["phase"])
    radiation = radiation_from_request(request)
    reflection = _stress_reflection(request)
    label = plane_label(reflection, spec=spec)

    # -- the stress-free spacing -------------------------------------------
    cubic = spec.crystal_system == "cubic"
    d0, d0_tabulated, u_d0, bragg = _stress_free_spacing(
        request, phase.lattice, reflection, cubic=cubic, radiation=radiation, label=label
    )

    # -- the elastic constants ---------------------------------------------
    dec, stiffness, stiffness_note = _elastic_constants(request, spec, phase, reflection, label)

    # -- the measurement ---------------------------------------------------
    source = str(request["data_source"])
    geometry = cast(Any, request["geometry"])
    stress_state = cast(Any, request["stress_state"])
    common = {
        "dec": dec,
        "stress_state": stress_state,
        "d0_uncertainty_angstrom": u_d0,
        "refine_d0": bool(request["refine_d0"]),
        "monte_carlo_draws": int(request["monte_carlo_draws"]),
        "seed": int(request["demo_seed"]),
        "reflection_label": label,
        "phase_name": spec.name,
    }
    pairs = _orientation_pairs(request.get("excluded_points"))
    try:
        result, measurement, true_stress = _stress_determination(
            request,
            source=source,
            geometry=geometry,
            radiation=radiation,
            d0=d0,
            d0_tabulated=d0_tabulated,
            bragg=bragg,
            pairs=pairs,
            common=common,
            name=f"demonstration: {spec.name} {label}",
        )
    except ValueError as error:
        message = str(error)
        field, hint = _stress_failure_field(message, source=source, bragg=bragg)
        raise InvalidInputError(
            f"The residual stress could not be determined: {message}", field=field, hint=hint
        ) from error

    return _build_result(
        request=request,
        spec=spec,
        label=label,
        radiation=radiation,
        bragg=bragg,
        d0_tabulated=d0_tabulated,
        result=result,
        measurement=measurement,
        true_stress=true_stress,
        stiffness=stiffness,
        stiffness_note=stiffness_note,
        reflection=reflection,
        cubic=cubic,
        phase=phase,
    ).to_json()
