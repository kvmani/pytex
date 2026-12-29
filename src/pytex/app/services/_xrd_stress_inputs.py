# ruff: noqa: RUF001
"""Citations, labels, measurement geometry and elastic constants for the sin²ψ analysis.

Private part of :mod:`pytex.app.services.xrd_stress`, which imports it.
"""

from __future__ import annotations

import math
from typing import Any, cast

import numpy as np

from pytex.app.errors import InvalidInputError
from pytex.app.results import (
    Column,
)
from pytex.core.symbols import symbol_text
from pytex.diffraction.xrd_residual_stress import (
    SINGLE_CRYSTAL_STIFFNESS_GPA,
    DiffractionElasticConstants,
    indices_of_orientations,
    single_crystal_stiffness,
)
from pytex.properties.tensors import StiffnessTensor

_CITATION_MACHERAUCH = "Macherauch & Müller, Z. angew. Phys. 13 (1961) 305."


_CITATION_NOYAN_COHEN = (
    "Noyan & Cohen, Residual Stress: Measurement by Diffraction and Interpretation, "
    "Springer (1987), doi:10.1007/978-1-4613-9570-6."
)


_CITATION_HAUK = (
    "Hauk (ed.), Structural and Residual Stress Analysis by Nondestructive Methods, "
    "Elsevier (1997), doi:10.1016/B978-0-444-82476-9.X5000-2."
)


_CITATION_DOELLE = "Dölle, J. Appl. Cryst. 12 (1979) 489, doi:10.1107/S0021889879013169."


_CITATION_WELZEL = (
    "Welzel, Ligot, Lamparter, Vermeulen & Mittemeijer, J. Appl. Cryst. 38 (2005) 1, "
    "doi:10.1107/S0021889804029516."
)


_CITATION_KROENER = "Kröner, Z. Physik 151 (1958) 504, doi:10.1007/BF01337948."


_CITATION_NPL = (
    "Fitzpatrick et al., Determination of Residual Stresses by X-ray Diffraction, "
    "NPL Measurement Good Practice Guide No. 52, issue 2 (2005)."
)


_CITATION_GUM = (
    "JCGM 100:2008, Evaluation of measurement data — Guide to the expression of "
    "uncertainty in measurement."
)


_CITATION_SIMMONS = (
    "Simmons & Wang, Single Crystal Elastic Constants and Calculated Aggregate Properties, "
    "MIT Press (1971)."
)


#: The built-in phases whose single-crystal stiffness is tabulated.
_STIFFNESS_OF_PHASE = {key: key for key in SINGLE_CRYSTAL_STIFFNESS_GPA}


_MATERIAL_LABELS = {
    "fe_bcc": "Ferrite (bcc Fe)",
    "ni_fcc": "Nickel",
    "al_fcc": "Aluminium",
    "cu_fcc": "Copper",
    "w_bcc": "Tungsten",
    "ti_hcp": "α-Titanium",
}


_MODEL_LABELS = {
    "kroener": "Kröner (self-consistent)",
    "reuss": "Reuss (uniform stress)",
    "voigt": "Voigt (uniform strain)",
    "hill": "Neerfeld–Hill (Reuss–Voigt mean)",
    "isotropic": "Isotropic (E, ν)",
    "user": "Entered directly (S₁, ½S₂)",
}


_STATE_LABELS = {
    "biaxial": "Biaxial (σ11, σ22, σ12)",
    "biaxial_shear": "Biaxial with out-of-plane shear (+ σ13, σ23)",
    "triaxial": "Triaxial (all six components)",
}


_METHOD_LABELS = {
    "pseudo_voigt": "Pseudo-Voigt profile fit (Kα1 + Kα2)",
    "parabola": "Parabola through the peak top",
    "centroid": "Centroid above half maximum",
    "given": "Supplied peak positions",
}


_DEMO_PHIS = "0, 45, 90"


_DEMO_PSIS = "-45, -37.8, -30, -21.1, 0, 21.1, 30, 37.8, 45"


def _psi() -> str:
    return symbol_text("stress_tilt")


def _phi() -> str:
    return symbol_text("stress_azimuth")


def _orientation_pairs(text: Any, *, field: str = "excluded_points") -> list[tuple[float, float]]:
    """Read ``φ ψ; φ ψ`` pairs; commas may separate the two angles of a pair."""

    pairs: list[tuple[float, float]] = []
    for chunk in str(text or "").replace("\n", ";").split(";"):
        fields = chunk.replace(",", " ").split()
        if not fields:
            continue
        if len(fields) != 2:
            raise InvalidInputError(
                f"{chunk.strip()!r} is not a φ ψ pair.",
                field=field,
                hint="Two angles in degrees per measurement, pairs separated by semicolons.",
            )
        try:
            pairs.append((float(fields[0]), float(fields[1])))
        except ValueError as error:
            raise InvalidInputError(f"{chunk.strip()!r} is not a φ ψ pair.", field=field) from error
    return pairs


def _excluded_indices(items: Any, pairs: list[tuple[float, float]]) -> tuple[int, ...]:
    if not pairs:
        return ()
    try:
        return indices_of_orientations(items, pairs, tolerance_deg=0.01)
    except ValueError as error:
        raise InvalidInputError(
            str(error),
            field="excluded_points",
            hint="Each pair must name a measured azimuth and tilt; remove the pair or fix it.",
        ) from error


def _angles(text: Any, *, field: str) -> list[float]:
    values: list[float] = []
    for item in str(text).replace(";", ",").replace(" ", ",").split(","):
        if not item.strip():
            continue
        try:
            values.append(float(item))
        except ValueError as error:
            raise InvalidInputError(
                f"{item!r} is not an angle.", field=field, hint="Degrees, comma separated."
            ) from error
    if not values:
        raise InvalidInputError("No angles were given.", field=field)
    return values


def _demonstration_stress(request: dict[str, Any]) -> np.ndarray:
    s11 = float(request["true_sigma_11_mpa"])
    s22 = float(request["true_sigma_22_mpa"])
    s12 = float(request["true_sigma_12_mpa"])
    s13 = float(request["true_sigma_13_mpa"])
    s23 = float(request["true_sigma_23_mpa"])
    return np.array([[s11, s12, s13], [s12, s22, s23], [s13, s23, 0.0]])


def _elastic_constants(
    request: dict[str, Any],
    spec: Any,
    phase: Any,
    reflection: tuple[int, int, int],
    label: str,
) -> tuple[DiffractionElasticConstants, StiffnessTensor | None, str]:
    model = str(request["dec_model"])
    relative = float(request["dec_uncertainty_percent"]) / 100.0
    if model == "isotropic":
        dec = DiffractionElasticConstants.isotropic(
            float(request["youngs_modulus_gpa"]),
            float(request["poisson_ratio"]),
            hkl=reflection,
            relative_standard_uncertainty=relative,
        )
        return dec, None, "isotropic constants; no single-crystal stiffness used"
    if model == "user":
        try:
            dec = DiffractionElasticConstants(
                s1_per_tpa=float(request["s1_per_tpa"]),
                half_s2_per_tpa=float(request["half_s2_per_tpa"]),
                model="user",
                hkl=reflection,
                source="entered directly",
                relative_standard_uncertainty=relative,
            )
        except ValueError as error:
            raise InvalidInputError(str(error), field="s1_per_tpa") from error
        return dec, None, "constants entered directly"
    source = str(request["stiffness_source"])
    if source == "custom":
        if spec.crystal_system != "cubic":
            raise InvalidInputError(
                "Cubic single-crystal constants cannot describe this non-cubic phase.",
                field="stiffness_source",
                hint="Choose a tabulated material of the same symmetry, or the isotropic model.",
            )
        stiffness = StiffnessTensor.cubic(
            float(request["c11_gpa"]), float(request["c12_gpa"]), float(request["c44_gpa"])
        )
        note = (
            f"cubic constants entered: C11 = {float(request['c11_gpa']):g}, "
            f"C12 = {float(request['c12_gpa']):g}, C44 = {float(request['c44_gpa']):g} GPa"
        )
    else:
        key = source
        if source == "auto":
            builtin = (request.get("phase") or {}).get("builtin")
            key = _STIFFNESS_OF_PHASE.get(str(builtin), "")
            if not key:
                raise InvalidInputError(
                    f"No single-crystal stiffness is tabulated for {spec.name}.",
                    field="stiffness_source",
                    hint=(
                        "Choose a tabulated material, enter cubic constants, or use the "
                        "isotropic model with E and ν."
                    ),
                )
        stiffness = single_crystal_stiffness(key)
        system, constants = SINGLE_CRYSTAL_STIFFNESS_GPA[key]
        names = ("C11", "C12", "C44") if system == "cubic" else ("C11", "C12", "C13", "C33", "C44")
        note = (
            f"{_MATERIAL_LABELS[key]}: "
            + ", ".join(f"{name} = {value:g}" for name, value in zip(names, constants, strict=True))
            + " GPa"
        )
    dec = DiffractionElasticConstants.for_reflection(
        phase,
        reflection,
        stiffness,
        model=cast(Any, model),
        source=note,
        relative_standard_uncertainty=relative,
    )
    return dec, stiffness, note


# ---------------------------------------------------------------------------
# The result
# ---------------------------------------------------------------------------

_POINT_COLUMNS = (
    Column("phi_deg", "φ", units="°", numeric=True, digits=1, help_text="Azimuth from S1."),
    Column("psi_deg", "ψ", units="°", numeric=True, digits=2, help_text="Tilt from S3."),
    Column("sin2psi", "sin²ψ", numeric=True, digits=4),
    Column(
        "two_theta_deg", "2θ", units="°", numeric=True, digits=4, help_text="Located Kα1 position."
    ),
    Column("two_theta_uncertainty_mdeg", "u(2θ)", units="m°", numeric=True, digits=2),
    Column("d_angstrom", "d", units="Å", numeric=True, digits=6),
    Column("d_uncertainty_angstrom", "u(d)", units="Å", numeric=True, digits=6),
    Column(
        "strain_micro",
        "ε",
        units="10⁻⁶",
        numeric=True,
        digits=1,
        help_text="(d − d₀)/d₀ in microstrain.",
    ),
    Column("strain_uncertainty_micro", "u(ε)", units="10⁻⁶", numeric=True, digits=1),
    Column("fitted_strain_micro", "ε from the tensor", units="10⁻⁶", numeric=True, digits=1),
    Column("used", "Used", help_text="Whether the measurement entered the fits."),
    Column(
        "normalized_residual",
        "Residual / u",
        numeric=True,
        digits=2,
        help_text="(ε − ε from the tensor)/u(ε); within ±2 for about 95 % of rows.",
    ),
)


_SCAN_COLUMNS = (
    Column("phi_deg", "φ", units="°", numeric=True, digits=1),
    Column("psi_deg", "ψ", units="°", numeric=True, digits=2),
    Column("sin2psi", "sin²ψ", numeric=True, digits=4),
    Column("points", "Points", numeric=True, digits=0),
    Column("two_theta_min_deg", "2θ from", units="°", numeric=True, digits=2),
    Column("two_theta_max_deg", "2θ to", units="°", numeric=True, digits=2),
    Column("maximum_counts", "Maximum counts", numeric=True, digits=0),
)


_PEAK_COLUMNS = (
    Column("phi_deg", "φ", units="°", numeric=True, digits=1),
    Column("psi_deg", "ψ", units="°", numeric=True, digits=2),
    Column("two_theta_deg", "2θ", units="°", numeric=True, digits=4),
    Column("two_theta_uncertainty_mdeg", "u(2θ)", units="m°", numeric=True, digits=2),
    Column("fwhm_deg", "FWHM", units="°", numeric=True, digits=3),
    Column("height", "Height", numeric=True, digits=0),
    Column("reduced_chi_squared", "Peak-fit χ²ν", numeric=True, digits=2),
    Column("status", "Status"),
)


_LINE_COLUMNS = (
    Column("phi_deg", "φ", units="°", numeric=True, digits=1),
    Column("tilts", "Tilts", numeric=True, digits=0),
    Column("intercept_angstrom", "d at sin²ψ = 0", units="Å", numeric=True, digits=6),
    Column(
        "slope_mangstrom",
        "Slope",
        units="mÅ",
        numeric=True,
        digits=4,
        help_text="d(d)/d(sin²ψ) = d₀·½S₂·σφ.",
    ),
    Column("slope_uncertainty_mangstrom", "u(slope)", units="mÅ", numeric=True, digits=4),
    Column("sigma_phi_mpa", "σφ", units="MPa", numeric=True, digits=1),
    Column("sigma_phi_uncertainty_mpa", "u(σφ)", units="MPa", numeric=True, digits=1),
    Column(
        "tau_phi_mpa",
        "τφ",
        units="MPa",
        numeric=True,
        digits=1,
        help_text="From the ψ-splitting term; empty without tilts of both signs.",
    ),
    Column("tau_phi_uncertainty_mpa", "u(τφ)", units="MPa", numeric=True, digits=1),
    Column(
        "curvature_t",
        "Curvature / u",
        numeric=True,
        digits=2,
        help_text="The sin⁴ψ coefficient in units of its uncertainty; beyond ±3 is curved.",
    ),
    Column("reduced_chi_squared", "Line χ²ν", numeric=True, digits=2),
    Column("r_squared", "R²", numeric=True, digits=5),
)


_EXCLUDED_COLUMNS = (
    Column("phi_deg", "φ", units="°", numeric=True, digits=1),
    Column("psi_deg", "ψ", units="°", numeric=True, digits=2),
    Column("two_theta_deg", "2θ", units="°", numeric=True, digits=4),
    Column("normalized_residual", "Deleted residual / u", numeric=True, digits=2),
    Column("state", "State"),
)


_TENSOR_COLUMNS = (
    Column("component", "Component"),
    Column("value_mpa", "Value", units="MPa", numeric=True, digits=1),
    Column("combined_mpa", "u combined", units="MPa", numeric=True, digits=1),
    Column("statistical_mpa", "u statistical", units="MPa", numeric=True, digits=1),
    Column("d0_mpa", "u from d₀", units="MPa", numeric=True, digits=1),
    Column("dec_mpa", "u from S₁, ½S₂", units="MPa", numeric=True, digits=1),
    Column("monte_carlo_mpa", "u Monte Carlo", units="MPa", numeric=True, digits=1),
    Column(
        "true_mpa",
        "Generated with",
        units="MPa",
        numeric=True,
        digits=1,
        help_text="The demonstration's known stress; empty for measured data.",
    ),
)


def _number(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None
