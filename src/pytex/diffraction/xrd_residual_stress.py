"""Residual stress from lattice strain: the sin-squared-psi method.

This module answers one question: given the position of one reflection
measured at several specimen tilts ``psi`` and azimuths ``phi``, and the
stress-free spacing ``d0`` of that reflection, what is the stress in the
irradiated surface layer, and how well is it known?

Why this needs its own module
-----------------------------
A symmetric theta-2theta scan measures the spacing of planes parallel to the
surface only. A stress lying *in* the surface is visible there only through the
Poisson contraction, which is small and inseparable from a composition or
temperature change of ``d0``. Tilting the specimen brings planes inclined to the
surface into the diffracting condition, and it is the *change* of their spacing
with inclination that measures the stress. The spacing is the strain gauge; the
tilt is what orients it.

The measured strain
-------------------
The scattering vector at azimuth ``phi`` (measured in the surface from the
specimen axis ``S1``) and tilt ``psi`` (from the surface normal ``S3``) is the
specimen-frame unit vector

``m = (cos(phi) sin(psi), sin(phi) sin(psi), cos(psi))``

and a reflection whose planes are normal to ``m`` measures the normal strain

``epsilon_phi_psi = (d_phi_psi - d0) / d0 = m . epsilon . m``.

For a quasi-isotropic (untextured) aggregate the strain seen by the grains that
diffract is linear in the macroscopic stress through two *diffraction elastic
constants* of the reflection, ``S1(hkl)`` and ``1/2 S2(hkl)``:

``epsilon_phi_psi = 1/2 S2 m . sigma . m + S1 tr(sigma)``

which, written out, is the fundamental equation of X-ray stress analysis:

``epsilon_phi_psi = 1/2 S2 [(sigma_phi - sigma_33) sin^2(psi) + tau_phi sin(2 psi)]
                   + 1/2 S2 sigma_33 + S1 (sigma_11 + sigma_22 + sigma_33)``

with ``sigma_phi = sigma_11 cos^2(phi) + sigma_12 sin(2 phi) + sigma_22 sin^2(phi)``
and ``tau_phi = sigma_13 cos(phi) + sigma_23 sin(phi)``. For an isotropic
material ``1/2 S2 = (1 + nu)/E`` and ``S1 = -nu/E``.

Three consequences are the whole method:

- Under plane stress (``sigma_i3 = 0``) ``d`` is **linear in sin^2(psi)**, and the
  slope is ``d0 1/2 S2 sigma_phi``. The stress is read from a slope, so a
  small error in ``d0`` scales it by ``1 + delta d0/d0`` and nothing more -- the
  reason the method works on real materials whose ``d0`` is not known to
  better than a part in ``10^4``.
- A shear stress ``tau_phi`` adds a term **odd in psi**: ``d`` against
  ``sin^2(psi)`` splits into two branches for ``psi > 0`` and ``psi < 0``
  (psi-splitting). Measuring both signs of ``psi`` exposes it; averaging the
  branches removes it.
- Three azimuths not related by 180 degrees determine the three in-plane
  components, because ``sigma_phi`` is a quadratic form in ``(cos(phi), sin(phi))``.

What the module offers
----------------------
:class:`DiffractionElasticConstants`
    ``S1`` and ``1/2 S2`` from ``(E, nu)``, or from single-crystal stiffness
    under the Reuss, Voigt, Neerfeld-Hill or Kroener grain-interaction model,
    for any crystal system, by averaging the grain response about the plane
    normal.
:func:`locate_stress_peak`
    One peak position per tilt, by a pseudo-Voigt doublet fit (default), a
    parabola through the peak top, or a centroid, with an optional
    Lorentz-polarization-absorption correction, and a standard uncertainty.
:func:`fit_sin2psi_lines`
    The classical picture: ``d`` against ``sin^2(psi)`` per azimuth, with slope,
    psi-splitting term, a curvature test and ``sigma_phi``.
:func:`determine_residual_stress`
    All tilts and azimuths in one weighted linear least-squares for the stress
    tensor (biaxial, biaxial with shear, or triaxial), with a full uncertainty
    budget: profile-fit statistics, scatter, ``d0``, the elastic constants, and
    a Monte Carlo cross-check of the linear propagation.
:func:`simulate_sin2psi_measurement`
    A measurement with a *known* stress, for learning, method development and
    the tests.

Standard uncertainty is written ``u(x)`` throughout, following the GUM, because
``sigma`` is the stress.

What is deliberately not here
-----------------------------
Stress gradients (the ``tau``-method and the scattering-vector method),
textured materials (the crystallite-group and ``f_ij``-stress-factor methods)
and grain-interaction models beyond Kroener (Vook-Witt, Eshelby-Kroener for
non-spherical grains). Each shows up in the diagnostics of this module as
curvature or oscillation of ``d`` against ``sin^2(psi)``, and the report says so;
none is silently fitted around.

References
----------
Macherauch, E. & Mueller, P., *Z. angew. Phys.* **13** (1961) 305-312 -- the
sin^2(psi) method in its standard form.

Noyan, I. C. & Cohen, J. B., *Residual Stress: Measurement by Diffraction and
Interpretation*, Springer (1987), doi:10.1007/978-1-4613-9570-6.

Hauk, V. (ed.), *Structural and Residual Stress Analysis by Nondestructive
Methods*, Elsevier (1997), doi:10.1016/B978-0-444-82476-9.X5000-2.

Doelle, H., *J. Appl. Crystallogr.* **12** (1979) 489-501,
doi:10.1107/S0021889879013169 -- psi-splitting and the triaxial evaluation.

Welzel, U., Ligot, J., Lamparter, P., Vermeulen, A. C. & Mittemeijer, E. J.,
*J. Appl. Crystallogr.* **38** (2005) 1-29, doi:10.1107/S0021889804029516 --
diffraction elastic constants and grain-interaction models.

Kroener, E., *Z. Physik* **151** (1958) 504-518, doi:10.1007/BF01337948 --
the self-consistent grain-interaction model.

Reuss, A., *Z. angew. Math. Mech.* **9** (1929) 49-58,
doi:10.1002/zamm.19290090104.

Hill, R., *Proc. Phys. Soc. A* **65** (1952) 349-354,
doi:10.1088/0370-1298/65/5/307.

Eshelby, J. D., *Proc. R. Soc. Lond. A* **241** (1957) 376-396,
doi:10.1098/rspa.1957.0133 -- the constraint tensor of a spherical inclusion.

Fitzpatrick, M. E. et al., *Determination of Residual Stresses by X-ray
Diffraction*, NPL Measurement Good Practice Guide No. 52, issue 2 (2005).

SAE HS-784, *Residual Stress Measurement by X-Ray Diffraction* (2003) -- the
Lorentz-polarization-absorption correction and peak-location practice.

JCGM 100:2008, *Evaluation of measurement data -- Guide to the expression of
uncertainty in measurement* -- the uncertainty budget.

The implementation lives in private part modules: ``_residual_stress_geometry``,
``_residual_stress_elasticity``, ``_residual_stress_peaks``,
``_residual_stress_regression``, ``_residual_stress_tensor`` and
``_residual_stress_pipeline``. Every public name is importable from here.
"""

from __future__ import annotations

from pytex.diffraction._residual_stress_elasticity import (
    DiffractionElasticConstants,
    kroener_shear_modulus_cubic,
    single_crystal_stiffness,
)
from pytex.diffraction._residual_stress_geometry import (
    DEC_MODELS,
    PEAK_LOCATION_METHODS,
    RESIDUAL_STRESS_SCHEMA,
    SINGLE_CRYSTAL_STIFFNESS_GPA,
    STRESS_COMPONENTS,
    STRESS_STATES,
    TILT_GEOMETRIES,
    DecModel,
    PeakLocationMethod,
    StressState,
    TiltGeometry,
    measurement_direction,
    strain_design_matrix,
)
from pytex.diffraction._residual_stress_peaks import (
    Sin2PsiMeasurement,
    StressPeak,
    StressScan,
    locate_stress_peak,
    lpa_factor,
)
from pytex.diffraction._residual_stress_pipeline import (
    parse_stress_peak_positions,
    parse_stress_scans,
    residual_stress_pipeline,
    simulate_sin2psi_measurement,
)
from pytex.diffraction._residual_stress_regression import Sin2PsiRegression, fit_sin2psi_lines
from pytex.diffraction._residual_stress_tensor import (
    ResidualStressResult,
    StressTensorFit,
    determine_residual_stress,
    indices_of_orientations,
)

__all__ = [
    "DEC_MODELS",
    "PEAK_LOCATION_METHODS",
    "RESIDUAL_STRESS_SCHEMA",
    "SINGLE_CRYSTAL_STIFFNESS_GPA",
    "STRESS_COMPONENTS",
    "STRESS_STATES",
    "TILT_GEOMETRIES",
    "DecModel",
    "DiffractionElasticConstants",
    "PeakLocationMethod",
    "ResidualStressResult",
    "Sin2PsiMeasurement",
    "Sin2PsiRegression",
    "StressPeak",
    "StressScan",
    "StressState",
    "StressTensorFit",
    "TiltGeometry",
    "determine_residual_stress",
    "fit_sin2psi_lines",
    "indices_of_orientations",
    "kroener_shear_modulus_cubic",
    "locate_stress_peak",
    "lpa_factor",
    "measurement_direction",
    "parse_stress_peak_positions",
    "parse_stress_scans",
    "residual_stress_pipeline",
    "simulate_sin2psi_measurement",
    "single_crystal_stiffness",
    "strain_design_matrix",
]
