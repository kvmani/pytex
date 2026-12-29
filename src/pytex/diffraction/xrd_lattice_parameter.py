"""Precise lattice-parameter *determination* from a measured powder pattern.

This module answers one question: given a diffractogram of a phase whose
structure is known, what is its unit cell, and how well is it known? It is not
a structure refinement. Nothing here varies an atomic coordinate, a thermal
parameter, or a site occupancy; the structure is held fixed and only the cell
and the instrument's own errors are determined. That restriction is the point,
because it is what stops texture and an imperfect structural model from leaking
into the answer.

Why this needs its own module
-----------------------------
The obvious approach -- compute ``a`` from each reflection and average -- is
worth understanding precisely because it fails, and it fails for a reason no
amount of extra data repairs. Differentiating Bragg's law gives

``Delta d / d = -cot(theta) Delta theta``

so a fixed angular error produces a *theta-dependent* error in the spacing. The
errors that dominate a laboratory scan are systematic, not random: a detector
zero offset, a specimen a few tens of micrometres off the diffractometer axis,
a beam that penetrates before it diffracts. Averaging over reflections divides
the random scatter by ``sqrt(N)`` and leaves the systematic part untouched. The
result is a lattice parameter good to about one part in ``10^3`` -- roughly two
orders of magnitude short of what stress and thermal-expansion work needs.

The methods offered here
------------------------
``"average"``
    The naive per-reflection mean, offered deliberately so the comparison
    against the others can be made on the reader's own data in one click. It
    exists only for cubic cells, and *that* is instructive too: outside the
    cubic system a "lattice parameter per reflection" is not defined at all,
    because one reflection cannot determine two cell parameters.

``"cohen"`` (default)
    Weighted linear least squares in ``sin^2(theta)``, with a systematic-error
    coefficient refined alongside the cell. This is Cullity's Chapter 11
    treatment generalized: because

    ``sin^2(theta) = (lambda^2 / 4) h^T G* h``

    is *linear* in the components of the reciprocal metric tensor ``G*``, one
    code path covers cubic through triclinic with no starting guess, no local
    minima, and an analytic covariance matrix that yields real standard
    uncertainties on every cell parameter.

``"le_bail"``
    Whole-pattern decomposition. Every measured point contributes, reflection
    intensities are *extracted* rather than modelled, and overlapped
    reflections -- the normal situation in a hexagonal pattern -- are handled
    properly. Because the intensities are free, neither texture nor a wrong
    atomic basis can bias the cell.

The systematic-error term
-------------------------
The key identity that unifies the classical graphical extrapolations with the
least-squares treatment: if a systematic aberration produces a fractional
spacing error ``Delta d / d = -K f(theta)`` for some extrapolation function
``f``, then since ``Delta(sin^2 theta) / sin^2(theta) = -2 Delta d / d``,

``sin^2(theta)_observed = (lambda^2 / 4) h^T G* h + D sin^2(theta) f(theta)``

with ``D = 2 K``. So *whatever function you would plot ``a`` against in the
classical method is the same function that appears, multiplied by
``sin^2(theta)``, as a design column here.* Taking ``f = cos^2(theta)``
reproduces Cohen's classical ``sin^2(2 theta)`` drift column exactly, since
``sin^2(theta) cos^2(theta) = sin^2(2 theta) / 4``. Because every offered
``f`` vanishes at ``theta = 90`` degrees, the fitted cell is the extrapolated
one.

Each aberration has its *own* matching ``f``, and choosing the right one is not
a detail: on a synthetic pattern the matched function removes a displacement to
one part in ``10^7`` while a merely reasonable one leaves ten times more.

=========================  ===========================  =====================
Aberration                 ``Delta(2 theta)``           Matching ``f(theta)``
=========================  ===========================  =====================
Detector zero              ``z``                        ``cot(theta)``
Specimen displacement      ``-2 s cos(theta) / R``      ``cos^2(theta)/sin(theta)``
Absorption and both above  --                           Nelson-Riley
Camera absorption          --                           ``cos^2(theta)``
=========================  ===========================  =====================

One drift term removes one aberration. A pattern carrying both a zero error and
a specimen displacement cannot be fully corrected by any single ``f``, which is
exactly why precise work calibrates the zero against a standard first and
refines only the displacement afterwards.

What is deliberately not here
-----------------------------
Refining the detector zero and the specimen displacement *together* from a
single specimen scan. They are separable in principle -- one is constant and
the other goes as ``cos(theta)`` -- and badly correlated in practice over the
angular range of one pattern. Zero belongs to a calibrated instrument
(:class:`~pytex.diffraction.xrd_instrument.InstrumentBroadening` carries one);
displacement belongs to the specimen.

Also not here: the sin-squared-psi analysis that residual-stress measurement
actually requires. A single symmetric scan determines the spacing along one
direction only. This module supplies the precise spacings that analysis
consumes; it does not compute a stress, and
:meth:`LatticeParameterResult.describe` says so.

References
----------
Cullity, B. D. & Stock, S. R., *Elements of X-Ray Diffraction*, 3rd ed.,
Prentice Hall (2001), Ch. 11 "Precise Parameter Measurements" -- the
extrapolation functions, Cohen's method, and the precision each reaches.

Nelson, J. B. & Riley, D. P., *Proc. Phys. Soc.* **57** (1945) 160-177,
doi:10.1088/0959-5309/57/3/302 -- the extrapolation function.

Bradley, A. J. & Jay, A. H., *Proc. Phys. Soc.* **44** (1932) 563-579,
doi:10.1088/0959-5309/44/5/305 -- the ``cos^2(theta)`` extrapolation.

Cohen, M. U., *Rev. Sci. Instrum.* **6** (1935) 68-74,
doi:10.1063/1.1751937 -- least squares with a drift term in place of a
graphical extrapolation.

Le Bail, A., Duroy, H. & Fourquet, J. L., *Mater. Res. Bull.* **23** (1988)
447-452, doi:10.1016/0025-5408(88)90019-0 -- whole-pattern intensity
extraction.

Pawley, G. S., *J. Appl. Crystallogr.* **14** (1981) 357-361,
doi:10.1107/S0021889881009618 -- the alternative whole-pattern method.

Wilson, A. J. C., *Mathematical Theory of X-ray Powder Diffractometry*, Philips
Technical Library (1963) -- the aberration forms the drift term absorbs.

The implementation lives in private part modules: ``_lattice_parameter_model``,
``_lattice_parameter_result``, ``_lattice_parameter_fit``,
``_lattice_parameter_le_bail`` and ``_lattice_parameter_pipeline``. Every public
name is importable from here.
"""

from __future__ import annotations

from pytex.diffraction._lattice_parameter_fit import (
    determine_lattice_parameters,
    nelson_riley_extrapolation,
)
from pytex.diffraction._lattice_parameter_le_bail import determine_lattice_parameters_le_bail
from pytex.diffraction._lattice_parameter_model import (
    EXTRAPOLATION_FUNCTIONS,
    LATTICE_METHODS,
    LATTICE_PARAMETER_SCHEMA,
    SYSTEMATIC_TERMS,
    ExtrapolationFunction,
    LatticeMethod,
    SystematicTerm,
    crystal_system_of,
    extrapolation_values,
)
from pytex.diffraction._lattice_parameter_pipeline import (
    determine_lattice_parameters_from_pattern,
    lattice_parameter_pipeline,
)
from pytex.diffraction._lattice_parameter_result import LatticeParameterResult

__all__ = [
    "EXTRAPOLATION_FUNCTIONS",
    "LATTICE_METHODS",
    "LATTICE_PARAMETER_SCHEMA",
    "SYSTEMATIC_TERMS",
    "ExtrapolationFunction",
    "LatticeMethod",
    "LatticeParameterResult",
    "SystematicTerm",
    "crystal_system_of",
    "determine_lattice_parameters",
    "determine_lattice_parameters_from_pattern",
    "determine_lattice_parameters_le_bail",
    "extrapolation_values",
    "lattice_parameter_pipeline",
    "nelson_riley_extrapolation",
]
