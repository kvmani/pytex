"""The vocabulary of a lattice-parameter fit: methods, extrapolation functions,
crystal-system constraints and the quadratic form in the reciprocal metric.

Private part of :mod:`pytex.diffraction.xrd_lattice_parameter`, which re-exports
its public names.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from pytex.core.lattice import Phase

LATTICE_PARAMETER_SCHEMA = "pytex.diffraction.lattice_parameter_result"


LatticeMethod = Literal["cohen", "average", "le_bail"]


ExtrapolationFunction = Literal[
    "nelson_riley",
    "bradley_jay",
    "cos_squared_over_sin",
    "cot_theta",
    "none",
]


SystematicTerm = Literal["zero", "displacement", "none"]


LATTICE_METHODS: tuple[LatticeMethod, ...] = ("cohen", "average", "le_bail")


EXTRAPOLATION_FUNCTIONS: tuple[ExtrapolationFunction, ...] = (
    "nelson_riley",
    "bradley_jay",
    "cos_squared_over_sin",
    "cot_theta",
    "none",
)


SYSTEMATIC_TERMS: tuple[SystematicTerm, ...] = ("zero", "displacement", "none")


_CITATION_CULLITY = (
    "Cullity & Stock, Elements of X-Ray Diffraction, 3rd ed., Prentice Hall (2001), Ch. 11."
)


_CITATION_NELSON_RILEY = (
    "Nelson & Riley, Proc. Phys. Soc. 57 (1945) 160, doi:10.1088/0959-5309/57/3/302."
)


_CITATION_COHEN = "Cohen, Rev. Sci. Instrum. 6 (1935) 68, doi:10.1063/1.1751937."


_CITATION_LE_BAIL = (
    "Le Bail, Duroy & Fourquet, Mater. Res. Bull. 23 (1988) 447, "
    "doi:10.1016/0025-5408(88)90019-0."
)


#: Free reciprocal-metric-tensor parameters per crystal system, as the names
#: that appear in a report and the 6-by-n matrix that expands them into the
#: six independent components ``(G*11, G*22, G*33, G*12, G*13, G*23)``.
#:
#: The hexagonal row is the one worth reading: ``a* = b*`` and ``gamma* = 60``
#: degrees, so ``G*12 = a* b* cos(gamma*) = G*11 / 2``, and the quadratic form
#: collapses to ``A (h^2 + h k + k^2) + C l^2`` -- the familiar hexagonal
#: expression, obtained here as a constraint rather than as a special case.
_SYSTEM_CONSTRAINTS: dict[str, tuple[tuple[str, ...], tuple[tuple[float, ...], ...]]] = {
    "cubic": (
        ("a*^2",),
        ((1.0,), (1.0,), (1.0,), (0.0,), (0.0,), (0.0,)),
    ),
    "tetragonal": (
        ("a*^2", "c*^2"),
        ((1.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
    ),
    "hexagonal": (
        ("a*^2", "c*^2"),
        ((1.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.5, 0.0), (0.0, 0.0), (0.0, 0.0)),
    ),
    "trigonal": (
        ("a*^2", "c*^2"),
        ((1.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.5, 0.0), (0.0, 0.0), (0.0, 0.0)),
    ),
    "orthorhombic": (
        ("a*^2", "b*^2", "c*^2"),
        (
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        ),
    ),
    "monoclinic": (
        ("a*^2", "b*^2", "c*^2", "a*c*cos(beta*)"),
        (
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
            (0.0, 0.0, 0.0, 0.0),
        ),
    ),
    "triclinic": (
        (
            "a*^2",
            "b*^2",
            "c*^2",
            "a*b*cos(gamma*)",
            "a*c*cos(beta*)",
            "b*c*cos(alpha*)",
        ),
        tuple(tuple(1.0 if row == column else 0.0 for column in range(6)) for row in range(6)),
    ),
}


def crystal_system_of(phase: Phase) -> str:
    """Return the crystal system that constrains a phase's cell.

    Purpose
    -------
    Decide how many cell parameters a determination may vary, from the phase's
    own symmetry rather than from a guess based on the numerical values of its
    cell edges.

    Method
    ------
    The point group derived from the phase's symmetry names the system
    directly. A cell whose edges happen to be equal is *not* cubic unless its
    symmetry says so, and determining it as though it were would impose a
    constraint the crystal does not obey.

    Parameters
    ----------
    phase
        The phase whose system is wanted.

    Returns
    -------
    str
        One of the seven crystal systems, lower case.

    Raises
    ------
    ValueError
        If the phase's symmetry does not resolve to a supported system.
    """

    system = str(phase.symmetry.to_point_group().crystal_system).strip().lower()
    if system not in _SYSTEM_CONSTRAINTS:
        raise ValueError(
            f"Crystal system '{system}' has no cell parameterization here. Supported systems: "
            + ", ".join(sorted(_SYSTEM_CONSTRAINTS))
            + "."
        )
    return system


def _constraint_matrix(system: str) -> tuple[tuple[str, ...], np.ndarray]:
    names, rows = _SYSTEM_CONSTRAINTS[system]
    return names, np.asarray(rows, dtype=np.float64)


def _quadratic_rows(indices: np.ndarray) -> np.ndarray:
    """Return the ``[h^2, k^2, l^2, 2hk, 2hl, 2kl]`` rows of a set of indices.

    This is ``h^T G* h`` written as a dot product with the six independent
    components of ``G*``, which is what makes the whole determination linear.
    """

    h = indices[:, 0]
    k = indices[:, 1]
    l_index = indices[:, 2]
    return np.column_stack(
        [
            h * h,
            k * k,
            l_index * l_index,
            2.0 * h * k,
            2.0 * h * l_index,
            2.0 * k * l_index,
        ]
    ).astype(np.float64)


def _reciprocal_tensor(components: np.ndarray) -> np.ndarray:
    """Assemble a symmetric ``G*`` from its six independent components."""

    g11, g22, g33, g12, g13, g23 = (float(value) for value in components)
    return np.array(
        [[g11, g12, g13], [g12, g22, g23], [g13, g23, g33]], dtype=np.float64
    )


def _cell_from_reciprocal_tensor(components: np.ndarray) -> tuple[float, ...]:
    """Return ``(a, b, c, alpha, beta, gamma)`` from the six ``G*`` components.

    The direct metric tensor is the inverse of the reciprocal one, and the
    direct cell reads straight off it: ``a = sqrt(G11)`` and
    ``cos(alpha) = G23 / (b c)``. Going through the tensor rather than through
    per-system algebra means one inversion serves every crystal system.
    """

    reciprocal = _reciprocal_tensor(components)
    determinant = float(np.linalg.det(reciprocal))
    if not np.isfinite(determinant) or determinant <= 0.0:
        raise ValueError(
            "The determined reciprocal metric tensor is not positive definite, so it does not "
            "describe a real cell. The indexing, the tolerance, or the angular range is at fault."
        )
    direct = np.linalg.inv(reciprocal)
    lengths = np.sqrt(np.diag(direct))
    if np.any(~np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise ValueError("The determined cell has a non-positive edge length.")
    cos_alpha = direct[1, 2] / (lengths[1] * lengths[2])
    cos_beta = direct[0, 2] / (lengths[0] * lengths[2])
    cos_gamma = direct[0, 1] / (lengths[0] * lengths[1])
    angles = np.rad2deg(np.arccos(np.clip([cos_alpha, cos_beta, cos_gamma], -1.0, 1.0)))
    return (
        float(lengths[0]),
        float(lengths[1]),
        float(lengths[2]),
        float(angles[0]),
        float(angles[1]),
        float(angles[2]),
    )


def extrapolation_values(
    two_theta_deg: Any, *, function: ExtrapolationFunction = "nelson_riley"
) -> np.ndarray:
    """Return the extrapolation function ``f(theta)`` at each angle.

    Purpose
    -------
    Supply the abscissa of the classical ``a`` versus ``f(theta)`` plot, and --
    multiplied by ``sin^2(theta)`` -- the drift column of the least-squares
    determination. Having one implementation serve both is what makes the
    graphical and algebraic treatments provably the same method.

    Method
    ------
    Every function below tends to zero as ``theta`` tends to 90 degrees, which
    is the whole point: at back-reflection the geometric aberrations vanish, so
    extrapolating there removes them.

    * ``"nelson_riley"``:
      ``f = (cos^2(theta) / sin(theta) + cos^2(theta) / theta) / 2``, with
      ``theta`` in radians. The standard choice, empirically linear over a wide
      range because it approximates the sum of the absorption and displacement
      aberrations.
    * ``"bradley_jay"``: ``f = cos^2(theta)``. Simpler, and adequate when only
      high-angle reflections are used. Multiplied by ``sin^2(theta)`` it gives
      Cohen's classical ``sin^2(2 theta) / 4`` drift column.
    * ``"cos_squared_over_sin"``: ``f = cos^2(theta) / sin(theta)``. This is
      the exact form for specimen displacement on a Bragg-Brentano
      diffractometer, and is the right choice when displacement is known to
      dominate.
    * ``"cot_theta"``: ``f = cot(theta)``. The exact form for a **detector
      zero** error, which is worth deriving because a constant angular offset
      looks at first as though it could not be extrapolated away at all. A
      constant ``Delta(2 theta) = z`` gives
      ``Delta(sin^2 theta) = sin(theta) cos(theta) z``, and
      ``sin(theta) cos(theta) = sin^2(theta) cot(theta)``, so the drift column
      is ``sin^2(theta) cot(theta)`` and the extrapolation function is
      ``cot(theta)`` -- which does vanish at 90 degrees. The fitted ``D`` is
      then the zero error itself, in radians.
    * ``"none"``: ``f = 0``. No systematic correction, which is worth running
      to see how much the correction was worth.

    Parameters
    ----------
    two_theta_deg
        Angles in degrees.
    function
        One of :data:`EXTRAPOLATION_FUNCTIONS`.

    Returns
    -------
    np.ndarray
        ``f(theta)``, dimensionless, same shape as the input.

    Raises
    ------
    ValueError
        If the function is unknown, or an angle is at 0 or 180 degrees where
        the ``1 / sin`` forms diverge.
    """

    if function not in EXTRAPOLATION_FUNCTIONS:
        raise ValueError(f"extrapolation_values requires function in {EXTRAPOLATION_FUNCTIONS}.")
    angles = np.asarray(two_theta_deg, dtype=np.float64)
    theta = np.deg2rad(0.5 * angles)
    if function == "none":
        return np.zeros_like(theta)
    if function == "bradley_jay":
        return np.square(np.cos(theta))
    if np.any(np.sin(theta) < 1.0e-9) or np.any(theta < 1.0e-9):
        raise ValueError(
            "The Nelson-Riley and cos^2/sin extrapolation functions diverge at 2*theta = 0; "
            "restrict the angular range."
        )
    if function == "cos_squared_over_sin":
        return np.square(np.cos(theta)) / np.sin(theta)
    if function == "cot_theta":
        return np.cos(theta) / np.sin(theta)
    return 0.5 * (
        np.square(np.cos(theta)) / np.sin(theta) + np.square(np.cos(theta)) / theta
    )
