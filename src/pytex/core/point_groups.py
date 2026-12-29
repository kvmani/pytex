"""Full crystallographic point-group model for all 32 point groups.

Point groups are expressed in the crystal Cartesian frame with the principal
axis along +Z and the secondary axis along +X (hexagonal setting for trigonal
and hexagonal groups). Operators include improper operations (mirrors,
inversion, rotoinversions) as orthogonal matrices with determinant -1, unlike
`SymmetrySpec`, which carries only the proper rotation subgroup used for
orientation reduction.

Axis-placement rule: every group is oriented so that its proper rotations
coincide operator-for-operator with the canonical proper point group of its
rotation subgroup (secondary 2-fold axes along +X). For -6m2 this corresponds
to the -62m axis setting; both symbols are accepted.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np
from numpy.typing import ArrayLike

from pytex.core._arrays import as_float_array, freeze_array, normalize_vector

_OPERATOR_TOLERANCE = 1e-8

_CRYSTAL_SYSTEMS = (
    "triclinic",
    "monoclinic",
    "orthorhombic",
    "tetragonal",
    "trigonal",
    "hexagonal",
    "cubic",
)


def _rotation(axis: ArrayLike, angle_deg: float) -> np.ndarray:
    unit_axis = normalize_vector(axis)
    angle_rad = np.deg2rad(angle_deg)
    x, y, z = unit_axis
    c = float(np.cos(angle_rad))
    s = float(np.sin(angle_rad))
    one_minus_c = 1.0 - c
    return np.array(
        [
            [c + x * x * one_minus_c, x * y * one_minus_c - z * s, x * z * one_minus_c + y * s],
            [y * x * one_minus_c + z * s, c + y * y * one_minus_c, y * z * one_minus_c - x * s],
            [z * x * one_minus_c - y * s, z * y * one_minus_c + x * s, c + z * z * one_minus_c],
        ],
        dtype=np.float64,
    )


def _mirror(normal: ArrayLike) -> np.ndarray:
    unit_normal = normalize_vector(normal)
    return np.eye(3, dtype=np.float64) - 2.0 * np.outer(unit_normal, unit_normal)


def _rotoinversion(axis: ArrayLike, angle_deg: float) -> np.ndarray:
    return -_rotation(axis, angle_deg)


_INVERSION = -np.eye(3, dtype=np.float64)

_X = (1.0, 0.0, 0.0)
_Y = (0.0, 1.0, 0.0)
_Z = (0.0, 0.0, 1.0)
_DIAGONAL_111 = (1.0, 1.0, 1.0)


def _is_orthogonal_operator(matrix: np.ndarray) -> bool:
    if matrix.shape != (3, 3):
        return False
    if not np.allclose(matrix.T @ matrix, np.eye(3), atol=_OPERATOR_TOLERANCE):
        return False
    determinant = float(np.linalg.det(matrix))
    return bool(np.isclose(abs(determinant), 1.0, atol=_OPERATOR_TOLERANCE))


def _matrix_key(matrix: np.ndarray) -> tuple[float, ...]:
    rounded = np.round(matrix, decimals=8) + 0.0
    return tuple(float(value) for value in rounded.ravel())


def _group_from_orthogonal_generators(generators: tuple[np.ndarray, ...]) -> np.ndarray:
    identity = np.eye(3, dtype=np.float64)
    known: dict[tuple[float, ...], np.ndarray] = {_matrix_key(identity): identity}
    frontier = [identity]
    while frontier:
        current = frontier.pop()
        for generator in generators:
            for candidate in (current @ generator, generator @ current):
                if not _is_orthogonal_operator(candidate):
                    raise ValueError(
                        "Point-group generators produced a non-orthogonal operator."
                    )
                key = _matrix_key(candidate)
                if key not in known:
                    known[key] = candidate
                    frontier.append(candidate)
    stacked = np.stack(list(known.values()), axis=0)
    return freeze_array(np.ascontiguousarray(stacked))


@dataclass(frozen=True)
class _PointGroupDefinition:
    hermann_mauguin: str
    schoenflies: str
    crystal_system: str
    laue_class: str
    proper_subgroup: str
    order: int
    generators: tuple[np.ndarray, ...]


def _definitions() -> dict[str, _PointGroupDefinition]:
    def define(
        hermann_mauguin: str,
        schoenflies: str,
        crystal_system: str,
        laue_class: str,
        proper_subgroup: str,
        order: int,
        generators: tuple[np.ndarray, ...],
    ) -> _PointGroupDefinition:
        return _PointGroupDefinition(
            hermann_mauguin=hermann_mauguin,
            schoenflies=schoenflies,
            crystal_system=crystal_system,
            laue_class=laue_class,
            proper_subgroup=proper_subgroup,
            order=order,
            generators=generators,
        )

    return {
        "1": define("1", "C1", "triclinic", "-1", "1", 1, ()),
        "-1": define("-1", "Ci", "triclinic", "-1", "1", 2, (_INVERSION,)),
        "2": define("2", "C2", "monoclinic", "2/m", "2", 2, (_rotation(_Z, 180.0),)),
        "m": define("m", "Cs", "monoclinic", "2/m", "1", 2, (_mirror(_Z),)),
        "2/m": define(
            "2/m", "C2h", "monoclinic", "2/m", "2", 4, (_rotation(_Z, 180.0), _INVERSION)
        ),
        "222": define(
            "222",
            "D2",
            "orthorhombic",
            "mmm",
            "222",
            4,
            (_rotation(_X, 180.0), _rotation(_Y, 180.0)),
        ),
        "mm2": define(
            "mm2", "C2v", "orthorhombic", "mmm", "2", 4, (_mirror(_X), _mirror(_Y))
        ),
        "mmm": define(
            "mmm",
            "D2h",
            "orthorhombic",
            "mmm",
            "222",
            8,
            (_rotation(_X, 180.0), _rotation(_Y, 180.0), _INVERSION),
        ),
        "4": define("4", "C4", "tetragonal", "4/m", "4", 4, (_rotation(_Z, 90.0),)),
        "-4": define("-4", "S4", "tetragonal", "4/m", "2", 4, (_rotoinversion(_Z, 90.0),)),
        "4/m": define(
            "4/m", "C4h", "tetragonal", "4/m", "4", 8, (_rotation(_Z, 90.0), _INVERSION)
        ),
        "422": define(
            "422",
            "D4",
            "tetragonal",
            "4/mmm",
            "422",
            8,
            (_rotation(_Z, 90.0), _rotation(_X, 180.0)),
        ),
        "4mm": define(
            "4mm", "C4v", "tetragonal", "4/mmm", "4", 8, (_rotation(_Z, 90.0), _mirror(_X))
        ),
        "-42m": define(
            "-42m",
            "D2d",
            "tetragonal",
            "4/mmm",
            "222",
            8,
            (_rotoinversion(_Z, 90.0), _rotation(_X, 180.0)),
        ),
        "4/mmm": define(
            "4/mmm",
            "D4h",
            "tetragonal",
            "4/mmm",
            "422",
            16,
            (_rotation(_Z, 90.0), _rotation(_X, 180.0), _INVERSION),
        ),
        "3": define("3", "C3", "trigonal", "-3", "3", 3, (_rotation(_Z, 120.0),)),
        "-3": define("-3", "C3i", "trigonal", "-3", "3", 6, (_rotation(_Z, 120.0), _INVERSION)),
        "32": define(
            "32",
            "D3",
            "trigonal",
            "-3m",
            "32",
            6,
            (_rotation(_Z, 120.0), _rotation(_X, 180.0)),
        ),
        "3m": define(
            "3m", "C3v", "trigonal", "-3m", "3", 6, (_rotation(_Z, 120.0), _mirror(_X))
        ),
        "-3m": define(
            "-3m",
            "D3d",
            "trigonal",
            "-3m",
            "32",
            12,
            (_rotation(_Z, 120.0), _rotation(_X, 180.0), _INVERSION),
        ),
        "6": define("6", "C6", "hexagonal", "6/m", "6", 6, (_rotation(_Z, 60.0),)),
        "-6": define("-6", "C3h", "hexagonal", "6/m", "3", 6, (_rotoinversion(_Z, 60.0),)),
        "6/m": define(
            "6/m", "C6h", "hexagonal", "6/m", "6", 12, (_rotation(_Z, 60.0), _INVERSION)
        ),
        "622": define(
            "622",
            "D6",
            "hexagonal",
            "6/mmm",
            "622",
            12,
            (_rotation(_Z, 60.0), _rotation(_X, 180.0)),
        ),
        "6mm": define(
            "6mm", "C6v", "hexagonal", "6/mmm", "6", 12, (_rotation(_Z, 60.0), _mirror(_X))
        ),
        "-6m2": define(
            "-6m2",
            "D3h",
            "hexagonal",
            "6/mmm",
            "32",
            12,
            # The base orientation: two-folds along the a-axes, which is the
            # -62m setting. The symbol -6m2 itself (International Tables:
            # mirrors normal to the a-axes, two-folds along <1-10>) is this
            # turned by 90 degrees, see _SETTING_VARIANTS.
            (_rotoinversion(_Z, 60.0), _rotation(_X, 180.0)),
        ),
        "6/mmm": define(
            "6/mmm",
            "D6h",
            "hexagonal",
            "6/mmm",
            "622",
            24,
            (_rotation(_Z, 60.0), _rotation(_X, 180.0), _INVERSION),
        ),
        "23": define(
            "23",
            "T",
            "cubic",
            "m-3",
            "23",
            12,
            (_rotation(_X, 180.0), _rotation(_DIAGONAL_111, 120.0)),
        ),
        "m-3": define(
            "m-3",
            "Th",
            "cubic",
            "m-3",
            "23",
            24,
            (_rotation(_X, 180.0), _rotation(_DIAGONAL_111, 120.0), _INVERSION),
        ),
        "432": define(
            "432",
            "O",
            "cubic",
            "m-3m",
            "432",
            24,
            (_rotation(_Z, 90.0), _rotation(_DIAGONAL_111, 120.0)),
        ),
        "-43m": define(
            "-43m",
            "Td",
            "cubic",
            "m-3m",
            "23",
            24,
            (_rotoinversion(_Z, 90.0), _rotation(_DIAGONAL_111, 120.0)),
        ),
        "m-3m": define(
            "m-3m",
            "Oh",
            "cubic",
            "m-3m",
            "432",
            48,
            (_rotation(_Z, 90.0), _rotation(_DIAGONAL_111, 120.0), _INVERSION),
        ),
    }


@cache
def _definition_table() -> dict[str, _PointGroupDefinition]:
    return _definitions()


@cache
def _symbol_aliases() -> dict[str, str]:
    aliases: dict[str, str] = {}
    for symbol, definition in _definition_table().items():
        aliases[symbol.lower()] = symbol
        aliases[definition.schoenflies.lower()] = symbol
    aliases["m3"] = "m-3"
    aliases["m3m"] = "m-3m"
    aliases["43m"] = "-43m"
    aliases["s6"] = "-3"
    aliases["3/m"] = "-6"
    for variant, (canonical, _) in _SETTING_VARIANTS.items():
        aliases[variant.lower()] = canonical
    aliases["62m"] = "-6m2"
    return aliases


# Hermann-Mauguin symbols that name a particular orientation (setting) of one of
# the 32 groups, with the canonical group and the proper rotation Q that carries
# the base orientation of its generators onto the named one: operators of the
# variant are Q S Q^T for the base operators S, in the crystal Cartesian frame
# (a along x, b in the x-y plane). Every symbol not listed is its own base. The
# base of -6m2 has its two-folds along the a-axes, which is the -62m setting,
# because the proper subgroup 32 is generated that way; the symbol -6m2 itself
# is turned by 90 degrees from it. The bare monoclinic symbols "2", "m", "2/m" keep the
# unique axis along z (c unique); "121" etc. place it along b (y), "211" etc.
# along a (x). "-4m2", "312", "31m", "-31m" and "-62m" are the settings whose
# secondary symmetry elements are turned about the principal axis relative to
# "-42m", "321", "3m1", "-3m1" and "-6m2" (International Tables Vol. A, Table
# 10.1.2.2; the settings spglib reports for space groups 115-120, 149, 151,
# 153, 157, 159, 162, 163, 187-190).
_UNIQUE_Y = _rotation(_X, -90.0)
_UNIQUE_X = _rotation(_Y, 90.0)
_TURN_45 = _rotation(_Z, 45.0)
_TURN_90 = _rotation(_Z, 90.0)
_IDENTITY = np.eye(3, dtype=np.float64)
_SETTING_VARIANTS: dict[str, tuple[str, np.ndarray]] = {
    "112": ("2", _IDENTITY),
    "121": ("2", _UNIQUE_Y),
    "211": ("2", _UNIQUE_X),
    "11m": ("m", _IDENTITY),
    "1m1": ("m", _UNIQUE_Y),
    "m11": ("m", _UNIQUE_X),
    "112/m": ("2/m", _IDENTITY),
    "12/m1": ("2/m", _UNIQUE_Y),
    "2/m11": ("2/m", _UNIQUE_X),
    "m2m": ("mm2", _UNIQUE_Y),
    "2mm": ("mm2", _UNIQUE_X),
    "-4m2": ("-42m", _TURN_45),
    "321": ("32", _IDENTITY),
    "312": ("32", _TURN_90),
    "3m1": ("3m", _IDENTITY),
    "31m": ("3m", _TURN_90),
    "-3m1": ("-3m", _IDENTITY),
    "-31m": ("-3m", _TURN_90),
    "-6m2": ("-6m2", _TURN_90),
    "-62m": ("-6m2", _IDENTITY),
}
for _matrix in (_UNIQUE_Y, _UNIQUE_X, _TURN_45, _TURN_90, _IDENTITY):
    _matrix.setflags(write=False)


def base_point_group_operators(symbol: str) -> np.ndarray:
    """All operators of a group in the base orientation of its generators.

    The orientation every setting rotation of :func:`point_group_setting` is
    measured from; it differs from the named setting only for ``-6m2``.
    """

    return _operators_for_symbol(normalize_point_group_symbol(symbol))


def point_group_setting(symbol: str) -> tuple[str, np.ndarray]:
    """The canonical point group a symbol names, and the rotation to its setting.

    Purpose
    -------
    A Hermann-Mauguin symbol such as ``"-4m2"`` or ``"12/m1"`` names one of the
    32 point groups *and* the orientation of its symmetry elements relative to
    the crystal axes. This resolves the symbol into the canonical group
    (``"-42m"``, ``"2/m"``) and the proper rotation ``Q`` that turns the
    base orientation of the group's generators into the named one, so the
    operators of the named group are ``Q S Q^T`` for the base operators ``S``
    of :func:`base_point_group_operators`. The base is the named setting for
    every canonical symbol except ``-6m2``, whose base is ``-62m``.

    Parameters
    ----------
    symbol : str
        Any accepted point-group symbol.

    Returns
    -------
    tuple of (str, numpy.ndarray)
        The canonical Hermann-Mauguin symbol and the ``(3, 3)`` setting
        rotation, the identity for a symbol that names the base setting.
    """

    canonical = normalize_point_group_symbol(symbol)
    variant = _SETTING_VARIANTS.get(symbol.replace(" ", "").lower())
    if variant is None:
        return canonical, _IDENTITY
    return canonical, variant[1]


_MONOCLINIC_UNIQUE_AXIS_SYMBOLS = {
    "2": {"a": "211", "b": "121"},
    "m": {"a": "m11", "b": "1m1"},
    "2/m": {"a": "2/m11", "b": "12/m1"},
}


def point_group_for_cell(
    symbol: str, alpha_deg: float, beta_deg: float, gamma_deg: float, *, tolerance_deg: float = 1e-3
) -> str:
    """The setting symbol a bare monoclinic symbol takes for a given cell.

    Purpose
    -------
    The monoclinic two-fold (or mirror normal) lies along the one cell edge
    perpendicular to the other two, so the cell angles fix the setting that a
    bare ``"2"``, ``"m"`` or ``"2/m"`` leaves open: ``beta != 90`` puts it along
    ``b`` (``"12/m1"``), ``alpha != 90`` along ``a`` (``"2/m11"``). A cell with
    ``gamma != 90`` or with all three angles right keeps the bare symbol, whose
    unique axis is ``c``. Any other symbol, or a setting symbol, is returned
    unchanged. Readers whose phase records state only the Laue class and the
    cell (Oxford ``.ctf``) need this; without it the two-fold of a b-unique
    cell would be placed along ``c``, where it is not a symmetry of the
    lattice.
    """

    bare = symbol.replace(" ", "").lower()
    options = _MONOCLINIC_UNIQUE_AXIS_SYMBOLS.get(bare)
    if options is None:
        return symbol
    right = [
        abs(float(angle) - 90.0) <= tolerance_deg for angle in (alpha_deg, beta_deg, gamma_deg)
    ]
    if right == [True, False, True]:
        return options["b"]
    if right == [False, True, True]:
        return options["a"]
    return symbol


def point_group_setting_symbols(symbol: str) -> tuple[str, ...]:
    """Every setting symbol of the canonical group, the canonical one first."""

    canonical = normalize_point_group_symbol(symbol)
    variants = [
        name
        for name, (base, _) in _SETTING_VARIANTS.items()
        if base == canonical and name != canonical
    ]
    return (canonical, *variants)


def normalize_point_group_symbol(symbol: str) -> str:
    """The canonical Hermann-Mauguin symbol of any accepted point-group name.

    Spaces and letter case are ignored, Schoenflies names (``"Oh"``, ``"D6h"``)
    and setting symbols (``"-4m2"``, ``"12/m1"``) are accepted, and the canonical
    symbol of the group is returned (``"m-3m"``, ``"6/mmm"``, ``"-42m"``,
    ``"2/m"``). The setting itself is read with :func:`point_group_setting`.

    Raises
    ------
    ValueError
        For an unknown symbol; the message lists the supported ones.
    """

    normalized = symbol.replace(" ", "").lower()
    resolved = _symbol_aliases().get(normalized)
    if resolved is None:
        supported = ", ".join(sorted(_definition_table()))
        raise ValueError(
            f"Unsupported point-group symbol '{symbol}'. Supported Hermann-Mauguin "
            f"symbols: {supported} (Schoenflies names are also accepted)."
        )
    return resolved


def all_point_group_symbols() -> tuple[str, ...]:
    """The canonical symbols of the 32 crystallographic point groups.

    In the order of International Tables Vol. A, Table 10.1.2.2: triclinic,
    monoclinic, orthorhombic, tetragonal, trigonal, hexagonal, cubic.
    """

    return tuple(_definition_table())


def proper_subgroup_symbol_for(symbol: str) -> str:
    """The rotation subgroup of a point group, by its canonical symbol.

    The group of proper operations, which acts on orientations: ``"m-3m"`` gives
    ``"432"``, ``"-3m"`` gives ``"32"``, ``"mm2"`` gives ``"2"``.
    """

    return _definition_table()[normalize_point_group_symbol(symbol)].proper_subgroup


def laue_class_symbol_for(symbol: str) -> str:
    """The Laue class of a point group: the group with an inversion centre added.

    Diffraction intensities (Friedel's law) and pole figures have the Laue
    symmetry: ``"-43m"`` gives ``"m-3m"``, ``"6mm"`` gives ``"6/mmm"``.
    """

    return _definition_table()[normalize_point_group_symbol(symbol)].laue_class


def laue_class_symbols() -> tuple[str, ...]:
    """The 11 Laue classes, each once, in International Tables order."""
    return tuple(dict.fromkeys(entry.laue_class for entry in _definition_table().values()))


@cache
def _operators_for_symbol(symbol: str) -> np.ndarray:
    definition = _definition_table()[symbol]
    operators = _group_from_orthogonal_generators(definition.generators)
    if operators.shape[0] != definition.order:
        raise ValueError(
            f"Point group '{symbol}' generated {operators.shape[0]} operators, "
            f"expected {definition.order}."
        )
    return operators


def _canonical_direction_sign(vector: np.ndarray) -> np.ndarray:
    for component in vector:
        if not np.isclose(component, 0.0, atol=_OPERATOR_TOLERANCE):
            return vector if component > 0.0 else -vector
    return vector


@dataclass(frozen=True, slots=True)
class PointGroup:
    """One of the 32 crystallographic point groups, with all its operators.

    Purpose
    -------
    The full symmetry description, including improper operators — mirrors,
    inversion, rotoinversions — which act on directions and on the crystal
    structure but not on orientations. For orientation algebra use
    :class:`~pytex.core.symmetry.SymmetrySpec`, which carries the rotation
    subgroup.

    Provides the Laue class (what diffraction can determine), the proper
    subgroup, mirror-plane normals, and direction orbits.

    Attributes
    ----------
    hermann_mauguin : str
        Normalized Hermann-Mauguin symbol.
    schoenflies : str
        Schoenflies symbol.
    crystal_system : str
    operators : np.ndarray
        ``(order, 3, 3)`` matrices, proper and improper together.
    """

    hermann_mauguin: str
    schoenflies: str
    crystal_system: str
    operators: np.ndarray

    def __post_init__(self) -> None:
        operators = as_float_array(self.operators, shape=(None, 3, 3))
        for operator in operators:
            if not _is_orthogonal_operator(np.asarray(operator)):
                raise ValueError(
                    "All point-group operators must be orthogonal with determinant +1 or -1."
                )
        if self.crystal_system not in _CRYSTAL_SYSTEMS:
            supported = ", ".join(_CRYSTAL_SYSTEMS)
            raise ValueError(
                f"Unsupported crystal system '{self.crystal_system}'. "
                f"Supported systems: {supported}."
            )
        object.__setattr__(self, "operators", operators)

    @classmethod
    def from_symbol(cls, symbol: str) -> PointGroup:
        """Build a point group from its Hermann-Mauguin symbol.

        Accepts the usual spellings (``"m-3m"``, ``"6/mmm"``, ``"432"``) and
        normalizes them, so equivalent notations resolve to the same group.
        Raises for a symbol that is not one of the 32 crystallographic point
        groups. A setting symbol (``"-4m2"``, ``"12/m1"``, ``"312"``, see
        :func:`point_group_setting`) gives the operators in that setting, under
        the canonical Hermann-Mauguin name.
        """

        canonical, setting = point_group_setting(symbol)
        definition = _definition_table()[canonical]
        operators = _operators_for_symbol(canonical)
        if not np.allclose(setting, np.eye(3), atol=1e-12):
            operators = np.einsum("ij,njk,lk->nil", setting, operators, setting)
        return cls(
            hermann_mauguin=definition.hermann_mauguin,
            schoenflies=definition.schoenflies,
            crystal_system=definition.crystal_system,
            operators=operators,
        )

    @property
    def order(self) -> int:
        """Total number of symmetry operators, proper and improper.

        48 for ``m-3m``, 24 for ``432``. Note that this counts *all* operators,
        whereas :attr:`~pytex.core.symmetry.SymmetrySpec.order` counts only the
        rotations used for orientation algebra.
        """

        return int(self.operators.shape[0])

    @property
    def determinants(self) -> np.ndarray:
        """Determinant of every operator: ``+1`` proper, ``-1`` improper.

        Read-only. The discriminator behind :attr:`rotations` and
        :attr:`improper_operators`.
        """

        return freeze_array(np.ascontiguousarray(np.linalg.det(self.operators)))

    @property
    def rotations(self) -> np.ndarray:
        """The proper (determinant ``+1``) operators of the group.

        These are the operators that act on orientations. Read-only.
        """

        proper = self.operators[self.determinants > 0.0]
        return freeze_array(np.ascontiguousarray(proper))

    @property
    def improper_operators(self) -> np.ndarray:
        """The improper (determinant ``-1``) operators: inversion, mirrors,
        rotoinversions.

        They act on directions and on the crystal structure, but not on
        orientations. Read-only.
        """

        improper = self.operators[self.determinants < 0.0]
        return freeze_array(np.ascontiguousarray(improper))

    @property
    def is_proper(self) -> bool:
        """Whether the group consists of rotations only.

        True for the 11 proper (enantiomorphic) point groups.
        """

        return bool(np.all(self.determinants > 0.0))

    @property
    def is_centrosymmetric(self) -> bool:
        """Whether the group contains the inversion operator.

        Centrosymmetric crystals cannot be piezoelectric or show
        second-harmonic generation, and their structure factors are real for a
        suitable origin choice.
        """

        return bool(
            any(
                np.allclose(operator, _INVERSION, atol=_OPERATOR_TOLERANCE)
                for operator in self.operators
            )
        )

    @property
    def is_laue(self) -> bool:
        """Whether this group is already one of the 11 Laue classes.
        """

        return self.hermann_mauguin == self.laue_class_symbol

    @property
    def laue_class_symbol(self) -> str:
        """Hermann-Mauguin symbol of this group's Laue class.

        The Laue class is the group with inversion added — the symmetry a
        kinematic diffraction experiment can determine, because Friedel's law
        makes ``+g`` and ``-g`` indistinguishable in intensity.
        """

        return _definition_table()[self.hermann_mauguin].laue_class

    @property
    def proper_subgroup_symbol(self) -> str:
        """Hermann-Mauguin symbol of the rotation subgroup of this group.
        """

        return _definition_table()[self.hermann_mauguin].proper_subgroup

    def laue_class(self) -> PointGroup:
        """This group's Laue class, as a full :class:`PointGroup`.

        Built from this group's own operators with inversion added, so it is in
        the same setting.
        """

        laue = _definition_table()[self.laue_class_symbol]
        operators = np.asarray(self.operators)
        has_inversion = np.all(
            np.isclose(operators, _INVERSION, atol=_OPERATOR_TOLERANCE), axis=(1, 2)
        )
        if not np.any(has_inversion):
            operators = np.concatenate([operators, -operators], axis=0)
        return PointGroup(
            hermann_mauguin=laue.hermann_mauguin,
            schoenflies=laue.schoenflies,
            crystal_system=laue.crystal_system,
            operators=operators,
        )

    def proper_subgroup(self) -> PointGroup:
        """The rotation subgroup of this group, as a full :class:`PointGroup`.

        The group whose operators act on orientations; see :attr:`rotations`.
        It is this group's own rotations, so it is in the same setting.
        """

        proper = _definition_table()[self.proper_subgroup_symbol]
        return PointGroup(
            hermann_mauguin=proper.hermann_mauguin,
            schoenflies=proper.schoenflies,
            crystal_system=proper.crystal_system,
            operators=self.rotations,
        )

    def mirror_normals(self) -> np.ndarray:
        """Unit normals of the mirror planes in this group.

        Purpose
        -------
        Mirror planes are the visible edges of a fundamental sector and the
        natural annotation on a stereographic projection of symmetry elements.

        Method
        ------
        A mirror is the improper operator of trace ``+1``; its normal is the
        eigenvector of eigenvalue ``-1``. Normals are sign-canonicalized and
        deduplicated, so each physical mirror appears once. An empty array is
        returned for a group with no mirrors.
        """

        normals: dict[tuple[float, ...], np.ndarray] = {}
        for operator in self.improper_operators:
            if not np.isclose(float(np.trace(operator)), 1.0, atol=_OPERATOR_TOLERANCE):
                continue
            eigenvalues, eigenvectors = np.linalg.eigh(operator)
            normal = _canonical_direction_sign(
                normalize_vector(eigenvectors[:, int(np.argmin(eigenvalues))])
            )
            normals[tuple(np.round(normal, decimals=8))] = normal
        if not normals:
            return freeze_array(np.zeros((0, 3), dtype=np.float64))
        stacked = np.stack(list(normals.values()), axis=0)
        return freeze_array(np.ascontiguousarray(stacked))

    def equivalent_directions(self, vector: ArrayLike, *, antipodal: bool = False) -> np.ndarray:
        """The distinct symmetry-equivalent unit directions of one vector.

        Uses the *full* operator set, including improper operators — the right
        choice for directions and plane normals, which do transform under
        mirrors and inversion. For orientations use the rotation subgroup
        instead.

        Parameters
        ----------
        vector : ArrayLike
            A single direction; normalized internally.
        antipodal : bool
            Also include the negated directions.

        Returns
        -------
        np.ndarray
            ``(m, 3)`` unit directions with duplicates removed, read-only.
        """

        unit = normalize_vector(vector)
        candidates = np.einsum("oij,j->oi", self.operators, unit, optimize=True)
        if antipodal:
            candidates = np.concatenate([candidates, -candidates], axis=0)
        unique: dict[tuple[float, ...], np.ndarray] = {}
        for candidate in candidates:
            unique[tuple(np.round(candidate, decimals=8))] = candidate
        stacked = np.stack(list(unique.values()), axis=0)
        return freeze_array(np.ascontiguousarray(stacked))

    def to_symmetry_spec(self, **kwargs: object) -> object:
        """The orientation-algebra view of this group.

        Produces a :class:`~pytex.core.symmetry.SymmetrySpec` carrying the
        rotation operators. Keyword arguments — ``reference_frame``,
        ``specimen_symmetry``, ``provenance`` — are forwarded to
        :meth:`~pytex.core.symmetry.SymmetrySpec.from_point_group`.
        """

        from pytex.core.symmetry import SymmetrySpec

        return SymmetrySpec.from_point_group(self.hermann_mauguin, **kwargs)  # type: ignore[arg-type]
