"""Composite orientation-relationship SAED pattern assembly.

Purpose: simulate the composite selected-area electron diffraction pattern
formed by a parent phase and any subset of the transformation variants of an
orientation relationship (OR), for an arbitrary parent zone axis. This is the
scientific core of OR verification in TEM practice: the composite pattern
shows which parent and child reflections coincide and how the variants
distribute in-plane.

Geometry conventions (pinned; see
``docs/roadmap/working_notes_composite_saed_program.md``):

- Variant rotations ``V_i`` re-express parent-crystal-frame Cartesian vectors
  in the child crystal frame (``TransformationVariant.map_parent_vector_to_child``).
- The shared detector basis ``(u, v, z)`` is anchored in the **parent**
  crystal frame; each child pattern is simulated with the rotated basis
  ``(V_i u, V_i v, V_i z)`` expressed in the child crystal frame, which is
  algebraically identical to pulling child reciprocal vectors back into the
  parent frame before projection. All phases therefore share one physically
  consistent detector.
- The child zone axis ``z_c = V_i z_p`` is in general irrational; the exact
  Cartesian direction drives the simulation, and the nearest rational
  ``[uvw]`` (with its angular deviation) is reported for labeling.
- Parent and child spot intensities are each normalized to a maximum of 1
  per sub-pattern; kinematic cross-phase intensity ratios are not defined at
  this level of theory and are a rendering choice.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from pytex.core._arrays import as_float_array, as_int_array
from pytex.core.hexagonal import (
    direction_uvw_to_uvtw,
    is_hexagonal_phase,
    plane_hkl_to_hkil,
)
from pytex.core.lattice import (
    CrystalDirection,
    MillerIndex,
    ReciprocalLatticeVector,
    ZoneAxis,
    phases_semantically_match,
)
from pytex.core.notation import format_direction_indices, format_plane_indices
from pytex.core.provenance import ProvenanceRecord
from pytex.core.transformation import OrientationRelationship, TransformationVariant
from pytex.diffraction.kinematic import (
    KinematicSimulationConfig,
    SpotTable,
    simulate_zone_axis_spots,
    zone_basis_from_axis,
)
from pytex.diffraction.physics import ReflectionCondition, phase_centering_is_declared

# Zone-axis labels beyond index 6 are rarely meaningful in TEM practice; the
# nearest low-index zone with an honest deviation beats a closer high-index one.
_RATIONALIZE_DEFAULT_MAX_INDEX = 6


def _primitive_integer_triples(max_index: int) -> np.ndarray:
    axis = np.arange(-max_index, max_index + 1, dtype=np.int64)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    nonzero = grid[np.any(grid != 0, axis=1)]
    return np.asarray(nonzero[np.gcd.reduce(np.abs(nonzero), axis=1) == 1], dtype=np.int64)


def _reflection_label(hkl: np.ndarray, *, bravais: bool) -> str:
    indices = plane_hkl_to_hkil(hkl) if bravais else np.asarray(hkl, dtype=np.int64)
    return format_plane_indices(tuple(int(value) for value in indices), style="plain")


@dataclass(frozen=True, slots=True)
class RationalizedZoneAxis:
    """Nearest rational ``[uvw]`` to an exact (possibly irrational) zone axis.

    ``deviation_deg`` is the true angular distance between the exact zone
    direction and the Cartesian image of ``indices``; zero means the zone
    axis is exactly rational within the searched index bound. For hexagonal
    phases ``indices_bravais`` carries the equivalent four-index Miller-Bravais
    ``[u v t w]`` form (``t = -(u + v)``), and :meth:`label` prefers it.
    """

    indices: np.ndarray
    deviation_deg: float
    max_index: int
    indices_bravais: np.ndarray | None = None

    def __post_init__(self) -> None:
        indices = as_int_array(self.indices, shape=(3,))
        if not np.any(indices):
            raise ValueError("RationalizedZoneAxis.indices must not be the zero triplet.")
        if not np.isfinite(self.deviation_deg) or self.deviation_deg < 0.0:
            raise ValueError("RationalizedZoneAxis.deviation_deg must be finite and >= 0.")
        if int(self.max_index) != self.max_index or self.max_index < 1:
            raise ValueError("RationalizedZoneAxis.max_index must be a positive integer.")
        indices = np.ascontiguousarray(indices)
        indices.setflags(write=False)
        object.__setattr__(self, "indices", indices)
        if self.indices_bravais is not None:
            bravais = as_int_array(self.indices_bravais, shape=(4,))
            if int(bravais[0] + bravais[1] + bravais[2]) != 0:
                raise ValueError("RationalizedZoneAxis.indices_bravais must satisfy U + V + T = 0.")
            bravais = np.ascontiguousarray(bravais)
            bravais.setflags(write=False)
            object.__setattr__(self, "indices_bravais", bravais)

    def label(self) -> str:
        """The zone axis as plain text, ``"[110]"`` or four-index ``"[2 -1 -1 0]"``.

        Uses the Miller-Bravais indices when they were derived (hexagonal phases)
        and the three-index form otherwise; formatted by
        :func:`pytex.core.notation.format_direction_indices`.
        """

        indices = self.indices_bravais if self.indices_bravais is not None else self.indices
        return format_direction_indices(tuple(int(value) for value in indices), style="plain")


def rationalize_zone_axis(
    direction: CrystalDirection, *, max_index: int = _RATIONALIZE_DEFAULT_MAX_INDEX
) -> RationalizedZoneAxis:
    """Nearest primitive integer zone axis to an exact crystal direction.

    Purpose: label the (generally irrational) child zone axes produced by
    mapping a parent zone axis through an OR variant. Candidates are compared
    by the true angle between Cartesian images under the direct basis, so
    the reported deviation is meaningful for any lattice metric.

    Inputs: ``direction`` — the exact zone direction (direct-basis
    coordinates may be non-integer); ``max_index`` — inclusive bound on the
    searched integer components (primitive triples only).

    Output: :class:`RationalizedZoneAxis` with the best ``[uvw]`` and its
    angular deviation in degrees. Sign-sensitive: the triple pointing along
    the direction (not its antipode) wins. For hexagonal phases the result
    also carries the four-index Miller-Bravais form.
    """

    if int(max_index) != max_index or max_index < 1:
        raise ValueError("max_index must be a positive integer.")
    basis_matrix = direction.phase.lattice.direct_basis().matrix
    target = basis_matrix @ direction.coordinates
    magnitude = float(np.linalg.norm(target))
    if np.isclose(magnitude, 0.0):
        raise ValueError("Cannot rationalize a direction with vanishing Cartesian image.")
    target_unit = target / magnitude
    candidates = _primitive_integer_triples(int(max_index))
    images = candidates.astype(np.float64) @ basis_matrix.T
    units = images / np.linalg.norm(images, axis=1)[:, None]
    cosines = units @ target_unit
    best = int(np.argmax(cosines))
    sine = float(np.linalg.norm(np.cross(units[best], target_unit)))
    deviation_deg = float(np.degrees(np.arctan2(sine, cosines[best])))
    best_indices = candidates[best].copy()
    bravais = direction_uvw_to_uvtw(best_indices) if is_hexagonal_phase(direction.phase) else None
    return RationalizedZoneAxis(
        indices=best_indices,
        deviation_deg=deviation_deg,
        max_index=int(max_index),
        indices_bravais=bravais,
    )


@dataclass(frozen=True, slots=True)
class VariantZonePattern:
    """One OR variant's zone-axis pattern inside a composite simulation.

    ``zone_axis_child`` is the exact beam direction re-expressed in the
    child crystal frame (Cartesian-derived, generally irrational);
    ``nearest_zone_axis`` is its rational label. ``spots`` are simulated in
    the shared parent-anchored detector basis, so their ``detector_mm``
    coordinates overlay the parent pattern directly.
    """

    variant: TransformationVariant
    zone_axis_child: CrystalDirection
    nearest_zone_axis: RationalizedZoneAxis
    spots: SpotTable

    def __post_init__(self) -> None:
        child_phase = self.variant.orientation_relationship.child_phase
        if not phases_semantically_match(self.zone_axis_child.phase, child_phase):
            raise ValueError("VariantZonePattern.zone_axis_child must use the child phase.")
        if not phases_semantically_match(self.spots.phase, child_phase):
            raise ValueError("VariantZonePattern.spots must belong to the child phase.")

    @property
    def variant_index(self) -> int:
        """The number of the variant this pattern belongs to."""
        return self.variant.variant_index

    def label(self) -> str:
        """A short legend entry, ``"V3: [110]"``.

        The deviation from the rational zone axis is appended, in degrees, when it
        is 0.05 degrees or more: ``"V3: [110] (1.20 deg off)"``.
        """

        deviation = self.nearest_zone_axis.deviation_deg
        suffix = "" if deviation < 0.05 else f" ({deviation:.2f} deg off)"
        return f"V{self.variant_index}: {self.nearest_zone_axis.label()}{suffix}"


@dataclass(frozen=True, slots=True)
class CompositeSAEDPattern:
    """Composite parent + OR-variant zone-axis diffraction pattern.

    All sub-patterns share the parent-anchored detector basis
    ``zone_basis_parent`` (columns ``u``, ``v``, zone axis; parent crystal
    Cartesian frame), so every ``detector_mm`` array overlays one detector.

    The geometry is always expressed about a parent direction, but that
    direction need not be the *chosen* one. ``anchor_variant_index`` is ``None``
    for the usual case — the user picked a rational parent zone axis — and
    carries the variant index when the user instead picked a zone axis of that
    product variant, in which case ``parent_zone_axis`` is the generally
    irrational parent direction it corresponds to and
    ``nearest_parent_zone_axis`` reports the closest rational label. This
    mirrors how child zone axes are reported in the parent-anchored case, so
    neither crystal is privileged in the output.
    """

    relationship: OrientationRelationship
    parent_zone_axis: ZoneAxis | CrystalDirection
    parent_spots: SpotTable | None
    variant_patterns: tuple[VariantZonePattern, ...]
    zone_basis_parent: np.ndarray
    config: KinematicSimulationConfig
    child_config: KinematicSimulationConfig
    provenance: ProvenanceRecord | None = None
    anchor_variant_index: int | None = None
    nearest_parent_zone_axis: RationalizedZoneAxis | None = None

    def __post_init__(self) -> None:
        if not phases_semantically_match(
            self.parent_zone_axis.phase, self.relationship.parent_phase
        ):
            raise ValueError("CompositeSAEDPattern.parent_zone_axis must use the parent phase.")
        if self.anchor_variant_index is not None and self.anchor_variant_index <= 0:
            raise ValueError("anchor_variant_index must be a positive variant index.")
        basis = as_float_array(self.zone_basis_parent, shape=(3, 3))
        basis = np.ascontiguousarray(basis)
        basis.setflags(write=False)
        object.__setattr__(self, "zone_basis_parent", basis)
        object.__setattr__(self, "variant_patterns", tuple(self.variant_patterns))
        seen: set[int] = set()
        for pattern in self.variant_patterns:
            if pattern.variant_index in seen:
                raise ValueError(
                    "CompositeSAEDPattern variant indices must be unique; got repeated "
                    f"index {pattern.variant_index}."
                )
            seen.add(pattern.variant_index)

    @property
    def variant_indices(self) -> tuple[int, ...]:
        """The variant numbers in the composite, in pattern order."""
        return tuple(pattern.variant_index for pattern in self.variant_patterns)

    def parent_zone_axis_label(self) -> str:
        """The parent zone axis as a bracketed label, rational or not.

        A rational zone axis prints its integer indices. A parent direction
        recovered from a chosen *child* zone axis is generally irrational, so
        its decimal components are printed instead, followed by the nearest
        rational label and that label's angular deviation — the same honesty
        the child zone axes get in the parent-anchored case.
        """

        if isinstance(self.parent_zone_axis, ZoneAxis):
            return format_direction_indices(
                tuple(int(value) for value in self.parent_zone_axis.indices), style="plain"
            )
        components = (
            "[" + " ".join(f"{value:.3f}" for value in self.parent_zone_axis.coordinates) + "]"
        )
        if self.nearest_parent_zone_axis is None:
            return components
        return (
            f"{components} (nearest {self.nearest_parent_zone_axis.label()}, "
            f"{self.nearest_parent_zone_axis.deviation_deg:.3f} deg off)"
        )

    def anchor_description(self) -> str:
        """Which crystal's zone axis defined the shared detector geometry."""

        if self.anchor_variant_index is None:
            return f"parent '{self.relationship.parent_phase.name}'"
        return (
            f"variant {self.anchor_variant_index} of child '{self.relationship.child_phase.name}'"
        )

    def variant_pattern(self, variant_index: int) -> VariantZonePattern:
        """The zone pattern of one variant.

        Raises
        ------
        KeyError
            When the variant is not in this composite; the message lists the ones
            that are.
        """

        for pattern in self.variant_patterns:
            if pattern.variant_index == variant_index:
                return pattern
        raise KeyError(
            f"Variant index {variant_index} is not part of this composite; available: "
            f"{list(self.variant_indices)}."
        )

    def select_variants(self, variant_indices: tuple[int, ...] | list[int]) -> CompositeSAEDPattern:
        """New composite restricted to the requested variant indices (order kept)."""

        selected = tuple(self.variant_pattern(int(index)) for index in variant_indices)
        return replace(self, variant_patterns=selected)

    def iter_spot_tables(self) -> Iterator[tuple[str, SpotTable]]:
        """Yield ``(label, spots)`` pairs: parent first, then each variant."""

        if self.parent_spots is not None:
            yield (f"{self.relationship.parent_phase.name}", self.parent_spots)
        for pattern in self.variant_patterns:
            yield (
                f"{self.relationship.child_phase.name} V{pattern.variant_index}",
                pattern.spots,
            )

    def all_detector_coordinates(self) -> np.ndarray:
        """Stacked ``(N, 2)`` detector coordinates (mm) over every sub-pattern."""

        blocks = [table.detector_mm for _, table in self.iter_spot_tables() if len(table)]
        if not blocks:
            return np.zeros((0, 2), dtype=np.float64)
        return np.vstack(blocks)

    def spot_count(self) -> int:
        """Total number of spots over the parent and every variant pattern."""
        return sum(len(table) for _, table in self.iter_spot_tables())

    def centering_audit(self) -> tuple[tuple[str, str, bool], ...]:
        """Which lattice centering was applied to each phase, and whether it was declared.

        Purpose: exposes a failure mode that is otherwise silent. The centering
        comes from the first letter of a phase's space-group symbol, and a phase
        supplied without one is simulated as primitive — so a body-centred
        structure lacking that metadata keeps reflections its real symmetry
        forbids, with nothing in the pattern to show it.

        Output: one ``(phase_name, centering, declared)`` entry per phase, for
        the parent first and then the child. ``declared`` is ``False`` when the
        primitive default was assumed rather than read from the phase. When
        ``config.apply_centering_absences`` is off, no absences were applied at
        all and the entries describe what *would* have been used.
        """

        return tuple(
            (
                phase.name,
                ReflectionCondition.from_phase(phase).centering,
                phase_centering_is_declared(phase),
            )
            for phase in (self.relationship.parent_phase, self.relationship.child_phase)
        )

    def _centering_sentence(self) -> str:
        audit = self.centering_audit()
        if not self.config.apply_centering_absences:
            return (
                "Lattice-centering absences were NOT applied "
                "(config.apply_centering_absences is off), so the reflection list "
                "includes systematically absent reflections."
            )
        assumed_note = " (ASSUMED: the phase declares no space group)"
        applied = "; ".join(
            f"{name} {centering}{'' if declared else assumed_note}"
            for name, centering, declared in audit
        )
        warning = (
            ""
            if all(declared for _, _, declared in audit)
            else (
                " An assumed centering means any absence the real structure imposes was not "
                "applied, so forbidden reflections may be present; supply the phase's space "
                "group to remove them."
            )
        )
        return f"Lattice-centering absences applied per phase: {applied}.{warning}"

    def describe(self) -> str:
        """Convention-explicit prose summary of the composite pattern."""

        relationship = self.relationship
        parent_label = self.parent_zone_axis_label()
        parent_shape = _shape_factor_description(self.config)
        child_shape = _shape_factor_description(self.child_config)
        shape_part = (
            f" Parent intensity envelope: {parent_shape} Child intensity envelope: {child_shape}"
        )
        parent_part = (
            f"{len(self.parent_spots)} parent reflection(s) included"
            if self.parent_spots is not None
            else "parent reflections not included"
        )
        anchor_part = (
            ""
            if self.anchor_variant_index is None
            else (
                f" The detector geometry was anchored on the zone axis of "
                f"{self.anchor_description()}, and the parent direction above is the exact "
                "parent direction that corresponds to it."
            )
        )
        lines = [
            (
                f"Composite kinematic SAED pattern for orientation relationship "
                f"'{relationship.name}' (parent '{relationship.parent_phase.name}' -> "
                f"child '{relationship.child_phase.name}') viewed along parent zone axis "
                f"{parent_label}; {parent_part}; {len(self.variant_patterns)} variant "
                f"pattern(s).{anchor_part}"
            ),
            (
                "Conventions: the beam is antiparallel to the zone axis; variant rotations "
                "re-express parent-crystal Cartesian vectors in each child crystal frame; "
                "all sub-patterns share the parent-anchored detector basis, so detector "
                "coordinates overlay one detector. Reflections satisfy the excitation-error "
                f"criterion |s_g| <= {self.config.max_excitation_error_inv_angstrom:g} "
                "1/angstrom at "
                f"{self.config.beam_energy_kev:g} kV (camera constant "
                f"{self.config.camera_constant_mm_angstrom:g} mm*angstrom). Child zone axes "
                "are exact mapped directions; rational labels report their angular deviation. "
                "Each sub-pattern's intensities are max-normalized (kinematic cross-phase "
                f"ratios are undefined at this level of theory).{shape_part}"
            ),
            self._centering_sentence(),
        ]
        for pattern in self.variant_patterns:
            lines.append(
                f"Variant {pattern.variant_index}: child zone axis nearest "
                f"{pattern.nearest_zone_axis.label()} (deviation "
                f"{pattern.nearest_zone_axis.deviation_deg:.3f} deg), "
                f"{len(pattern.spots)} reflection(s)."
            )
        return " ".join(lines)


def _shape_factor_description(config: KinematicSimulationConfig) -> str:
    if config.foil_thickness_angstrom is not None:
        return f"sinc^2(t s_g) for t = {config.foil_thickness_angstrom:g} angstrom."
    if config.relrod_sigma_inv_angstrom is not None:
        return f"legacy Lorentzian with sigma_s = {config.relrod_sigma_inv_angstrom:g} 1/angstrom."
    return "none."


def simulate_composite_saed(
    relationship: OrientationRelationship,
    parent_zone_axis: ZoneAxis | CrystalDirection,
    *,
    variant_indices: tuple[int, ...] | list[int] | None = None,
    include_parent: bool = True,
    config: KinematicSimulationConfig | None = None,
    child_config: KinematicSimulationConfig | None = None,
    align_parent_g: MillerIndex | None = None,
    align_g_cartesian: np.ndarray | None = None,
    in_plane_rotation_deg: float = 0.0,
    rationalize_max_index: int = _RATIONALIZE_DEFAULT_MAX_INDEX,
    anchor_variant_index: int | None = None,
    provenance: ProvenanceRecord | None = None,
) -> CompositeSAEDPattern:
    """Simulate a composite parent + OR-variant SAED pattern.

    Purpose: the main entry point for OR composite diffraction. For each
    requested transformation variant the parent zone axis is mapped into the
    child crystal frame, the child pattern is simulated on the shared
    parent-anchored detector basis, and the child zone axis is rationalized
    for labeling.

    When to use: predicting or interpreting experimental SAED patterns of
    two-phase microstructures that obey an OR (martensite/austenite,
    precipitates, Burgers-related phases, ...), for any parent orientation
    or zone axis, with any subset of variants.

    Inputs: ``variant_indices`` — 1-based variant indices to include
    (``None`` = all variants from ``relationship.generate_variants()``);
    ``config`` — kinematic settings for the parent (defaults to
    :class:`KinematicSimulationConfig`); ``child_config`` — optional separate
    settings for children (defaults to ``config``); ``align_parent_g`` — a
    parent reflection whose in-plane component is placed along ``+u``;
    ``align_g_cartesian`` — the same alignment given directly as a parent
    crystal Cartesian reciprocal vector, for callers that hold one but no
    integer parent index (used by
    :func:`simulate_composite_saed_from_child_zone`);
    ``in_plane_rotation_deg`` — rotates the whole composite counterclockwise
    on the detector; ``rationalize_max_index`` — index bound for child
    zone-axis labels; ``anchor_variant_index`` — bookkeeping only, recording
    that this geometry was chosen from a child variant's zone axis rather than
    from the parent's.

    ``parent_zone_axis`` may be an irrational :class:`CrystalDirection` as well
    as a rational :class:`ZoneAxis`; an irrational one is labeled by its
    components plus its nearest rational zone, exactly as child zone axes are.

    Output: :class:`CompositeSAEDPattern` with parent and per-variant
    :class:`SpotTable` data in one shared detector frame.
    """

    if not phases_semantically_match(parent_zone_axis.phase, relationship.parent_phase):
        raise ValueError("parent_zone_axis.phase must match relationship.parent_phase.")
    parent_config = KinematicSimulationConfig() if config is None else config
    effective_child_config = parent_config if child_config is None else child_config

    if align_parent_g is not None and align_g_cartesian is not None:
        raise ValueError(
            "Pass at most one of align_parent_g and align_g_cartesian; they set the same "
            "in-plane reference."
        )
    align_cartesian: np.ndarray | None = None
    if align_parent_g is not None:
        if not phases_semantically_match(align_parent_g.phase, relationship.parent_phase):
            raise ValueError("align_parent_g.phase must match relationship.parent_phase.")
        align_cartesian = ReciprocalLatticeVector.from_miller_index(align_parent_g).cartesian_vector
    elif align_g_cartesian is not None:
        align_cartesian = as_float_array(align_g_cartesian, shape=(3,))

    zone_unit_parent = parent_zone_axis.unit_vector
    basis_parent = zone_basis_from_axis(
        zone_unit_parent,
        align_g_cartesian=align_cartesian,
        in_plane_rotation_deg=in_plane_rotation_deg,
    )
    nearest_parent = (
        None
        if isinstance(parent_zone_axis, ZoneAxis)
        else rationalize_zone_axis(parent_zone_axis, max_index=rationalize_max_index)
    )

    parent_spots: SpotTable | None = None
    if include_parent:
        parent_spots = simulate_zone_axis_spots(
            relationship.parent_phase,
            parent_zone_axis,
            config=parent_config,
            basis=basis_parent,
            provenance=provenance,
        )

    variants = relationship.generate_variants()
    if variant_indices is not None:
        requested = [int(index) for index in variant_indices]
        available = {variant.variant_index: variant for variant in variants}
        missing = [index for index in requested if index not in available]
        if missing:
            raise ValueError(
                "Unknown variant indices "
                + ", ".join(str(index) for index in missing)
                + f"; available: 1..{len(variants)}."
            )
        variants = tuple(available[index] for index in requested)

    variant_patterns: list[VariantZonePattern] = []
    for variant in variants:
        rotation = variant.parent_to_child_rotation.as_matrix()
        basis_child = np.ascontiguousarray(rotation @ basis_parent)
        zone_child = CrystalDirection.from_cartesian(
            basis_child[:, 2], phase=relationship.child_phase
        )
        nearest = rationalize_zone_axis(zone_child, max_index=rationalize_max_index)
        spots = simulate_zone_axis_spots(
            relationship.child_phase,
            zone_child,
            config=effective_child_config,
            basis=basis_child,
            provenance=provenance,
        )
        variant_patterns.append(
            VariantZonePattern(
                variant=variant,
                zone_axis_child=zone_child,
                nearest_zone_axis=nearest,
                spots=spots,
            )
        )

    return CompositeSAEDPattern(
        relationship=relationship,
        parent_zone_axis=parent_zone_axis,
        parent_spots=parent_spots,
        variant_patterns=tuple(variant_patterns),
        zone_basis_parent=basis_parent,
        config=parent_config,
        child_config=effective_child_config,
        provenance=provenance,
        anchor_variant_index=anchor_variant_index,
        nearest_parent_zone_axis=nearest_parent,
    )


def simulate_composite_saed_from_child_zone(
    relationship: OrientationRelationship,
    child_zone_axis: ZoneAxis | CrystalDirection,
    *,
    anchor_variant_index: int = 1,
    variant_indices: tuple[int, ...] | list[int] | None = None,
    include_parent: bool = True,
    config: KinematicSimulationConfig | None = None,
    child_config: KinematicSimulationConfig | None = None,
    align_child_g: MillerIndex | None = None,
    in_plane_rotation_deg: float = 0.0,
    rationalize_max_index: int = _RATIONALIZE_DEFAULT_MAX_INDEX,
    provenance: ProvenanceRecord | None = None,
) -> CompositeSAEDPattern:
    """Simulate a composite pattern anchored on a *product-variant* zone axis.

    Purpose: matches how the microscope is actually used. An operator tilts to a
    low-index zone of the **product** — say ``[0001]`` of one alpha variant —
    and then wants to know what the parent matrix and the *other* variants
    contribute to that same pattern. :func:`simulate_composite_saed` answers the
    mirror-image question, where the parent zone is the one chosen.

    When to use: interpreting a measured pattern taken on a product grain,
    predicting which sibling variants will decorate it, and teaching why a
    two-phase pattern looks the way it does from the product's point of view.

    Algorithm: the anchor variant's rotation ``R_k`` carries parent Cartesian
    vectors into that child's crystal frame, so the requested child zone ``z_c``
    corresponds to the parent direction ``R_k^T z_c`` — generally irrational,
    which is why the result reports it exactly alongside its nearest rational
    label. The detector basis is then built from that parent direction through
    the same :func:`zone_basis_from_axis` path the parent-anchored entry point
    uses, and the simulation delegates to :func:`simulate_composite_saed`. There
    is therefore exactly one detector-geometry definition, and anchoring on
    variant ``k``'s image of a parent zone reproduces the parent-anchored
    pattern for that zone identically.

    Inputs: ``child_zone_axis`` — a zone axis of the child phase, rational
    (the practical case: the operator tilted to a low-index child zone) or an
    exact irrational :class:`CrystalDirection`, which is what makes the
    consistency identity above testable to machine precision;
    ``anchor_variant_index`` — which variant that zone axis belongs to (1-based,
    default 1); ``align_child_g`` — a **child** reflection whose in-plane
    component is placed along ``+u``, expressed in the child's own indices and
    mapped to the parent frame internally; every other argument is forwarded to
    :func:`simulate_composite_saed`.

    ``variant_indices`` selects which variants appear in the composite and is
    independent of ``anchor_variant_index``; the anchor variant is not added
    automatically, so ask for it explicitly if you want its own spots drawn.

    Output: a :class:`CompositeSAEDPattern` whose ``anchor_variant_index``
    records the choice, so every export states which crystal defined the
    geometry.

    See also
    --------
    `simulate_composite_saed` : the parent-anchored entry point this delegates to.
    """

    if not phases_semantically_match(child_zone_axis.phase, relationship.child_phase):
        raise ValueError("child_zone_axis.phase must match relationship.child_phase.")
    variants = relationship.generate_variants()
    available = {variant.variant_index: variant for variant in variants}
    anchor = available.get(int(anchor_variant_index))
    if anchor is None:
        raise ValueError(
            f"Unknown anchor_variant_index {anchor_variant_index}; available: 1..{len(variants)}."
        )

    rotation = anchor.parent_to_child_rotation.as_matrix()
    # R_k maps parent Cartesian -> child Cartesian, so its transpose carries the
    # chosen child zone axis back to the parent direction it corresponds to.
    parent_cartesian = rotation.T @ child_zone_axis.unit_vector
    parent_direction = CrystalDirection.from_cartesian(
        parent_cartesian, phase=relationship.parent_phase
    )

    align_cartesian: np.ndarray | None = None
    if align_child_g is not None:
        if not phases_semantically_match(align_child_g.phase, relationship.child_phase):
            raise ValueError("align_child_g.phase must match relationship.child_phase.")
        child_g = ReciprocalLatticeVector.from_miller_index(align_child_g).cartesian_vector
        align_cartesian = rotation.T @ child_g

    return simulate_composite_saed(
        relationship,
        parent_direction,
        variant_indices=variant_indices,
        include_parent=include_parent,
        config=config,
        child_config=child_config,
        align_g_cartesian=align_cartesian,
        in_plane_rotation_deg=in_plane_rotation_deg,
        rationalize_max_index=rationalize_max_index,
        anchor_variant_index=int(anchor_variant_index),
        provenance=provenance,
    )


@dataclass(frozen=True, slots=True)
class SpotCoincidence:
    """One parent/child reflection pair landing at (nearly) the same detector spot.

    ``separation_mm`` is the Euclidean distance between the two spots on the
    shared detector; small separations are what make a composite pattern
    diagnostic of an OR in practice (superimposed reflections).
    ``parent_bravais``/``child_bravais`` request four-index Miller-Bravais
    rendering of the corresponding reflection label, as is conventional for
    hexagonal phases (the alpha-hcp product of the Burgers relationship).
    """

    variant_index: int
    parent_hkl: np.ndarray
    child_hkl: np.ndarray
    parent_detector_mm: np.ndarray
    child_detector_mm: np.ndarray
    separation_mm: float
    parent_bravais: bool = False
    child_bravais: bool = False

    def __post_init__(self) -> None:
        if self.variant_index <= 0:
            raise ValueError("SpotCoincidence.variant_index must be strictly positive.")
        parent_hkl = as_int_array(self.parent_hkl, shape=(3,))
        child_hkl = as_int_array(self.child_hkl, shape=(3,))
        parent_xy = as_float_array(self.parent_detector_mm, shape=(2,))
        child_xy = as_float_array(self.child_detector_mm, shape=(2,))
        if not np.isfinite(self.separation_mm) or self.separation_mm < 0.0:
            raise ValueError("SpotCoincidence.separation_mm must be finite and >= 0.")
        for array in (parent_hkl, child_hkl, parent_xy, child_xy):
            array.setflags(write=False)
        object.__setattr__(self, "parent_hkl", parent_hkl)
        object.__setattr__(self, "child_hkl", child_hkl)
        object.__setattr__(self, "parent_detector_mm", parent_xy)
        object.__setattr__(self, "child_detector_mm", child_xy)

    def label(self) -> str:
        """A one-line description, ``"(111)_p || (110)_V2 (0.04 mm)"``.

        The parent and child reflections, the child variant and the separation of
        the two spots on the detector.
        """

        parent = _reflection_label(self.parent_hkl, bravais=self.parent_bravais)
        child = _reflection_label(self.child_hkl, bravais=self.child_bravais)
        return f"{parent}_p || {child}_V{self.variant_index} ({self.separation_mm:.2f} mm)"


@dataclass(frozen=True, slots=True)
class SpotCoincidenceReport:
    """Quantitative statement of parent/child spot superposition for an OR.

    In TEM practice an OR is verified by exactly this: which child
    reflections fall on (or within a small distance of) parent reflections
    in the composite zone-axis pattern. ``coincidences`` lists every pair
    within ``tolerance_mm`` on the shared detector, per variant.
    """

    relationship_name: str
    parent_zone_label: str
    tolerance_mm: float
    parent_spot_count: int
    variant_spot_counts: tuple[tuple[int, int], ...]
    coincidences: tuple[SpotCoincidence, ...]
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.tolerance_mm) or self.tolerance_mm <= 0.0:
            raise ValueError("tolerance_mm must be finite and strictly positive.")
        if self.parent_spot_count < 0:
            raise ValueError("parent_spot_count must be non-negative.")
        object.__setattr__(self, "coincidences", tuple(self.coincidences))
        object.__setattr__(
            self,
            "variant_spot_counts",
            tuple((int(index), int(count)) for index, count in self.variant_spot_counts),
        )
        known = {index for index, _ in self.variant_spot_counts}
        for coincidence in self.coincidences:
            if coincidence.variant_index not in known:
                raise ValueError(
                    "SpotCoincidenceReport.coincidences reference variant "
                    f"{coincidence.variant_index} missing from variant_spot_counts."
                )
            if coincidence.separation_mm > self.tolerance_mm:
                raise ValueError("SpotCoincidenceReport.coincidences must respect tolerance_mm.")

    @property
    def variant_indices(self) -> tuple[int, ...]:
        """The variant numbers examined, in the order of ``variant_spot_counts``."""
        return tuple(index for index, _ in self.variant_spot_counts)

    def count_for_variant(self, variant_index: int) -> int:
        """How many child spots of one variant coincide with a parent spot."""
        return sum(1 for item in self.coincidences if item.variant_index == variant_index)

    def coincidences_for_variant(self, variant_index: int) -> tuple[SpotCoincidence, ...]:
        """The coincidences of one variant, in report order."""
        return tuple(item for item in self.coincidences if item.variant_index == variant_index)

    def describe(self) -> str:
        """Prose summary: per-variant superposition counts and their meaning."""

        per_variant = ", ".join(
            f"V{index}: {self.count_for_variant(index)}/{count}"
            for index, count in self.variant_spot_counts
        )
        strongest = "; ".join(item.label() for item in self.coincidences[:4])
        strongest_part = f" Closest pairs: {strongest}." if strongest else ""
        return (
            f"Spot-coincidence report for '{self.relationship_name}' along parent zone "
            f"{self.parent_zone_label}: {len(self.coincidences)} parent/child reflection "
            f"pair(s) separated by <= {self.tolerance_mm:g} mm on the shared detector "
            f"(parent pattern: {self.parent_spot_count} reflection(s); child reflections "
            f"coinciding per variant: {per_variant}).{strongest_part} Superimposed "
            "reflections are the practical TEM signature of the orientation "
            "relationship: variants with high coincidence fractions produce composite "
            "patterns that look like a single decorated zone-axis pattern."
        )


def find_spot_coincidences(
    pattern: CompositeSAEDPattern,
    *,
    tolerance_mm: float = 1.0,
    provenance: ProvenanceRecord | None = None,
) -> SpotCoincidenceReport:
    """Find parent/child reflections that superimpose on the shared detector.

    Purpose: quantify which child reflections of each variant land within
    ``tolerance_mm`` of a parent reflection — the measurable content of an
    OR in a composite SAED pattern.

    Inputs: ``pattern`` — a composite that includes parent spots;
    ``tolerance_mm`` — superposition radius on the detector (1 mm at the
    default 180 mm*angstrom camera constant corresponds to
    |Delta g| = 1/180 = 0.0056 1/angstrom).

    Output: :class:`SpotCoincidenceReport` with every qualifying pair,
    per-variant totals and a ``describe()`` narrative. Pair search uses a
    KD-tree per variant (vectorized; no O(N^2) Python loops).
    """

    from scipy.spatial import cKDTree

    if not np.isfinite(tolerance_mm) or tolerance_mm <= 0.0:
        raise ValueError("tolerance_mm must be finite and strictly positive.")
    parent_table = pattern.parent_spots
    if parent_table is None:
        raise ValueError(
            "find_spot_coincidences requires a composite simulated with include_parent=True."
        )
    coincidences: list[SpotCoincidence] = []
    variant_counts: list[tuple[int, int]] = []
    parent_is_hexagonal = is_hexagonal_phase(pattern.relationship.parent_phase)
    child_is_hexagonal = is_hexagonal_phase(pattern.relationship.child_phase)
    parent_tree = cKDTree(parent_table.detector_mm) if len(parent_table) else None
    for variant_pattern in pattern.variant_patterns:
        child_table = variant_pattern.spots
        variant_counts.append((variant_pattern.variant_index, len(child_table)))
        if parent_tree is None or not len(child_table):
            continue
        neighbor_lists = parent_tree.query_ball_point(child_table.detector_mm, r=tolerance_mm)
        for child_row, parent_rows in enumerate(neighbor_lists):
            child_xy = child_table.detector_mm[child_row]
            for parent_row in parent_rows:
                parent_xy = parent_table.detector_mm[parent_row]
                separation = float(np.linalg.norm(child_xy - parent_xy))
                coincidences.append(
                    SpotCoincidence(
                        variant_index=variant_pattern.variant_index,
                        parent_hkl=parent_table.hkl[parent_row],
                        child_hkl=child_table.hkl[child_row],
                        parent_detector_mm=parent_xy,
                        child_detector_mm=child_xy,
                        separation_mm=separation,
                        parent_bravais=parent_is_hexagonal,
                        child_bravais=child_is_hexagonal,
                    )
                )
    coincidences.sort(
        key=lambda item: (
            item.separation_mm,
            item.variant_index,
            tuple(int(v) for v in item.parent_hkl),
            tuple(int(v) for v in item.child_hkl),
        )
    )
    parent_zone_label = pattern.parent_zone_axis_label()
    return SpotCoincidenceReport(
        relationship_name=pattern.relationship.name,
        parent_zone_label=parent_zone_label,
        tolerance_mm=float(tolerance_mm),
        parent_spot_count=len(parent_table),
        variant_spot_counts=tuple(variant_counts),
        coincidences=tuple(coincidences),
        provenance=provenance,
    )


def sweep_parent_zone_axes(
    relationship: OrientationRelationship,
    parent_zone_axes: Iterable[ZoneAxis],
    **kwargs: Any,
) -> Iterator[CompositeSAEDPattern]:
    """Lazily simulate composites for a sequence of parent zone axes.

    Purpose: zone-axis surveys (tilt-series planning, variant-visibility
    maps). Keyword arguments are forwarded unchanged to
    :func:`simulate_composite_saed`.
    """

    for zone_axis in parent_zone_axes:
        yield simulate_composite_saed(relationship, zone_axis, **kwargs)


__all__ = [
    "CompositeSAEDPattern",
    "RationalizedZoneAxis",
    "SpotCoincidence",
    "SpotCoincidenceReport",
    "VariantZonePattern",
    "find_spot_coincidences",
    "is_hexagonal_phase",
    "rationalize_zone_axis",
    "simulate_composite_saed",
    "simulate_composite_saed_from_child_zone",
    "sweep_parent_zone_axes",
]
