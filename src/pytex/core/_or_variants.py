"""Intervariant boundary fingerprints, variant pole figures and correspondence tables.

Private part of :mod:`pytex.core.transformation`; import from there.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:  # pragma: no cover - import-cycle guard
    # parent_reconstruction imports this module, so the catalog type is
    # available for annotations only; the runtime import is local to the one
    # function that needs it.
    pass

from pytex.core._angles import rotation_angle_from_matrix_rad
from pytex.core._or_characterization import (
    _crystallographic_label,
    _family_key,
    _integer_index_orbit,
)
from pytex.core._or_indices import (
    DEFAULT_RATIONALIZATION_MAX_INDEX,
    DirectionCorrespondence,
    PlaneCorrespondence,
    _index_tuple,
)
from pytex.core._or_model import (
    IntervariantMisorientation,
    OrientationRelationship,
    TransformationVariant,
    _child_operators,
    _parent_operators,
)
from pytex.core._orientation_kernels import _reduced_pair_disorientation_angles
from pytex.core.batches import VectorSet
from pytex.core.lattice import (
    CrystalDirection,
    CrystalPlane,
    phases_semantically_match,
)
from pytex.core.notation import (
    format_plane_family_indices,
)
from pytex.core.orientation import Orientation, Rotation
from pytex.core.provenance import ProvenanceRecord

#: Edge block size for :func:`boundary_fingerprint_distances_deg`. The distance
#: kernel is a ``(block, 9) @ (9, K)`` GEMM, so the transient is
#: ``block * K * 8`` bytes; 512 keeps that near 40 MB for a cubic-cubic
#: fingerprint while staying large enough to saturate BLAS.
_FINGERPRINT_BLOCK_SIZE = 512


def intervariant_boundary_fingerprint(
    relationship: OrientationRelationship,
) -> np.ndarray:
    r"""Every misorientation two child grains of one parent can exhibit.

    Purpose: the exact admissible set for same-parent child-child boundaries —
    the quantity an edge test must compare against when deciding whether two
    neighbouring product grains descend from a common parent.

    Theory: a child of parent :math:`P` through variant :math:`V_i` is
    :math:`C_i = P V_i^{\mathsf{T}}`, so the crystal-frame boundary
    misorientation of two same-parent children is
    :math:`C_i^{\mathsf{T}} C_j = V_i V_j^{\mathsf{T}}`. Writing
    :math:`V_i = R S_{p,i}` with :math:`R` the parent-to-child rotation and
    :math:`S_p` the parent point group, the set collapses to
    :math:`R G_p R^{\mathsf{T}}` — the parent group *conjugated* by the OR
    rotation. Each child orientation is itself only defined up to its own
    crystal symmetry, so the observable set is the double coset
    :math:`G_c \left(R G_p R^{\mathsf{T}}\right) G_c`, returned here
    deduplicated (``q`` and ``-q`` identified).

    Inputs: the orientation relationship; its parent and child phase symmetry
    supply :math:`G_p` and :math:`G_c` (a phase without symmetry contributes
    the identity only).

    Output: a read-only ``(k, 3, 3)`` array of rotation matrices. Pair it with
    :func:`boundary_fingerprint_distances_deg` to score measured boundaries.

    Note that this is strictly stronger than comparing misorientation *angles*
    against :func:`intervariant_misorientation_angles_deg`: the angle spectrum
    discards the axis, and for a cubic-cubic relationship an angle-only test
    admits a large fraction of entirely unrelated boundaries.
    """

    rotation = relationship.parent_to_child_rotation.as_matrix()
    parent_ops = _parent_operators(relationship)
    child_ops = _child_operators(relationship)
    conjugated = np.einsum("ij,pjk,lk->pil", rotation, parent_ops, rotation, optimize=True)
    products = np.einsum(
        "aij,pjk,bkl->apbil", child_ops, conjugated, child_ops, optimize=True
    ).reshape(-1, 3, 3)
    fingerprint = np.ascontiguousarray(products[_deduplicate_rotations(products)])
    fingerprint.setflags(write=False)
    return fingerprint


#: How close two rotation matrices must be to count as the same group element.
#:
#: The duplicates being merged are the *same* element reached by different
#: operator products, so they agree to the floating-point floor of three chained
#: matrix multiplications (~1e-15). Distinct elements of these groups are
#: separated by ~1e-1 in the same measure, so the tolerance sits in a gap six
#: orders of magnitude wide and its exact value is not delicate.
_ROTATION_DEDUPLICATION_TOLERANCE = 1e-9


def _deduplicate_rotations(matrices: np.ndarray) -> np.ndarray:
    """Indices of one representative per distinct rotation in a set of matrices.

    Deduplicating on **matrices** rather than on quaternions is the point. A
    quaternion needs a sign convention, usually "make the largest-magnitude
    component positive" — and when two components tie in magnitude, which is
    common for the 90 and 180 degree elements of a crystal point group,
    ``argmax`` breaks the tie arbitrarily. Two numerically identical rotations
    then canonicalize to ``q`` and ``-q``, land far apart, and are counted
    twice. Measured on the Kurdjumov-Sachs double coset: 10665 elements by the
    quaternion route against 10584 genuinely distinct rotations, so 81 elements
    were duplicates.

    Rounding to a fixed number of decimals has a second, independent problem: a
    value near a rounding boundary rounds either way depending on floating-point
    noise, so the count of a mathematically fixed set moved with the lattice
    parameters that entered the rotation (10664 for one cubic pair, 10665 for
    another) even though group theory cannot depend on them.

    Sorting the flattened matrices lexicographically makes duplicates adjacent —
    they differ only in the last bits, so nothing distinct can sort between them
    — and one linear pass merges runs whose successive steps stay inside the
    tolerance. Exact, stable, and ``O(n log n)``.

    Duplicates were never a *correctness* problem downstream, because
    :func:`boundary_fingerprint_distances_deg` takes a maximum over the set. They
    mattered because the set's size is quoted as a scientific quantity.
    """

    if matrices.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    from scipy.spatial import cKDTree

    flat = np.ascontiguousarray(matrices.reshape(matrices.shape[0], -1))
    # A spatial query rather than a sort: duplicates are not reliably adjacent
    # in lexicographic order, because a distinct element can agree with them in
    # the leading entries and sort between them. Neighbourhood membership is the
    # actual predicate, so ask for it directly.
    tree = cKDTree(flat)
    keep = np.ones(flat.shape[0], dtype=bool)
    for left, right in tree.query_pairs(_ROTATION_DEDUPLICATION_TOLERANCE):
        # Keep the earliest index of each duplicate run, so the retained order
        # is the enumeration order and the result is reproducible.
        keep[max(left, right)] = False
    return np.asarray(np.flatnonzero(keep), dtype=np.int64)


def boundary_fingerprint_distances_deg(
    relative_matrices: ArrayLike,
    fingerprint: ArrayLike,
) -> np.ndarray:
    r"""Angular distance from each boundary misorientation to a fingerprint set.

    Purpose: scores measured child-child boundary misorientations against the
    admissible same-parent set from
    :func:`intervariant_boundary_fingerprint`. A distance near zero means the
    boundary is consistent with the two grains sharing a parent.

    Algorithm: the distance to the set is
    :math:`\min_F \angle\!\left(M F^{\mathsf{T}}\right)`, and since
    :math:`\operatorname{tr}\!\left(M F^{\mathsf{T}}\right)` is just the
    elementwise product summed, the whole comparison is one
    ``(e, 9) @ (9, k)`` GEMM followed by a row argmax. The angle to the chosen
    element is then recovered from the skew part of :math:`M F^{\mathsf{T}}`
    rather than from the trace, so a boundary that lies exactly on the set
    reads zero on every platform instead of ``arccos`` rounding noise of order
    ``1e-6`` deg. The GEMM is evaluated in
    blocks of ``512`` edges so the transient stays bounded at map scale — the
    unblocked form allocates ``e * k`` floats, which is several gigabytes for
    50 000 edges against a cubic-cubic fingerprint.

    Inputs: ``(e, 3, 3)`` crystal-frame boundary misorientations
    (:math:`M = C_i^{\mathsf{T}} C_j` under the canonical crystal-to-specimen
    orientation convention) and the ``(k, 3, 3)`` fingerprint. The fingerprint
    is already closed under child symmetry on both sides, so ``M`` must **not**
    be symmetry-reduced first.

    Output: an ``(e,)`` array of degrees.
    """

    matrices = np.asarray(relative_matrices, dtype=np.float64)
    if matrices.ndim != 3 or matrices.shape[1:] != (3, 3):
        raise ValueError("relative_matrices must have shape (e, 3, 3).")
    reference = np.asarray(fingerprint, dtype=np.float64)
    if reference.ndim != 3 or reference.shape[1:] != (3, 3):
        raise ValueError("fingerprint must have shape (k, 3, 3).")
    if reference.shape[0] == 0:
        raise ValueError("fingerprint must contain at least one rotation.")
    count = matrices.shape[0]
    flat_edges = np.ascontiguousarray(matrices.reshape(count, 9))
    flat_reference = np.ascontiguousarray(reference.reshape(reference.shape[0], 9).T)
    nearest = np.empty(count, dtype=np.int64)
    for start in range(0, count, _FINGERPRINT_BLOCK_SIZE):
        stop = min(start + _FINGERPRINT_BLOCK_SIZE, count)
        nearest[start:stop] = (flat_edges[start:stop] @ flat_reference).argmax(axis=1)
    # The GEMM only picks the nearest element. The angle itself is not taken
    # from that trace: arccos((tr - 1) / 2) turns a few ulp of BLAS rounding
    # into about 1e-6 deg near zero, so an exact identity read 1.2e-6 on one
    # platform and 1.7e-6 on another. The skew-part form keeps every digit.
    relative = np.einsum("eij,ekj->eik", matrices, reference[nearest], optimize=True)
    distances = np.degrees(rotation_angle_from_matrix_rad(relative))
    distances = np.ascontiguousarray(distances)
    distances.setflags(write=False)
    return distances


def intervariant_misorientation_angles_deg(
    relationship: OrientationRelationship,
    *,
    variants: tuple[TransformationVariant, ...] | None = None,
) -> np.ndarray:
    """Pairwise disorientation angles (deg) between all transformation variants.

    Entry ``[i, j]`` is the child-symmetry-reduced misorientation angle
    between variants ``i`` and ``j`` (zero diagonal, symmetric); the row/column
    order follows ``generate_variants()``. For Kurdjumov-Sachs this reproduces
    the published intervariant table (Morito et al.): angles from 10.53 deg up
    to 60.00 deg.
    """

    resolved = relationship.generate_variants() if variants is None else variants
    matrices = np.stack(
        [variant.parent_to_child_rotation.as_matrix() for variant in resolved], axis=0
    )
    count = matrices.shape[0]
    relative = np.einsum("ipq,jrq->ijpr", matrices, matrices, optimize=True).reshape(
        count * count, 3, 3
    )
    operators = _child_operators(relationship)
    angles = _reduced_pair_disorientation_angles(relative, operators, operators)
    result = np.degrees(angles.reshape(count, count))
    result = np.ascontiguousarray(result)
    result.setflags(write=False)
    return result


def intervariant_misorientations(
    relationship: OrientationRelationship,
    *,
    variants: tuple[TransformationVariant, ...] | None = None,
) -> tuple[IntervariantMisorientation, ...]:
    """Disorientation angle and axis for every unordered variant pair.

    Returns one `IntervariantMisorientation` per pair ``a < b`` in
    ``generate_variants()`` order, with the axis of the minimal
    symmetry-reduced representative in the child crystal frame.
    """

    resolved = relationship.generate_variants() if variants is None else variants
    operators = _child_operators(relationship)
    count = len(resolved)
    if count < 2:
        return ()
    matrices = np.stack(
        [variant.parent_to_child_rotation.as_matrix() for variant in resolved], axis=0
    )
    row_indices, column_indices = np.triu_indices(count, k=1)
    relative = np.einsum(
        "nij,nkj->nik", matrices[row_indices], matrices[column_indices], optimize=True
    )
    # One symmetry-product tensor for every pair at once; axis order (a, b)
    # matches the historical per-pair enumeration so representative selection
    # is unchanged.
    products = np.einsum(
        "aij,njk,blk->nabil", operators, relative, operators, optimize=True
    )
    traces = np.trace(products, axis1=3, axis2=4)
    cosines = np.clip((traces - 1.0) * 0.5, -1.0, 1.0)
    angles = np.arccos(cosines).reshape(len(row_indices), -1)
    best = np.argmin(angles, axis=1)
    representatives = products.reshape(len(row_indices), -1, 3, 3)[
        np.arange(len(row_indices)), best
    ]
    results: list[IntervariantMisorientation] = []
    for pair, (a, b) in enumerate(zip(row_indices, column_indices, strict=True)):
        representative = Rotation.from_matrix(representatives[pair])
        results.append(
            IntervariantMisorientation(
                variant_a=resolved[int(a)].variant_index,
                variant_b=resolved[int(b)].variant_index,
                angle_deg=representative.angle_deg,
                axis_child_frame=representative.axis,
            )
        )
    return tuple(results)


@dataclass(frozen=True, slots=True)
class VariantPoleFigure:
    """Specimen-frame pole positions of a child plane family for every variant.

    ``poles`` holds one specimen-frame unit vector per (variant, family
    member) pair, in variant-major order; ``variant_indices`` gives the
    1-based variant of each row. This is the prediction layer behind variant
    pole figures: overlay it on a measured child pole figure to identify
    which variants are present and how strongly variant selection acts.
    """

    relationship_name: str
    child_plane: CrystalPlane
    poles: VectorSet
    variant_indices: np.ndarray
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        indices = np.asarray(self.variant_indices, dtype=np.int64).reshape(-1)
        if indices.shape != (len(self.poles.values),):
            raise ValueError("variant_indices must have one entry per pole row.")
        if indices.size == 0:
            raise ValueError("VariantPoleFigure requires at least one pole.")
        if np.any(indices <= 0):
            raise ValueError("variant_indices must be strictly positive.")
        indices.setflags(write=False)
        object.__setattr__(self, "variant_indices", indices)

    @property
    def variant_count(self) -> int:
        """Number of distinct variants contributing poles to this figure.
        """

        return int(np.unique(self.variant_indices).size)

    def describe(self) -> str:
        """Prose summary: plane family, variants, and pole counts."""

        per_variant = int(
            np.count_nonzero(self.variant_indices == int(self.variant_indices[0]))
        )
        # A pole figure plots the whole symmetry-related orbit, so the family
        # brackets {hkl} are the correct notation here, not (hkl).
        plane_text = format_plane_family_indices(
            _index_tuple(self.child_plane.miller.indices), style="plain"
        )
        return (
            f"Variant pole figure for orientation relationship "
            f"'{self.relationship_name}': specimen-frame poles of the child "
            f"{plane_text} family for {self.variant_count} variant(s), "
            f"{per_variant} family member(s) per variant "
            f"({self.variant_indices.size} poles total, unit vectors in the "
            "specimen frame; overlay on a measured child pole figure to "
            "identify operative variants)."
        )


def variant_pole_figure(
    parent_orientation: Orientation,
    relationship: OrientationRelationship,
    child_plane: CrystalPlane,
    *,
    variants: tuple[TransformationVariant, ...] | None = None,
    provenance: ProvenanceRecord | None = None,
) -> VariantPoleFigure:
    """Predict the child-plane pole figure of every transformation variant.

    Purpose: given a parent orientation, computes where each variant's child
    plane family lands on the specimen sphere — the standard overlay for
    reading measured product-phase pole figures (which variants formed, and
    whether selection favors some). Uses the canonical composition
    ``g_child = g_parent o V^T`` and the child plane's full symmetry family
    (antipodal-collapsed integer orbit).

    Inputs: the parent ``Orientation`` (phase must match the relationship
    parent phase), the relationship, the child ``CrystalPlane`` whose family
    is plotted, and optionally a variant tuple.

    Output: a ``VariantPoleFigure`` (see its ``describe()``); plot it with
    ``pytex.plot_variant_pole_figure``.
    """

    if not phases_semantically_match(parent_orientation.phase, relationship.parent_phase):
        raise ValueError("parent_orientation.phase must match the relationship parent phase.")
    if not phases_semantically_match(child_plane.phase, relationship.child_phase):
        raise ValueError("child_plane.phase must match the relationship child phase.")
    resolved = relationship.generate_variants() if variants is None else variants
    child_phase = relationship.child_phase
    members = _integer_index_orbit(
        child_plane.miller.indices, phase=child_phase, reciprocal=True
    )
    reciprocal_basis = child_phase.lattice.reciprocal_basis().matrix
    normals = members.astype(np.float64) @ reciprocal_basis.T
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    parent_matrix = parent_orientation.rotation.as_matrix()
    pole_rows: list[np.ndarray] = []
    index_rows: list[int] = []
    for variant in resolved:
        child_matrix = parent_matrix @ variant.parent_to_child_rotation.as_matrix().T
        pole_rows.append(normals @ child_matrix.T)
        index_rows.extend([variant.variant_index] * normals.shape[0])
    poles = VectorSet(
        values=np.concatenate(pole_rows, axis=0),
        reference_frame=parent_orientation.specimen_frame,
        provenance=provenance or relationship.provenance,
    )
    return VariantPoleFigure(
        relationship_name=relationship.name,
        child_plane=child_plane,
        poles=poles,
        variant_indices=np.asarray(index_rows, dtype=np.int64),
        provenance=provenance or relationship.provenance,
    )


def map_direction_across_variants(
    relationship: OrientationRelationship,
    direction: CrystalDirection,
    *,
    variants: tuple[TransformationVariant, ...] | None = None,
    max_index: int = DEFAULT_RATIONALIZATION_MAX_INDEX,
) -> tuple[DirectionCorrespondence, ...]:
    """Map one parent direction through every transformation variant.

    Purpose: the variant-resolved answer to "what does this parent ``[uvw]``
    become in the product phase" — one ``DirectionCorrespondence`` per variant
    (in ``generate_variants()`` order unless ``variants`` is given), each
    carrying exact components, rationalized indices, and the residual.
    """

    resolved = relationship.generate_variants() if variants is None else variants
    return tuple(
        relationship.map_direction_to_child(direction, variant=variant, max_index=max_index)
        for variant in resolved
    )


def map_plane_across_variants(
    relationship: OrientationRelationship,
    plane: CrystalPlane,
    *,
    variants: tuple[TransformationVariant, ...] | None = None,
    max_index: int = DEFAULT_RATIONALIZATION_MAX_INDEX,
) -> tuple[PlaneCorrespondence, ...]:
    """Map one parent plane through every transformation variant.

    Purpose: the variant-resolved answer to "what does this parent ``(hkl)``
    become in the product phase" — one ``PlaneCorrespondence`` per variant (in
    ``generate_variants()`` order unless ``variants`` is given), each carrying
    exact components, rationalized Miller indices, and the residual.
    """

    resolved = relationship.generate_variants() if variants is None else variants
    return tuple(
        relationship.map_plane_to_child(plane, variant=variant, max_index=max_index)
        for variant in resolved
    )


@dataclass(frozen=True, slots=True)
class VariantCorrespondenceRow:
    """One (variant, source object, image) entry of a variant correspondence table.

    ``exact_components`` are the generally irrational basis components of the
    image; ``indices`` is the nearest primitive integer triple and
    ``residual_deg`` the angle between the two. A zero residual means the image
    really is that low-index object; a large one means the source has no
    low-index image in this variant, which is itself the answer.

    ``equivalence_group`` labels variants that produce crystallographically
    equivalent images of the *same* source object — members of one index family.
    """

    variant_index: int
    source_indices: np.ndarray
    exact_components: np.ndarray
    indices: np.ndarray
    residual_deg: float
    source_label: str
    image_label: str
    equivalence_group: int

    def __post_init__(self) -> None:
        source = np.asarray(self.source_indices, dtype=np.int64)
        indices = np.asarray(self.indices, dtype=np.int64)
        exact = np.asarray(self.exact_components, dtype=np.float64)
        if source.shape != (3,) or indices.shape != (3,) or exact.shape != (3,):
            raise ValueError("VariantCorrespondenceRow arrays must have shape (3,).")
        if self.variant_index <= 0:
            raise ValueError("variant_index must be positive.")
        if not np.isfinite(self.residual_deg) or self.residual_deg < 0.0:
            raise ValueError("residual_deg must be finite and non-negative.")
        if self.equivalence_group < 0:
            raise ValueError("equivalence_group must be non-negative.")
        for array in (source, indices, exact):
            array.setflags(write=False)
        object.__setattr__(self, "source_indices", source)
        object.__setattr__(self, "indices", indices)
        object.__setattr__(self, "exact_components", exact)


@dataclass(frozen=True, slots=True)
class VariantCorrespondenceTable:
    """What arbitrary parent planes or directions become in every product variant.

    The tabular answer to "I have this ``(hkl)`` (or ``[uvw]``) in the parent —
    what is the parallel plane (direction) in each of the product variants?".
    One row per (source object, variant), carrying the exact image, its nearest
    integer indices, the angular residual between them, and an equivalence-group
    label that collapses variants giving crystallographically equivalent images.

    The grouping is what makes a 24-row table readable. Under Kurdjumov-Sachs
    the austenite ``(111)`` produces exactly four distinct answers across the 24
    variants, six variants each: the ``{011}`` close-packed image at zero
    residual (the packet the variant belongs to) and three higher-index images.
    """

    relationship_name: str
    kind: str
    sense: str
    source_phase_name: str
    image_phase_name: str
    rows: tuple[VariantCorrespondenceRow, ...]
    max_index: int
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        if self.kind not in {"plane", "direction"}:
            raise ValueError("VariantCorrespondenceTable.kind must be 'plane' or 'direction'.")
        if self.sense not in {"parent_to_child", "child_to_parent"}:
            raise ValueError(
                "VariantCorrespondenceTable.sense must be 'parent_to_child' or "
                "'child_to_parent'."
            )
        rows = tuple(self.rows)
        if not rows:
            raise ValueError("VariantCorrespondenceTable requires at least one row.")
        if self.max_index < 1:
            raise ValueError("max_index must be at least 1.")
        object.__setattr__(self, "rows", rows)

    @property
    def source_indices(self) -> tuple[tuple[int, int, int], ...]:
        """The distinct source objects tabulated, in the order supplied."""

        seen: list[tuple[int, int, int]] = []
        for row in self.rows:
            key = _index_tuple(row.source_indices)
            if key not in seen:
                seen.append(key)
        return tuple(seen)

    @property
    def variant_indices(self) -> tuple[int, ...]:
        """The variant indices present in the table, in first-appearance order.
        """

        seen: list[int] = []
        for row in self.rows:
            if row.variant_index not in seen:
                seen.append(row.variant_index)
        return tuple(seen)

    def rows_for(self, source_indices: ArrayLike) -> tuple[VariantCorrespondenceRow, ...]:
        """Every variant's image of one source object, in variant order."""

        key = _index_tuple(np.rint(np.asarray(source_indices, dtype=np.float64)))
        return tuple(row for row in self.rows if _index_tuple(row.source_indices) == key)

    def rows_for_variant(self, variant_index: int) -> tuple[VariantCorrespondenceRow, ...]:
        """Every source object's image in one variant, in source order."""

        return tuple(row for row in self.rows if row.variant_index == int(variant_index))

    def distinct_image_count(self, source_indices: ArrayLike) -> int:
        """How many crystallographically distinct images one source object has.

        The number of index families the variants map it onto — four for the
        Kurdjumov-Sachs ``(111)`` across all 24 variants.
        """

        rows = self.rows_for(source_indices)
        if not rows:
            raise KeyError("No rows for the requested source indices.")
        return len({row.equivalence_group for row in rows})

    def exact_rows(
        self, *, tolerance_deg: float = 1e-6
    ) -> tuple[VariantCorrespondenceRow, ...]:
        """Rows whose image really is the low-index object reported.

        The physically interesting subset: under Kurdjumov-Sachs these are the
        six variants that carry ``(111)`` austenite onto a ``{011}`` ferrite
        plane, i.e. the close-packed (packet) correspondence.
        """

        return tuple(row for row in self.rows if row.residual_deg <= tolerance_deg)

    def to_records(self) -> list[dict[str, object]]:
        """One flat dictionary per row, suitable for a DataFrame or CSV writer."""

        return [
            {
                "relationship": self.relationship_name,
                "kind": self.kind,
                "sense": self.sense,
                "variant": row.variant_index,
                "source_phase": self.source_phase_name,
                "source_indices": " ".join(
                    str(value) for value in _index_tuple(row.source_indices)
                ),
                "source_label": row.source_label,
                "image_phase": self.image_phase_name,
                "image_indices": " ".join(str(value) for value in _index_tuple(row.indices)),
                "image_label": row.image_label,
                "exact_components": " ".join(
                    f"{value:.12g}" for value in row.exact_components
                ),
                "residual_deg": row.residual_deg,
                "equivalence_group": row.equivalence_group,
            }
            for row in self.rows
        ]

    def to_csv(self, path: str | Path) -> Path:
        """Write the table as UTF-8 CSV with a header row and return the path."""

        records = self.to_records()
        output = Path(path)
        with output.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        return output

    def to_markdown(self) -> str:
        """Render the table as GitHub-flavoured Markdown for reports and notebooks."""

        header = (
            "| variant | source | image | residual (deg) | group |\n"
            "| --- | --- | --- | --- | --- |\n"
        )
        body = "".join(
            f"| {row.variant_index} | {row.source_label} | {row.image_label} | "
            f"{row.residual_deg:.4f} | {row.equivalence_group} |\n"
            for row in self.rows
        )
        return header + body

    def to_json_dict(self) -> dict[str, object]:
        """A JSON-ready payload carrying the same facts as ``describe()``.

        A one-way report payload for manifests and downstream tooling, not a
        round-trip contract; use `pytex.contracts` for objects that must be
        reconstructed.
        """

        return {
            "schema": "pytex.variant_correspondence_table/1",
            "relationship": self.relationship_name,
            "kind": self.kind,
            "sense": self.sense,
            "source_phase": self.source_phase_name,
            "image_phase": self.image_phase_name,
            "max_index": int(self.max_index),
            "rows": self.to_records(),
        }

    def describe(self) -> str:
        """Prose summary: what was mapped, how many distinct answers, and which are exact."""

        noun = "plane" if self.kind == "plane" else "direction"
        origin, destination = (
            ("parent", "child") if self.sense == "parent_to_child" else ("child", "parent")
        )
        lines = [
            f"Variant correspondence table for orientation relationship "
            f"'{self.relationship_name}': {len(self.source_indices)} {origin} "
            f"{noun}(s) mapped through {len(self.variant_indices)} variant(s), "
            f"{len(self.rows)} row(s). Images are given in the {destination} phase "
            f"('{self.image_phase_name}') as exact basis components plus the nearest "
            f"primitive integer indices within max_index {self.max_index}; the residual "
            "is the angle between the two, so a zero residual means the image really is "
            "that low-index object."
        ]
        for source in self.source_indices:
            rows = self.rows_for(source)
            exact = [row for row in rows if row.residual_deg <= 1e-6]
            label = rows[0].source_label
            summary = (
                f"  {label}: {len({row.equivalence_group for row in rows})} "
                f"crystallographically distinct image(s) across {len(rows)} variant(s)"
            )
            if exact:
                variants = ", ".join(str(row.variant_index) for row in exact[:12])
                if len(exact) > 12:
                    variants += ", ..."
                summary += (
                    f"; exactly parallel in {len(exact)} of them "
                    f"(variants {variants}, image {exact[0].image_label})"
                )
            else:
                summary += (
                    "; no variant carries it onto a low-index object exactly, so every "
                    "image is a rationalization with a stated residual"
                )
            lines.append(summary + ".")
        lines.append(
            "  Exactly-parallel images are a property of the relationship and do not depend "
            "on max_index; how the remaining irrational images are grouped does, because a "
            "larger bound splits them across more index families."
        )
        return "\n".join(lines)


def variant_correspondence_table(
    relationship: OrientationRelationship,
    objects: CrystalPlane | CrystalDirection | Sequence[CrystalPlane | CrystalDirection],
    *,
    sense: str = "parent_to_child",
    variants: tuple[TransformationVariant, ...] | None = None,
    max_index: int = DEFAULT_RATIONALIZATION_MAX_INDEX,
    provenance: ProvenanceRecord | None = None,
) -> VariantCorrespondenceTable:
    """Map arbitrary planes or directions through every transformation variant.

    Purpose: the everyday variant-resolved question — given an orientation
    relationship and any parent plane ``(hkl)`` or direction ``[uvw]``, what is
    the parallel plane or direction in each product variant? Used for trace
    analysis, for predicting which variants share a habit or diffraction
    feature, and for teaching what "24 variants" actually means.

    When to use: whenever the answer wanted is a *table* rather than a single
    mapping. `OrientationRelationship.map_plane_to_child` answers for one
    variant; `map_plane_across_variants` returns the raw correspondences; this
    surface adds the grouping, labels, residuals, `describe()` and the CSV,
    Markdown and JSON exports that make the table usable in a report.

    Inputs: the relationship; one `CrystalPlane` or `CrystalDirection`, or a
    sequence of them (all of the same kind and the same phase); ``sense``,
    either ``"parent_to_child"`` (the default; objects belong to the parent
    phase) or ``"child_to_parent"``; an optional explicit ``variants`` tuple
    (default: all, in `generate_variants()` order); and ``max_index``, the bound
    on the rationalized image indices.

    Output: a `VariantCorrespondenceTable` — read its ``describe()``.

    Examples
    --------
    Under Kurdjumov-Sachs the austenite ``(111)`` has four crystallographically
    distinct images across the 24 variants, six variants each. In six of them
    the image is a ``{011}`` ferrite plane at zero residual — the close-packed
    correspondence that defines the packet — and the other eighteen land on
    higher-index rationalizations with residuals of 0.36, 2.48 and 3.69 deg.

    See also
    --------
    `map_plane_across_variants`, `map_direction_across_variants` : the raw
        per-variant correspondences without tabulation.
    `variant_close_packed_groups` : packet labels from the defining plane family.
    `find_parallel_planes` : the search over a whole symmetry family rather than
        one nominated object.
    """

    if sense not in {"parent_to_child", "child_to_parent"}:
        raise ValueError("sense must be 'parent_to_child' or 'child_to_parent'.")
    items: list[CrystalPlane | CrystalDirection] = (
        [objects]
        if isinstance(objects, CrystalPlane | CrystalDirection)
        else list(objects)
    )
    if not items:
        raise ValueError("variant_correspondence_table requires at least one object.")
    kinds = {"plane" if isinstance(item, CrystalPlane) else "direction" for item in items}
    if len(kinds) != 1:
        raise ValueError(
            "variant_correspondence_table requires all objects to be of one kind; "
            "call it once for planes and once for directions."
        )
    kind = kinds.pop()
    reciprocal = kind == "plane"

    forward = sense == "parent_to_child"
    source_phase = relationship.parent_phase if forward else relationship.child_phase
    image_phase = relationship.child_phase if forward else relationship.parent_phase
    for item in items:
        if not phases_semantically_match(item.phase, source_phase):
            raise ValueError(
                f"Every object must belong to the {'parent' if forward else 'child'} "
                f"phase '{source_phase.name}' for sense '{sense}'."
            )

    resolved = relationship.generate_variants() if variants is None else tuple(variants)
    if not resolved:
        raise ValueError("variant_correspondence_table requires at least one variant.")

    rows: list[VariantCorrespondenceRow] = []
    for item in items:
        source_indices = (
            np.asarray(item.miller.indices, dtype=np.int64)
            if isinstance(item, CrystalPlane)
            else np.rint(np.asarray(item.coordinates, dtype=np.float64)).astype(np.int64)
        )
        source_label = _crystallographic_label(
            source_indices, phase=source_phase, reciprocal=reciprocal
        )
        # One equivalence-group numbering per source object: the question
        # "how many distinct answers does *this* object have" is per object.
        group_labels: dict[tuple[int, int, int], int] = {}
        for variant in resolved:
            result: PlaneCorrespondence | DirectionCorrespondence
            if isinstance(item, CrystalPlane):
                plane_result = (
                    relationship.map_plane_to_child(item, variant=variant, max_index=max_index)
                    if forward
                    else relationship.map_plane_to_parent(
                        item, variant=variant, max_index=max_index
                    )
                )
                result = plane_result
                exact = plane_result.target_exact_indices
            else:
                direction_result = (
                    relationship.map_direction_to_child(
                        item, variant=variant, max_index=max_index
                    )
                    if forward
                    else relationship.map_direction_to_parent(
                        item, variant=variant, max_index=max_index
                    )
                )
                result = direction_result
                exact = direction_result.target_exact_coordinates
            indices = np.asarray(result.rational_indices, dtype=np.int64)
            family = _family_key(indices, phase=image_phase, reciprocal=reciprocal)
            group = group_labels.setdefault(family, len(group_labels))
            rows.append(
                VariantCorrespondenceRow(
                    variant_index=variant.variant_index,
                    source_indices=source_indices,
                    exact_components=np.asarray(exact, dtype=np.float64),
                    indices=indices,
                    residual_deg=float(result.angular_residual_deg),
                    source_label=source_label,
                    image_label=_crystallographic_label(
                        indices, phase=image_phase, reciprocal=reciprocal
                    ),
                    equivalence_group=group,
                )
            )
    return VariantCorrespondenceTable(
        relationship_name=relationship.name,
        kind=kind,
        sense=sense,
        source_phase_name=source_phase.name,
        image_phase_name=image_phase.name,
        rows=tuple(rows),
        max_index=max_index,
        provenance=provenance or relationship.provenance,
    )
