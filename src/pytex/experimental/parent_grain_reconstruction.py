"""Experimental map-scale parent-grain reconstruction from variant graphs.

Given child-grain mean orientations, a grain-adjacency list, and a nominal
orientation relationship, this module groups child grains that are mutually
consistent with a common parent (their boundary disorientations match the
relationship's intervariant fingerprint), then estimates one parent
orientation per group. This is the bounded v1 of the parent-grain
reconstruction flagship (development-guide finding 4 / OR-foundation F8):
grain-mean level, explicit adjacency input, staged under
``pytex.experimental`` until literature-fixture validation broadens.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from pytex.core._arrays import grain_adjacency
from pytex.core._orientation_kernels import _reduced_pair_disorientation_angles
from pytex.core.lattice import phases_semantically_match
from pytex.core.orientation import OrientationSet, Rotation
from pytex.core.point_groups import normalize_point_group_symbol
from pytex.core.provenance import ProvenanceRecord
from pytex.core.quaternions import matrices_to_quaternions
from pytex.core.transformation import (
    OrientationRelationship,
    boundary_fingerprint_distances_deg,
    intervariant_boundary_fingerprint,
)
from pytex.ebsd.models import GrainGraph


@dataclass(frozen=True, slots=True)
class ParentGrainReconstructionResult:
    """Grouping of child grains into parents with estimated parent orientations.

    ``parent_labels[i]`` is the 0-based parent-cluster index of child grain
    ``i``; ``parent_orientations[k]`` is the estimated orientation of cluster
    ``k``; ``per_grain_deviation_deg[i]`` is the child-symmetry-reduced angle
    between observed child ``i`` and its best variant prediction from the
    assigned parent. Singleton clusters (no orientation-consistent neighbor)
    are 24-fold ambiguous for cubic-cubic relationships: their parent is the
    exact-fit candidate from the only child and must be treated as one of
    several equivalent possibilities.

    ``chance_link_probability`` is the probability that two *unrelated* grains
    would be linked at this tolerance — the fraction of uniformly random
    misorientations lying within ``tolerance_deg`` of the same-parent
    fingerprint. It is the controlling reliability number for the clustering:
    a densely connected grain graph gives many chances for such a coincidence,
    and one can connect two distinct parents before the consistency vote. See
    ``describe()``, which warns when the expected number of chance links is
    not small.
    """

    relationship_name: str
    parent_labels: np.ndarray
    parent_orientations: OrientationSet
    per_grain_deviation_deg: np.ndarray
    cluster_sizes: np.ndarray
    edges_tested: int
    edges_linked: int
    tolerance_deg: float
    chance_link_probability: float = 0.0
    grain_ids: np.ndarray | None = None
    provenance: ProvenanceRecord | None = None

    def __post_init__(self) -> None:
        labels = np.asarray(self.parent_labels, dtype=np.int64).reshape(-1)
        deviations = np.asarray(self.per_grain_deviation_deg, dtype=np.float64).reshape(-1)
        sizes = np.asarray(self.cluster_sizes, dtype=np.int64).reshape(-1)
        if labels.shape != deviations.shape:
            raise ValueError("parent_labels and per_grain_deviation_deg must align.")
        if labels.size == 0:
            raise ValueError("ParentGrainReconstructionResult requires at least one grain.")
        if sizes.shape != (len(self.parent_orientations),):
            raise ValueError("cluster_sizes must have one entry per parent orientation.")
        if np.any(labels < 0) or np.any(labels >= sizes.size):
            raise ValueError("parent_labels must index into the parent clusters.")
        if np.any(~np.isfinite(deviations)) or np.any(deviations < 0.0):
            raise ValueError("per_grain_deviation_deg must be finite and non-negative.")
        for array in (labels, deviations, sizes):
            array.setflags(write=False)
        object.__setattr__(self, "parent_labels", labels)
        object.__setattr__(self, "per_grain_deviation_deg", deviations)
        object.__setattr__(self, "cluster_sizes", sizes)
        if self.grain_ids is not None:
            grain_ids = np.asarray(self.grain_ids, dtype=np.int64).reshape(-1)
            if grain_ids.shape != labels.shape:
                raise ValueError("grain_ids must align with parent_labels.")
            grain_ids.setflags(write=False)
            object.__setattr__(self, "grain_ids", grain_ids)

    @property
    def parent_count(self) -> int:
        """Number of reconstructed parent grains."""
        return int(self.cluster_sizes.size)

    @property
    def singleton_count(self) -> int:
        """Number of parents that hold one child grain only.

        A large share of singletons means the clustering found little evidence for
        grouping children under a common parent.
        """

        return int(np.count_nonzero(self.cluster_sizes == 1))

    @property
    def mean_deviation_deg(self) -> float:
        """Mean over child grains of the deviation from their parent's prediction, degrees."""
        return float(np.mean(self.per_grain_deviation_deg))

    @property
    def max_deviation_deg(self) -> float:
        """Largest deviation of a child grain from its parent's prediction, degrees."""
        return float(np.max(self.per_grain_deviation_deg))

    def describe(self) -> str:
        """Prose summary: clusters found, fit quality, ambiguity caveats."""

        singleton_note = (
            f" {self.singleton_count} cluster(s) are singletons whose parent is "
            "symmetry-ambiguous (no orientation-consistent neighbor)."
            if self.singleton_count
            else ""
        )
        # The controlling reliability number: how many of the tested edges would
        # be expected to link by chance alone. One chance link merges two
        # parents irreversibly, so the warning triggers on the expected count,
        # not the rate — a small rate over a dense graph is still unreliable.
        expected_chance_links = self.chance_link_probability * self.edges_tested
        if expected_chance_links >= 1.0:
            reliability_note = (
                f" WARNING: at this tolerance {self.chance_link_probability:.1%} of "
                f"unrelated grain pairs fall within the same-parent fingerprint, so "
                f"about {expected_chance_links:.0f} of the {self.edges_tested} tested "
                "edge(s) are expected to link by chance alone. One such link merges "
                "two parents irreversibly, so these groupings are unreliable — reduce "
                "tolerance_deg, or treat merged clusters as unresolved."
            )
        else:
            reliability_note = (
                f" At this tolerance {self.chance_link_probability:.1%} of unrelated "
                f"grain pairs would fall within the fingerprint, so fewer than one of "
                f"the {self.edges_tested} tested edge(s) is expected to link by chance."
            )
        return (
            f"Parent-grain reconstruction under orientation relationship "
            f"'{self.relationship_name}': {self.parent_labels.size} child grain(s) grouped "
            f"into {self.parent_count} parent(s) using {self.edges_linked} of "
            f"{self.edges_tested} adjacency edge(s) whose boundary misorientations matched "
            f"the same-parent fingerprint (full rotation, axis and angle) within "
            f"{self.tolerance_deg:.2f} deg. Residual of "
            f"each child to its assigned parent (best variant, child-symmetry-reduced): mean "
            f"{self.mean_deviation_deg:.3f} deg, max {self.max_deviation_deg:.3f} deg."
            f"{singleton_note}{reliability_note} Experimental surface: measured-data "
            "validation is still ahead; treat groupings as hypotheses at map scale."
        )


#: Sample count for the chance-link estimate. Fixed and seeded so the reported
#: probability is deterministic; 4096 resolves a ~0.3% rate to roughly a third
#: of its own value, which is enough to drive the reliability warning.
_CHANCE_SAMPLES = 4096
_CHANCE_SEED = 20260730


def _chance_link_probability(fingerprint: np.ndarray, tolerance_deg: float) -> float:
    """Probability that two unrelated grains fall within tolerance of the set.

    Estimated by scoring uniformly random misorientations against the
    fingerprint. This is a property of the relationship and the tolerance
    alone — not of the data — so it can be reported before any conclusion is
    drawn from the clustering.
    """

    generator = np.random.default_rng(_CHANCE_SEED)
    quaternions = generator.normal(size=(_CHANCE_SAMPLES, 4))
    quaternions /= np.linalg.norm(quaternions, axis=1)[:, None]
    w, x, y, z = quaternions.T
    matrices = np.empty((_CHANCE_SAMPLES, 3, 3), dtype=np.float64)
    matrices[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    matrices[:, 0, 1] = 2.0 * (x * y - z * w)
    matrices[:, 0, 2] = 2.0 * (x * z + y * w)
    matrices[:, 1, 0] = 2.0 * (x * y + z * w)
    matrices[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    matrices[:, 1, 2] = 2.0 * (y * z - x * w)
    matrices[:, 2, 0] = 2.0 * (x * z - y * w)
    matrices[:, 2, 1] = 2.0 * (y * z + x * w)
    matrices[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    distances = boundary_fingerprint_distances_deg(matrices, fingerprint)
    return float(np.count_nonzero(distances <= tolerance_deg) / _CHANCE_SAMPLES)


def _variant_descriptions(
    variant_matrices: np.ndarray, child_operators: np.ndarray
) -> np.ndarray:
    r"""Every description of a parent-to-child variant under child symmetry.

    A child of parent :math:`\mathbf{P}` through variant :math:`\mathbf{V}_k` is
    :math:`\mathbf{C} = \mathbf{P}\mathbf{V}_k^{\mathsf{T}}`, so
    :math:`\mathbf{C}^{\mathsf{T}}\mathbf{P} = \mathbf{V}_k`. The measured child
    orientation is only defined up to its own crystal symmetry, so the testable
    statement "grain ``j`` descends from parent ``P``" is that
    :math:`\mathbf{C}_j^{\mathsf{T}}\mathbf{P}` lies near the set
    :math:`\{S_c \mathbf{V}_k\}`, returned here deduplicated.
    """

    products = np.einsum(
        "aij,vjk->avik", child_operators, variant_matrices, optimize=True
    ).reshape(-1, 3, 3)
    quaternions = matrices_to_quaternions(products)
    pivot = np.argmax(np.abs(quaternions), axis=1)
    signs = np.sign(quaternions[np.arange(quaternions.shape[0]), pivot])
    keys = np.round(quaternions * signs[:, None], 8)
    _, unique_indices = np.unique(keys, axis=0, return_index=True)
    descriptions = np.ascontiguousarray(products[unique_indices])
    descriptions.setflags(write=False)
    return descriptions


def _parent_branch_operators(
    variant_matrices: np.ndarray,
    child_operators: np.ndarray,
    parent_operators: np.ndarray,
) -> np.ndarray:
    """Child operators ``R_r`` giving each distinct parent ``C R_r V_0`` of a child once.

    A child stored as ``C`` implies the parents ``C S_c V_0`` for every child
    operator. Two operators give the same parent exactly when they differ by an
    element of ``H = {S_c : V_0^T S_c V_0 in G_p}``, since then
    ``C S_c h V_0 = C S_c V_0 (V_0^T h V_0)``. One representative per coset
    ``S_c H`` remains — as many as the relationship has variants (24 for
    Kurdjumov-Sachs, 12 for Nishiyama-Wassermann, 3 for Bain) — taken as the
    first operator of each coset in operator order.
    """

    base = variant_matrices[0]
    conjugated = np.einsum("ji,ajk,kl->ail", base, child_operators, base, optimize=True)
    traces = np.einsum("aij,pij->ap", conjugated, parent_operators, optimize=True)
    in_subgroup = np.flatnonzero(np.any(traces > 3.0 - 1e-8, axis=1))
    subgroup = child_operators[in_subgroup]
    covered = np.zeros(child_operators.shape[0], dtype=bool)
    representatives: list[int] = []
    for index in range(child_operators.shape[0]):
        if covered[index]:
            continue
        representatives.append(index)
        coset = np.einsum("ij,hjk->hik", child_operators[index], subgroup, optimize=True)
        matches = np.einsum("hij,aij->ha", coset, child_operators, optimize=True) > 3.0 - 1e-8
        covered |= np.any(matches, axis=0)
    return np.ascontiguousarray(child_operators[np.asarray(representatives, dtype=np.int64)])


def _candidate_parents(
    cluster_children: np.ndarray,
    branch_operators: np.ndarray,
    base_variant: np.ndarray,
) -> np.ndarray:
    """``(n, v, 3, 3)`` parents ``C_i R_r V_0`` each member can descend from."""

    return np.asarray(
        np.einsum(
            "nij,rjk,kl->nril", cluster_children, branch_operators, base_variant, optimize=True
        ),
        dtype=np.float64,
    )


class _CandidateNeighbours:
    """Which members could descend from a candidate parent (k-d tree search).

    Member ``j`` supports candidate parent ``P`` when one of its own candidates
    lies within the tolerance of ``P`` modulo parent symmetry, i.e. of some
    ``P S_p``. Candidates are indexed with both quaternion signs; a query uses
    every parent-symmetric copy of ``P`` under the chord radius
    ``2 sin(tau / 4)``, the same test as ``angle <= tau`` for unit quaternions.
    Matches against more than one symmetric copy are counted once per grain.
    The relation is symmetric (``angle(P S, Q) = angle(Q S^T, P)``), which lets
    the vote remove a claimed group's support by searching from its members.
    """

    def __init__(
        self,
        candidates: np.ndarray,
        parent_operators: np.ndarray,
        tolerance_deg: float,
        *,
        block: int = 2048,
    ) -> None:
        from scipy.spatial import cKDTree

        self.member_count, self.branch_count = candidates.shape[:2]
        self.flat = candidates.reshape(-1, 3, 3)
        self.point_count = self.flat.shape[0]
        quaternions = matrices_to_quaternions(self.flat)
        self.tree = cKDTree(np.concatenate([quaternions, -quaternions], axis=0))
        self.parent_operators = parent_operators
        self.radius = 2.0 * np.sin(np.deg2rad(tolerance_deg) / 4.0) + 1e-12
        self.block = block

    def owner(self, points: np.ndarray) -> np.ndarray:
        return np.asarray(np.asarray(points, dtype=np.int64) // self.branch_count, dtype=np.int64)

    def _hits(self, queries: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(query index, tree index)`` of every point within the radius.

        A ball query per point is cheapest for a few queries; the dual-tree
        search has a fixed cost of milliseconds but wins on large batches.
        """

        if queries.shape[0] < 4096:
            neighbour_lists = self.tree.query_ball_point(
                queries, self.radius, return_sorted=False
            )
            lengths = np.fromiter(map(len, neighbour_lists), dtype=np.int64)
            total = int(lengths.sum())
            hit_index = np.fromiter(
                itertools.chain.from_iterable(neighbour_lists), dtype=np.int64, count=total
            )
            return np.repeat(np.arange(lengths.size, dtype=np.int64), lengths), hit_index
        from scipy.spatial import cKDTree

        hits = cKDTree(queries).sparse_distance_matrix(
            self.tree, self.radius, output_type="ndarray"
        )
        return hits["i"].astype(np.int64), hits["j"].astype(np.int64)

    def unique_pairs(self, points: np.ndarray, *, by_owner: bool) -> tuple[np.ndarray, np.ndarray]:
        """Unique pairs from searching around each candidate in ``points``.

        ``by_owner=False``: ``(query point, member)`` — the members supporting
        each queried candidate. ``by_owner=True``: ``(candidate, query owner)``
        — every candidate each queried point's member supports.
        """

        operator_count = self.parent_operators.shape[0]
        found: list[np.ndarray] = []
        for start in range(0, points.size, self.block):
            chunk = points[start : start + self.block]
            copies = np.einsum(
                "pij,sjk->psik", self.flat[chunk], self.parent_operators, optimize=True
            ).reshape(-1, 3, 3)
            query_index, hit_index = self._hits(matrices_to_quaternions(copies))
            if hit_index.size == 0:
                continue
            source = chunk[query_index // operator_count]
            target = hit_index % self.point_count
            if by_owner:
                found.append(np.unique(target * self.member_count + self.owner(source)))
            else:
                found.append(np.unique(source * self.member_count + self.owner(target)))
        if not found:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty
        keys = np.unique(np.concatenate(found))
        return keys // self.member_count, keys % self.member_count


def _vote_partition_cluster(
    cluster_children: np.ndarray,
    *,
    variant_matrices: np.ndarray,
    branch_operators: np.ndarray,
    parent_operators: np.ndarray,
    tolerance_deg: float,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split one connected cluster into groups a single parent can explain.

    Connectivity alone is not evidence of a shared parent. Two unrelated parent
    grains that happen to share one fingerprint-consistent boundary are joined
    by union-find into a cluster no single parent orientation explains, and on
    a dense grain graph that coincidence is common enough to dominate the error
    (see the reconstruction robustness study).

    The split is decided by agreement rather than by connectivity: every member
    proposes the parents it implies, each proposal is scored by how many members
    of the cluster could descend from it, and the best-supported proposal claims
    its supporters. Unexplained members repeat the vote, so a cluster spanning
    two parents separates into two groups while a genuine single-parent cluster
    is returned untouched.

    A measured child is known only up to its own symmetry: the map stores
    ``C S_c`` for an arbitrary child operator ``S_c``, so a member proposes
    every distinct parent ``C R_r V_0`` (see :func:`_parent_branch_operators`).
    Proposing ``C V_0`` alone was right only when the child happened to be
    stored on the branch ``P V_k^T``; on measured data it proposed a wrong
    parent for most members. Support is counted by a neighbour search over the
    candidate parents. Hits are consumed in batches so dense matches do not
    require storing a cluster-wide pair table.

    Returns ``(local_member_indices, seed_parent_matrix)`` per group.
    """

    member_count = cluster_children.shape[0]
    if member_count == 1:
        seed = cluster_children[0] @ branch_operators[0] @ variant_matrices[0]
        return [(np.zeros(1, dtype=np.int64), seed)]
    candidates = _candidate_parents(cluster_children, branch_operators, variant_matrices[0])
    neighbours = _CandidateNeighbours(candidates, parent_operators, tolerance_deg)
    every_point = np.arange(neighbours.point_count, dtype=np.int64)
    point_owner = neighbours.owner(every_point)
    # support[p]: how many members could descend from candidate p. Counted
    # once, then reduced by each claimed group's members, so the vote costs
    # about one neighbour search per candidate however many groups form.
    support = np.zeros(neighbours.point_count, dtype=np.int64)
    for start in range(0, neighbours.point_count, neighbours.block):
        batch = every_point[start : start + neighbours.block]
        pair_points, _ = neighbours.unique_pairs(batch, by_owner=False)
        support[batch] = np.bincount(pair_points - start, minlength=batch.size)

    branch_indices = np.arange(neighbours.branch_count, dtype=np.int64)
    members_per_batch = max(1, neighbours.block // neighbours.branch_count)
    alive = np.ones(member_count, dtype=bool)
    groups: list[tuple[np.ndarray, np.ndarray]] = []
    while np.any(alive):
        # Each member's own candidates include the parent it descends from, so
        # support is never empty and the loop always makes progress. Ties go
        # to the lowest candidate index (member order, then branch order).
        best = int(np.argmax(np.where(alive[point_owner], support, -1)))
        _, supporters = neighbours.unique_pairs(np.array([best], dtype=np.int64), by_owner=False)
        claimed = np.zeros(member_count, dtype=bool)
        claimed[supporters] = True
        claimed[point_owner[best]] = True
        claimed &= alive
        members = np.flatnonzero(claimed)
        groups.append((members, neighbours.flat[best]))
        alive &= ~claimed
        if np.any(alive):
            # Keep all candidates of a member in the same batch. Otherwise
            # two matching branches could subtract that member's vote twice.
            for start in range(0, members.size, members_per_batch):
                batch = members[start : start + members_per_batch]
                member_points = (batch[:, None] * neighbours.branch_count + branch_indices).ravel()
                supported, _ = neighbours.unique_pairs(member_points, by_owner=True)
                np.add.at(support, supported, -1)
    return groups


def _resolve_shared_members(
    groups: list[tuple[np.ndarray, np.ndarray]],
    cluster_children: np.ndarray,
    local_edges: np.ndarray,
    *,
    descriptions: np.ndarray,
    tolerance_deg: float,
    max_rounds: int = 20,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Give each member that several groups explain to its neighbours' group.

    Parents related by a symmetry-compatible boundary share child variants
    exactly — Sigma-3 annealing twins share six of the 24 Kurdjumov-Sachs
    variants — so a child grain on a shared variant is explained by both
    parents and its orientation cannot say which it came from. The vote hands
    every such grain to the best-supported group, which on a twinned austenite
    moves the twin's shared-variant blocks into the matrix grain (on the
    measured Collins et al. field, about a quarter of all child pixels).

    Orientation being silent, the tie is broken by spatial coherence, the
    argument MTEX's variant-graph and AZtecCrystal's grow-from-seed methods
    also rest on: an ambiguous member joins, among the groups that explain it,
    the one most of its neighbours currently belong to. Members only one group
    explains never move, a tie keeps the vote's choice, and rounds repeat until
    no member moves. A group left without members is dropped.
    """

    if len(groups) < 2:
        return groups
    member_count = cluster_children.shape[0]
    group_count = len(groups)
    seeds = np.stack([seed for _, seed in groups], axis=0)
    relative = np.einsum("nji,gjk->ngik", cluster_children, seeds, optimize=True)
    explained = (
        boundary_fingerprint_distances_deg(relative.reshape(-1, 3, 3), descriptions)
        .reshape(member_count, group_count)
        <= tolerance_deg
    )
    assignment = np.empty(member_count, dtype=np.int64)
    for group_index, (local_indices, _) in enumerate(groups):
        assignment[local_indices] = group_index
        explained[local_indices, group_index] = True
    ambiguous = np.flatnonzero(explained.sum(axis=1) > 1)
    if ambiguous.size == 0 or local_edges.shape[0] == 0:
        return groups
    both_ways = np.concatenate([local_edges, local_edges[:, ::-1]], axis=0)
    for _ in range(max_rounds):
        counts = np.zeros((member_count, group_count), dtype=np.int64)
        np.add.at(counts, (both_ways[:, 0], assignment[both_ways[:, 1]]), 1)
        candidate = np.where(explained[ambiguous], counts[ambiguous], -1)
        best = np.argmax(candidate, axis=1)
        current = assignment[ambiguous]
        improves = candidate[np.arange(ambiguous.size), best] > candidate[
            np.arange(ambiguous.size), current
        ]
        if not np.any(improves):
            break
        assignment[ambiguous[improves]] = best[improves]
    return [
        (np.flatnonzero(assignment == group_index), seeds[group_index])
        for group_index in range(group_count)
        if np.any(assignment == group_index)
    ]


def _child_operators(relationship: OrientationRelationship) -> np.ndarray:
    symmetry = relationship.child_phase.symmetry
    if symmetry is None:
        return np.eye(3, dtype=np.float64)[None, :, :]
    return np.asarray(symmetry.operators, dtype=np.float64)


def _member_deviations_deg(
    cluster_children: np.ndarray,
    parent_matrix: np.ndarray,
    *,
    variant_matrices: np.ndarray,
    operators: np.ndarray,
) -> np.ndarray:
    """Min-over-variants disorientation of each member to one parent estimate."""

    predicted = np.einsum("ij,lkj->lik", parent_matrix, variant_matrices, optimize=True)
    relative = np.einsum("nji,ljk->nlik", cluster_children, predicted, optimize=True)
    member_count, variant_count = relative.shape[:2]
    angles = np.degrees(
        _reduced_pair_disorientation_angles(relative.reshape(-1, 3, 3), operators, operators)
    ).reshape(member_count, variant_count)
    return np.asarray(np.min(angles, axis=1), dtype=np.float64)


def _refine_cluster_parent(
    cluster_children: np.ndarray,
    seed_parent: np.ndarray,
    *,
    variant_matrices: np.ndarray,
    branch_operators: np.ndarray,
    parent_operators: np.ndarray,
    block: int = 2048,
) -> np.ndarray:
    """Average every member's parent estimate around the seed (noise reduction).

    Each member contributes its candidate parents ``C_i R_r V_0 S_p`` — every
    parent its stored orientation can imply (see
    :func:`_parent_branch_operators`), in every parent-symmetric description;
    the candidate with the largest trace against the seed is that member's
    aligned parent estimate, and the quaternion eigen-mean of the aligned
    estimates is the refined parent. On exact data this reproduces the seed; on
    noisy data it averages the per-member noise instead of inheriting the first
    member's. Members are processed in blocks so the transient stays bounded.
    """

    member_count = cluster_children.shape[0]
    aligned = np.empty((member_count, 3, 3), dtype=np.float64)
    for start in range(0, member_count, block):
        stop = min(start + block, member_count)
        estimates = _candidate_parents(
            cluster_children[start:stop], branch_operators, variant_matrices[0]
        )
        # Crystal-symmetry equivalents of a crystal->specimen orientation act by
        # right multiplication: P' = P S_p.
        described = np.einsum(
            "nrij,bjk->nrbik", estimates, parent_operators, optimize=True
        ).reshape(stop - start, -1, 3, 3)
        scores = np.einsum("ncij,ij->nc", described, seed_parent, optimize=True)
        aligned[start:stop] = described[np.arange(stop - start), np.argmax(scores, axis=1)]
    quaternions = matrices_to_quaternions(aligned)
    scatter = quaternions.T @ quaternions
    eigenvalues, eigenvectors = np.linalg.eigh(scatter)
    mean_quaternion = eigenvectors[:, int(np.argmax(eigenvalues))]
    return Rotation(quaternion=mean_quaternion).as_matrix()


def _reconstruction_edges(
    child_orientations: OrientationSet,
    adjacency: ArrayLike,
    relationship: OrientationRelationship,
    tolerance_deg: float,
) -> np.ndarray:
    """The adjacency as validated edges, once the children and the tolerance are known valid."""

    if not _child_semantics_match(child_orientations, relationship):
        raise ValueError(
            "child_orientations must match the relationship child phase "
            "(or, for phase-less map data, carry the child point-group symmetry)."
        )
    if len(child_orientations) == 0:
        raise ValueError("reconstruct_parent_grains requires at least one child grain.")
    edges = grain_adjacency(adjacency, len(child_orientations))
    if not np.isfinite(tolerance_deg) or tolerance_deg <= 0.0:
        raise ValueError("tolerance_deg must be positive and finite.")
    return edges


def _linked_edges(
    edges: np.ndarray,
    child_matrices: np.ndarray,
    fingerprint: np.ndarray,
    tolerance_deg: float,
) -> np.ndarray:
    """Which boundaries look like two variants of one parent.

    The boundary misorientation must match the same-parent fingerprint as a *rotation*: axis and
    angle. Matching the angle alone is far too permissive: for a cubic-cubic relationship the
    intervariant angle spectrum covers so much of [0, 62] deg that a 3 deg angle-only window
    admits over half of all entirely unrelated boundaries, which merges distinct parents at map
    scale.
    """

    if not edges.shape[0]:
        return np.zeros(edges.shape[0], dtype=bool)
    # Crystal-frame boundary relative under the canonical crystal->specimen
    # orientation convention: M = C_i^T C_j.
    relative = np.einsum(
        "eji,ejk->eik",
        child_matrices[edges[:, 0]],
        child_matrices[edges[:, 1]],
        optimize=True,
    )
    # The fingerprint is closed under child symmetry on both sides, so the
    # raw relative is scored directly (no prior disorientation reduction).
    distance = boundary_fingerprint_distances_deg(relative, fingerprint)
    linked: np.ndarray = distance <= tolerance_deg
    return linked


def _connected_clusters(
    edges: np.ndarray, linked: np.ndarray, grain_count: int
) -> tuple[np.ndarray, np.ndarray]:
    """The clusters the linked edges join (union-find): their roots, and each grain's cluster."""

    parent = np.arange(grain_count, dtype=np.int64)

    def find(index: int) -> int:
        root = index
        while parent[root] != root:
            root = int(parent[root])
        while parent[index] != root:
            parent[index], index = root, int(parent[index])
        return root

    for edge_index in np.flatnonzero(linked):
        left_root = find(int(edges[edge_index, 0]))
        right_root = find(int(edges[edge_index, 1]))
        if left_root != right_root:
            parent[right_root] = left_root

    roots = np.array([find(int(index)) for index in range(grain_count)], dtype=np.int64)
    unique_roots, labels = np.unique(roots, return_inverse=True)
    return unique_roots, labels


@dataclass(frozen=True)
class _VariantModel:
    """The relationship's variants and the operators that a cluster's parent is voted with."""

    variant_matrices: np.ndarray
    operators: np.ndarray
    parent_operators: np.ndarray
    branch_operators: np.ndarray
    descriptions: np.ndarray
    tolerance_deg: float


def _cluster_parent_groups(
    members: np.ndarray,
    child_matrices: np.ndarray,
    edges: np.ndarray,
    grain_count: int,
    model: _VariantModel,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """The cluster's grains grouped by the parent they vote for, each with that seed parent.

    Connectivity proposes the cluster; single-parent consistency disposes. A cluster joined
    through a coincidental boundary is separated here, and grains that two groups both claim
    are settled by the boundaries inside the cluster.
    """

    groups = _vote_partition_cluster(
        child_matrices[members],
        variant_matrices=model.variant_matrices,
        branch_operators=model.branch_operators,
        parent_operators=model.parent_operators,
        tolerance_deg=model.tolerance_deg,
    )
    if len(groups) <= 1:
        return groups
    in_cluster = np.full(grain_count, -1, dtype=np.int64)
    in_cluster[members] = np.arange(members.size)
    local = in_cluster[edges] if edges.shape[0] else np.empty((0, 2), dtype=np.int64)
    local = local[np.all(local >= 0, axis=1)] if local.size else local
    return _resolve_shared_members(
        groups,
        child_matrices[members],
        local,
        descriptions=model.descriptions,
        tolerance_deg=model.tolerance_deg,
    )


def reconstruct_parent_grains(
    child_orientations: OrientationSet,
    adjacency: ArrayLike,
    relationship: OrientationRelationship,
    *,
    tolerance_deg: float = 3.0,
    provenance: ProvenanceRecord | None = None,
) -> ParentGrainReconstructionResult:
    """Group child grains into parents and estimate each parent orientation.

    Purpose: the map-scale reconstruction step — decides which neighboring
    product grains descend from one parent grain and what that parent's
    orientation was, using only the orientation relationship (no parent phase
    retained in the microstructure required).

    Algorithm, in two stages: connectivity proposes, consistency disposes.

    First, an adjacency edge links two child grains when their boundary
    misorientation ``M = C_i^T C_j`` lies within ``tolerance_deg`` of the
    same-parent fingerprint ``G_c (R G_p R^T) G_c`` (see
    ``intervariant_boundary_fingerprint``) — the full rotation is matched,
    axis and angle, since a same-variant pair contributes the identity and a
    distinct-variant pair contributes ``V_i V_j^T``. Union-find over linked
    edges yields candidate clusters.

    Connectivity alone is not sufficient evidence, because two unrelated
    parents can share a boundary that genuinely lies inside the fingerprint —
    no edge test can reject those, and on a dense grain graph they are common
    enough to dominate the error (``chance_link_probability`` reports how
    common). Each candidate cluster is therefore split by agreement: every
    member proposes the parent it implies, each proposal is scored by how many
    members it explains (``C_j^T P`` near the variant-description set), and the
    best-supported proposal claims its supporters; unexplained members repeat
    the vote. A cluster spanning two parents separates, while a genuine
    single-parent cluster is returned whole.

    Each resulting group's winning proposal then seeds a quaternion-eigen-mean
    refinement over its members, and per-grain residuals to the refined parent
    are reported.

    Inputs: child grain-mean orientations (phase must match the
    relationship's child phase), an ``(m, 2)`` integer adjacency array of
    child indices, the nominal relationship, and the edge tolerance.

    Output: a ``ParentGrainReconstructionResult`` (see its ``describe()``).
    Provenance is taken from the caller, the child observations, or the
    nominal relationship, in that order.
    """

    edges = _reconstruction_edges(child_orientations, adjacency, relationship, tolerance_deg)
    grain_count = len(child_orientations)

    child_matrices = child_orientations.as_matrices()
    operators = _child_operators(relationship)
    parent_symmetry = relationship.parent_phase.symmetry
    parent_operators = (
        parent_symmetry.operators
        if parent_symmetry is not None
        else np.eye(3, dtype=np.float64)[None, :, :]
    )
    fingerprint = intervariant_boundary_fingerprint(relationship)
    linked = _linked_edges(edges, child_matrices, fingerprint, tolerance_deg)
    unique_roots, labels = _connected_clusters(edges, linked, grain_count)

    variants = relationship.generate_variants()
    variant_matrices = np.stack(
        [variant.parent_to_child_rotation.as_matrix() for variant in variants], axis=0
    )
    model = _VariantModel(
        variant_matrices=variant_matrices,
        operators=operators,
        parent_operators=parent_operators,
        # Computed in the original order: the descriptions, then the branch operators.
        descriptions=_variant_descriptions(variant_matrices, operators),
        branch_operators=_parent_branch_operators(variant_matrices, operators, parent_operators),
        tolerance_deg=tolerance_deg,
    )
    final_labels = np.empty(grain_count, dtype=np.int64)
    deviations = np.empty(grain_count, dtype=np.float64)
    parent_list: list[np.ndarray] = []
    size_list: list[int] = []
    for cluster in range(unique_roots.size):
        members = np.flatnonzero(labels == cluster)
        groups = _cluster_parent_groups(members, child_matrices, edges, grain_count, model)
        for local_indices, seed_parent in groups:
            group_members = members[local_indices]
            group_children = child_matrices[group_members]
            refined = _refine_cluster_parent(
                group_children,
                seed_parent,
                variant_matrices=variant_matrices,
                branch_operators=model.branch_operators,
                parent_operators=parent_operators,
            )
            final_labels[group_members] = len(parent_list)
            parent_list.append(refined)
            size_list.append(int(local_indices.size))
            deviations[group_members] = _member_deviations_deg(
                group_children,
                refined,
                variant_matrices=variant_matrices,
                operators=operators,
            )
    parent_matrices = np.stack(parent_list, axis=0)
    sizes = np.asarray(size_list, dtype=np.int64)
    labels = final_labels

    parent_phase = relationship.parent_phase
    source = provenance or child_orientations.provenance or relationship.provenance
    parent_set = OrientationSet.from_matrices(
        parent_matrices,
        crystal_frame=parent_phase.crystal_frame,
        specimen_frame=child_orientations.specimen_frame,
        symmetry=parent_phase.symmetry,
        phase=parent_phase,
        provenance=source,
    )
    return ParentGrainReconstructionResult(
        relationship_name=relationship.name,
        parent_labels=labels.astype(np.int64),
        parent_orientations=parent_set,
        per_grain_deviation_deg=deviations,
        cluster_sizes=sizes,
        edges_tested=int(edges.shape[0]),
        edges_linked=int(np.count_nonzero(linked)),
        tolerance_deg=float(tolerance_deg),
        chance_link_probability=_chance_link_probability(fingerprint, float(tolerance_deg)),
        provenance=source,
    )


def _child_semantics_match(
    child_orientations: OrientationSet, relationship: OrientationRelationship
) -> bool:
    if phases_semantically_match(child_orientations.phase, relationship.child_phase):
        return True
    child_symmetry = relationship.child_phase.symmetry
    return (
        child_orientations.phase is None
        and child_orientations.symmetry is not None
        and child_symmetry is not None
        and normalize_point_group_symbol(child_orientations.symmetry.point_group)
        == normalize_point_group_symbol(child_symmetry.point_group)
    )


def reconstruct_parent_grains_from_graph(
    graph: GrainGraph,
    relationship: OrientationRelationship,
    *,
    tolerance_deg: float = 3.0,
    provenance: ProvenanceRecord | None = None,
) -> ParentGrainReconstructionResult:
    """Reconstruct parent grains directly from an EBSD grain graph.

    Purpose: the map-facing entry point — takes the ``GrainGraph`` produced by
    ``GrainSegmentation.grain_graph()``, uses each grain's mean orientation as
    the child orientation and each graph edge as adjacency, and runs
    ``reconstruct_parent_grains``. Result rows follow ``graph.node_grain_ids``
    order, and the returned ``grain_ids`` field records that mapping.

    Inputs: a grain graph over the transformed (child) phase and the nominal
    orientation relationship; the map's orientations must carry the child
    phase, or a symmetry whose point group matches it.

    Output: a ``ParentGrainReconstructionResult`` with ``grain_ids`` set.
    """

    segmentation = graph.segmentation
    means = segmentation.grain_mean_orientations()
    grain_ids = np.asarray(graph.node_grain_ids, dtype=np.int64)
    children = OrientationSet.from_orientations(
        [means[int(grain_id)] for grain_id in grain_ids]
    )
    node_index = {int(grain_id): index for index, grain_id in enumerate(grain_ids)}
    adjacency = np.asarray(
        [
            [node_index[int(edge.left_grain_id)], node_index[int(edge.right_grain_id)]]
            for edge in graph.edges
        ],
        dtype=np.int64,
    ).reshape(-1, 2)
    result = reconstruct_parent_grains(
        children,
        adjacency,
        relationship,
        tolerance_deg=tolerance_deg,
        provenance=provenance or graph.provenance or segmentation.crystal_map.provenance,
    )
    return ParentGrainReconstructionResult(
        relationship_name=result.relationship_name,
        parent_labels=result.parent_labels,
        parent_orientations=result.parent_orientations,
        per_grain_deviation_deg=result.per_grain_deviation_deg,
        cluster_sizes=result.cluster_sizes,
        edges_tested=result.edges_tested,
        edges_linked=result.edges_linked,
        tolerance_deg=result.tolerance_deg,
        chance_link_probability=result.chance_link_probability,
        grain_ids=grain_ids,
        provenance=result.provenance,
    )
