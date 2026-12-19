"""Screen parent-grain reconstruction against a measured austenite map.

Data
----
Collins et al., supplementary material v1, Zenodo record 10469461
(https://zenodo.org/records/10469461), CC BY 4.0. ``Supplementary Material.zip``
is 189,020,902 bytes with MD5 ``561b75a0e197ac48e6f4c5fdad94d740``. Its
``1. EBSD/Surface/GOI`` folder holds three CTF maps of one SA-540 field:

- ``SA540_surface_GOI_true-austenite.ctf``: austenite measured at temperature
  (1 um step), the physical reference;
- ``SA540_surface_GOI_child.ctf``: the room-temperature BCC product (0.3 um);
- ``SA540_surface_GOI_reconstructed.ctf``: the AZtecCrystal 3.1 reconstruction
  of the same child map, phase 3 ("Austenite", qualifier "AZtecCrystal").

The data are not committed. Download and unpack the archive, then pass the GOI
folder::

    python scripts/screen_measured_parent_reconstruction.py "<unpacked>/1. EBSD/Surface/GOI"

What it reports
---------------
The three largest grains of the measured parent and of the AZtecCrystal map,
and their disorientations, which measure external agreement. Then PyTex's
grain-graph reconstruction from the child map with nominal Kurdjumov-Sachs and
Nishiyama-Wassermann relationships, and with a relationship refined from the
child boundaries, each compared with the nearest measured and AZtecCrystal
parent grain. This nearest-orientation screen does not establish grain shapes.
The optional ``--registration`` JSON supplies independently identified pairs
of child and reference landmarks (physical X/Y coordinates in micrometres)
for ``measured_parent`` and ``external_agreement``. Each entry contains
``child_landmarks_um`` and ``reference_landmarks_um`` arrays. The additional
output reports translation residuals, overlap, assignment agreement, and
orientation differences separately for each reference. Set each entry's
optional quality_limits before scoring. Without limits the results remain
unqualified diagnostics.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from pytex import (
    CrystalMap,
    FrameDomain,
    Handedness,
    Lattice,
    Orientation,
    OrientationSet,
    Phase,
    ReferenceFrame,
    SymmetrySpec,
)
from pytex.adapters import read_ctf
from pytex.core import OrientationRelationship
from pytex.ebsd import GrainGraph, GrainSegmentation
from pytex.experimental import reconstruct_parent_grains_from_graph
from pytex.experimental.or_refinement import refine_orientation_relationship_from_boundaries

MEASURED = "SA540_surface_GOI_true-austenite.ctf"
CHILD = "SA540_surface_GOI_child.ctf"
EXTERNAL = "SA540_surface_GOI_reconstructed.ctf"

_PARENT_FRAME = ReferenceFrame(
    name="austenite", domain=FrameDomain.CRYSTAL, axes=("a", "b", "c"), handedness=Handedness.RIGHT
)
_CHILD_FRAME = ReferenceFrame(
    name="ferrite", domain=FrameDomain.CRYSTAL, axes=("a", "b", "c"), handedness=Handedness.RIGHT
)
_SPECIMEN = ReferenceFrame(
    name="specimen", domain=FrameDomain.SPECIMEN, axes=("x", "y", "z"), handedness=Handedness.RIGHT
)
AUSTENITE = Phase(
    "austenite",
    lattice=Lattice(3.66, 3.66, 3.66, 90, 90, 90, crystal_frame=_PARENT_FRAME),
    symmetry=SymmetrySpec.from_point_group("m-3m", reference_frame=_PARENT_FRAME),
    crystal_frame=_PARENT_FRAME,
)
FERRITE = Phase(
    "ferrite",
    lattice=Lattice(2.866, 2.866, 2.866, 90, 90, 90, crystal_frame=_CHILD_FRAME),
    symmetry=SymmetrySpec.from_point_group("m-3m", reference_frame=_CHILD_FRAME),
    crystal_frame=_CHILD_FRAME,
)


def phase_map(path: Path, phase_id: int, phase: Phase) -> CrystalMap:
    """One phase of a CTF map, re-expressed in that phase's crystal frame."""

    crystal_map = read_ctf(path).crystal_map
    keep = np.asarray(crystal_map.phase_id_array) == phase_id
    print(f"{path.name}: {keep.sum()} of {keep.size} indexed points in phase {phase_id}")
    orientations = OrientationSet.from_quaternions(
        np.asarray(crystal_map.orientations.quaternions)[keep],
        crystal_frame=phase.crystal_frame,
        specimen_frame=_SPECIMEN,
        phase=phase,
    )
    return CrystalMap(
        coordinates=np.asarray(crystal_map.coordinates)[keep],
        orientations=orientations,
        map_frame=_SPECIMEN,
        step_sizes=crystal_map.step_sizes,
    )


def largest_grains(
    segmentation: GrainSegmentation, means: Mapping[int, Orientation], label: str, top: int = 3
) -> list[Orientation]:
    """Mean orientations of the largest grains at a 5 degree threshold."""

    labels = np.asarray(segmentation.labels)
    ids, counts = np.unique(labels, return_counts=True)
    grains = []
    for index in np.argsort(counts)[::-1][:top]:
        print(f"  {label} grain {int(ids[index])}: {counts[index] / labels.size:.1%} of points")
        grains.append(means[int(ids[index])])
    return grains


def disorientation_deg(left: Orientation, right: Orientation) -> float:
    pair = OrientationSet.from_orientations([left]).misorientation_angles_to(
        OrientationSet.from_orientations([right])
    )
    return float(np.degrees(pair[0, 0]))


@dataclass(frozen=True)
class QualityLimits:
    """Independent criteria for registration fit and scored support."""

    max_residual_um: float
    min_overlap_fraction: float
    min_assignment_fraction: float

    def __post_init__(self) -> None:
        for value in asdict(self).values():
            if type(value) not in (int, float) or not np.isfinite(value):
                raise ValueError("Quality limits must be finite numbers.")
        if self.max_residual_um < 0:
            raise ValueError("max_residual_um must be nonnegative.")
        if not (0 < self.min_overlap_fraction <= 1 and 0 < self.min_assignment_fraction <= 1):
            raise ValueError("Coverage limits must lie in (0, 1].")


@dataclass(frozen=True)
class RegisteredReference:
    """One reference sampled on indexed child points, with -1 for missing cells."""

    labels: np.ndarray
    orientations: Mapping[int, Orientation]
    translation_um: np.ndarray
    landmark_residuals_um: np.ndarray
    quality_limits: QualityLimits | None = None


def register_reference(
    child_coordinates: np.ndarray,
    reference: GrainSegmentation,
    orientations: Mapping[int, Orientation],
    *,
    child_landmarks_um: Sequence[Sequence[float]],
    reference_landmarks_um: Sequence[Sequence[float]],
    quality_limits: Mapping[str, float] | None = None,
) -> RegisteredReference:
    """Fit reference-to-child translation and sample occupied physical cells.

    The landmarks must be identified using spatial evidence. Both maps must
    already share axes, units and specimen-orientation conventions.
    """

    child_landmarks = np.asarray(child_landmarks_um, dtype=float)
    reference_landmarks = np.asarray(reference_landmarks_um, dtype=float)
    if (
        child_landmarks.shape != reference_landmarks.shape
        or child_landmarks.ndim != 2
        or child_landmarks.shape[1] != 2
        or not np.all(np.isfinite(child_landmarks))
        or not np.all(np.isfinite(reference_landmarks))
        or np.unique(child_landmarks, axis=0).shape[0] < 2
        or np.unique(reference_landmarks, axis=0).shape[0] < 2
    ):
        raise ValueError("Provide at least two distinct, paired finite X/Y landmarks per map.")
    offsets = child_landmarks - reference_landmarks
    translation = offsets.mean(axis=0)
    residuals = np.linalg.norm(offsets - translation, axis=1)

    crystal_map = reference.crystal_map
    steps = crystal_map.step_sizes
    if steps is None or len(steps) != 2 or not np.all(np.isfinite(steps)) or min(steps) <= 0:
        raise ValueError("Registered scoring requires two finite positive reference scan steps.")
    coordinates = crystal_map.coordinates
    origin = coordinates.min(axis=0)
    lattice = (coordinates - origin) / steps
    reference_cells = np.rint(lattice).astype(np.int64)
    if not np.allclose(lattice, reference_cells, atol=1e-5, rtol=0):
        raise ValueError("Reference points must lie on the declared rectangular lattice.")
    cell_labels = dict(zip(map(tuple, reference_cells), reference.labels, strict=True))
    if len(cell_labels) != len(reference.labels):
        raise ValueError("Reference has duplicate lattice cells.")

    # A point belongs to its containing half-open reference cell. A hole has
    # no label, even when a different indexed cell is nearby.
    child_lattice = (child_coordinates - translation - origin) / steps
    child_cells = np.floor(child_lattice + 0.5).astype(np.int64)
    labels = np.array([cell_labels.get(tuple(cell), -1) for cell in child_cells], dtype=np.int64)
    limits = QualityLimits(**quality_limits) if quality_limits is not None else None
    return RegisteredReference(labels, orientations, translation, residuals, limits)


def _same_label_pairs(counts: np.ndarray) -> int:
    return int(np.sum(counts * (counts - 1) // 2))


def score_reference(
    labels: np.ndarray, orientations: Mapping[int, Orientation], reference: RegisteredReference
) -> dict:
    """Score label partitions and orientation differences on the indexed overlap."""

    if labels.ndim != 1 or labels.shape != reference.labels.shape:
        raise ValueError("Predicted and registered labels must align to the same child points.")
    reference_covered = reference.labels >= 0
    scored = reference_covered & (labels >= 0)
    predicted, observed = labels[scored], reference.labels[scored]
    pairs, counts = np.unique(np.column_stack((predicted, observed)), axis=0, return_counts=True)
    common_pairs = _same_label_pairs(counts)
    predicted_pairs = _same_label_pairs(np.unique(predicted, return_counts=True)[1])
    reference_pairs = _same_label_pairs(np.unique(observed, return_counts=True)[1])
    angles = np.repeat(
        [disorientation_deg(orientations[a], reference.orientations[b]) for a, b in pairs], counts
    )
    overlap_count = int(reference_covered.sum())
    scored_count = int(scored.sum())
    overlap = overlap_count / labels.size if labels.size else None
    assignment = scored_count / overlap_count if overlap_count else None
    residual = float(np.max(reference.landmark_residuals_um))
    limits = reference.quality_limits
    flags = []
    if not scored_count:
        flags.append("no_scored_points")
    if limits is None:
        flags.append("limits_unspecified")
    else:
        if not np.isfinite(residual) or residual > limits.max_residual_um:
            flags.append("excess_landmark_residual")
        if overlap is None or overlap < limits.min_overlap_fraction:
            flags.append("low_reference_overlap")
        if assignment is None or assignment < limits.min_assignment_fraction:
            flags.append("low_assignment_coverage")
    return {
        "support": {
            "reference_overlap_fraction": overlap,
            "assigned_fraction_of_overlap": assignment,
            "max_residual_um": residual,
            "quality_limits": asdict(limits) if limits is not None else None,
            "qualified": not flags,
            "flags": flags,
        },
        "indexed_child_points": int(labels.size),
        "reference_overlap_points": overlap_count,
        "scored_points": scored_count,
        "partition_pair_precision": common_pairs / predicted_pairs if predicted_pairs else None,
        "partition_pair_recall": common_pairs / reference_pairs if reference_pairs else None,
        "orientation_difference_deg": (
            {
                "mean": float(angles.mean()),
                "median": float(np.median(angles)),
                "p95": float(np.percentile(angles, 95)),
            }
            if angles.size else None
        ),
    }


def report_reconstruction(
    label: str,
    graph: GrainGraph,
    labels: np.ndarray,
    relationship: OrientationRelationship,
    tolerances: Sequence[float],
    measured: list[Orientation],
    external: list[Orientation],
    references: Mapping[str, RegisteredReference],
) -> None:
    for tolerance in tolerances:
        result = reconstruct_parent_grains_from_graph(
            graph,
            relationship,
            tolerance_deg=tolerance,
        )
        parent_of = dict(
            zip(
                np.asarray(result.grain_ids).tolist(),
                np.asarray(result.parent_labels).tolist(),
                strict=True,
            )
        )
        pixel_parent = np.array([parent_of.get(int(grain), -1) for grain in labels])
        parents, pixels = np.unique(pixel_parent[pixel_parent >= 0], return_counts=True)
        rows = []
        for index in np.argsort(pixels)[::-1][:3]:
            orientation = result.parent_orientations[int(parents[index])]
            nearest_measured = min(disorientation_deg(orientation, m) for m in measured)
            nearest_external = min(disorientation_deg(orientation, e) for e in external)
            rows.append(
                f"{pixels[index] / labels.size:.1%} of child points: measured "
                f"{nearest_measured:.2f}, AZtecCrystal {nearest_external:.2f}"
            )
        print(
            f"  {label}, tolerance {tolerance:.1f} deg: {len(parents)} parents, "
            f"{result.edges_linked}/{result.edges_tested} edges linked"
        )
        for row in rows:
            print(f"      {row}")
        if references:
            orientations = {
                int(parent): result.parent_orientations[int(parent)] for parent in parents
            }
            scores = {
                name: score_reference(pixel_parent, orientations, reference)
                for name, reference in references.items()
            }
            print(f"    Registered scores {json.dumps(scores)}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("goi_folder", type=Path, help="The unpacked '1. EBSD/Surface/GOI' folder.")
    parser.add_argument("--registration", type=Path, help="Paired physical X/Y landmarks JSON.")
    args = parser.parse_args(argv)
    folder: Path = args.goi_folder

    print("== Measured austenite")
    measured_seg = phase_map(folder / MEASURED, 1, AUSTENITE).segment_grains(
        max_misorientation_deg=5.0
    )
    measured_means = measured_seg.grain_mean_orientations()
    measured = largest_grains(measured_seg, measured_means, "measured")
    print("== AZtecCrystal reconstruction")
    external_seg = phase_map(folder / EXTERNAL, 3, AUSTENITE).segment_grains(
        max_misorientation_deg=5.0
    )
    external_means = external_seg.grain_mean_orientations()
    external = largest_grains(external_seg, external_means, "AZtecCrystal")
    print("== External agreement (degrees)")
    for index, grain in enumerate(external):
        nearest = min(disorientation_deg(grain, m) for m in measured)
        print(f"  AZtecCrystal grain #{index} to nearest measured grain: {nearest:.2f}")

    print("== PyTex reconstruction from the child map")
    child = phase_map(folder / CHILD, 2, FERRITE)
    references: dict[str, RegisteredReference] = {}
    if args.registration is not None:
        landmarks = json.loads(args.registration.read_text(encoding="utf-8"))
        for name, reference, means in (
            ("measured_parent", measured_seg, measured_means),
            ("external_agreement", external_seg, external_means),
        ):
            matched = register_reference(child.coordinates, reference, means, **landmarks[name])
            references[name] = matched
            shift = matched.translation_um.tolist()
            print(f"  {name} reference-to-child translation (um): {shift}")
            print(f"  {name} landmark residuals (um): {matched.landmark_residuals_um.tolist()}")
    segmentation = child.segment_grains(max_misorientation_deg=3.0)
    graph = segmentation.grain_graph()
    labels = np.asarray(segmentation.labels)
    print(f"  {len(graph.node_grain_ids)} child grains, {len(graph.edges)} boundaries")
    tolerances = (2.0, 3.0, 4.0, 5.0)
    builders: dict[str, Callable[..., OrientationRelationship]] = {
        "nominal Kurdjumov-Sachs": OrientationRelationship.from_kurdjumov_sachs_correspondence,
        "nominal Nishiyama-Wassermann": (
            OrientationRelationship.from_nishiyama_wassermann_correspondence
        ),
    }
    for label, builder in builders.items():
        relationship = builder(parent_phase=AUSTENITE, child_phase=FERRITE)
        report_reconstruction(
            label, graph, labels, relationship, tolerances, measured, external, references
        )

    # Refine from boundaries the nominal KS reconstruction places inside one parent.
    ks = OrientationRelationship.from_kurdjumov_sachs_correspondence(
        parent_phase=AUSTENITE, child_phase=FERRITE
    )
    means = segmentation.grain_mean_orientations()
    grain_ids = np.asarray(graph.node_grain_ids)
    children = OrientationSet.from_orientations([means[int(g)] for g in grain_ids])
    node = {int(g): i for i, g in enumerate(grain_ids)}
    edges = np.array(
        [[node[int(e.left_grain_id)], node[int(e.right_grain_id)]] for e in graph.edges]
    )
    first_pass = np.asarray(
        reconstruct_parent_grains_from_graph(graph, ks, tolerance_deg=5.0).parent_labels
    )
    same_parent = edges[first_pass[edges[:, 0]] == first_pass[edges[:, 1]]]
    refinement = refine_orientation_relationship_from_boundaries(children, same_parent, ks)
    print(
        f"  refined from {len(same_parent)} boundaries: mean distance "
        f"{refinement.initial_mean_distance_deg:.2f} -> {refinement.refined_mean_distance_deg:.2f}"
        f" deg, rotation update {refinement.rotation_update_deg:.2f} deg"
    )
    report_reconstruction(
        "refined",
        graph,
        labels,
        refinement.relationship,
        tolerances,
        measured,
        external,
        references,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
