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
parent grain. The comparison is by orientation only: the maps are not
registered pixel to pixel, so it bounds orientation recovery and says nothing
yet about parent grain shapes.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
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


def largest_grains(crystal_map: CrystalMap, label: str, top: int = 3) -> list[Orientation]:
    """Mean orientations of the largest grains at a 5 degree threshold."""

    segmentation = crystal_map.segment_grains(max_misorientation_deg=5.0)
    labels = np.asarray(segmentation.labels)
    ids, counts = np.unique(labels, return_counts=True)
    means = segmentation.grain_mean_orientations()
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


def report_reconstruction(
    label: str,
    graph: object,
    labels: np.ndarray,
    relationship: OrientationRelationship,
    tolerances: Sequence[float],
    measured: list[Orientation],
    external: list[Orientation],
) -> None:
    for tolerance in tolerances:
        result = reconstruct_parent_grains_from_graph(
            graph,  # type: ignore[arg-type]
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("goi_folder", type=Path, help="The unpacked '1. EBSD/Surface/GOI' folder.")
    args = parser.parse_args(argv)
    folder: Path = args.goi_folder

    print("== Measured austenite")
    measured = largest_grains(phase_map(folder / MEASURED, 1, AUSTENITE), "measured")
    print("== AZtecCrystal reconstruction")
    external = largest_grains(phase_map(folder / EXTERNAL, 3, AUSTENITE), "AZtecCrystal")
    print("== External agreement (degrees)")
    for index, grain in enumerate(external):
        nearest = min(disorientation_deg(grain, m) for m in measured)
        print(f"  AZtecCrystal grain #{index} to nearest measured grain: {nearest:.2f}")

    print("== PyTex reconstruction from the child map")
    child = phase_map(folder / CHILD, 2, FERRITE)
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
        report_reconstruction(label, graph, labels, relationship, tolerances, measured, external)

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
        "refined", graph, labels, refinement.relationship, tolerances, measured, external
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
