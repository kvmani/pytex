"""Crystal maps and their analysis: neighbour graphs, segmentation, grains and boundaries.

The implementation lives in private part modules (``_map_helpers``,
``_map_values``, ``_map_segmentation``, ``_crystal_map``); this module is the
stable import path and declares the public surface in ``__all__``.
"""

from __future__ import annotations

from pytex.ebsd._crystal_map import CrystalMap
from pytex.ebsd._map_segmentation import GrainSegmentation
from pytex.ebsd._map_values import (
    CoordinateNeighborGraph,
    CrystalMapPhase,
    FittedEllipse,
    Grain,
    GrainBoundaryNetwork,
    GrainBoundarySegment,
    GrainGraph,
    GrainGraphEdge,
    TextureReport,
)

__all__ = [
    "CoordinateNeighborGraph",
    "CrystalMap",
    "CrystalMapPhase",
    "FittedEllipse",
    "Grain",
    "GrainBoundaryNetwork",
    "GrainBoundarySegment",
    "GrainGraph",
    "GrainGraphEdge",
    "GrainSegmentation",
    "TextureReport",
]
