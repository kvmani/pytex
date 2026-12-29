"""Diffraction geometry, kinematic spots and patterns, and pattern indexing.

The implementation lives in private part modules: ``_diffraction_geometry``,
``_diffraction_patterns``, ``_diffraction_simulation`` and
``_diffraction_indexing``. Every public name is importable from here.
"""

from __future__ import annotations

from pytex.diffraction._diffraction_geometry import DetectorAcceptanceMask, DiffractionGeometry
from pytex.diffraction._diffraction_indexing import estimate_zone_axis, index_saed_pattern
from pytex.diffraction._diffraction_patterns import (
    DetectedSpotCluster,
    DiffractionPattern,
    FamilyIndexingReport,
    IndexingCandidate,
    KinematicSpot,
    OrientationIndexingCandidate,
    OrientationRefinementResult,
    ReflectionFamily,
    SpotAssignment,
)
from pytex.diffraction._diffraction_simulation import KinematicSimulation

__all__ = [
    "DetectedSpotCluster",
    "DetectorAcceptanceMask",
    "DiffractionGeometry",
    "DiffractionPattern",
    "FamilyIndexingReport",
    "IndexingCandidate",
    "KinematicSimulation",
    "KinematicSpot",
    "OrientationIndexingCandidate",
    "OrientationRefinementResult",
    "ReflectionFamily",
    "SpotAssignment",
    "estimate_zone_axis",
    "index_saed_pattern",
]
