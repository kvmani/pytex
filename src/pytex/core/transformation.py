"""Orientation relationships, transformation variants and their analysis.

Parallel plane and direction correspondences, variant enumeration,
intervariant misorientations and boundary fingerprints, deviation from an
ideal relationship, fitting a relationship to measured pairs, and parallelism
searches.

The implementation lives in private part modules (``_or_indices``, ``_or_model``,
``_or_fitting``, ``_or_characterization``, ``_or_variants``); this module is the
stable import path and declares the public surface in ``__all__``.
"""

from __future__ import annotations

from pytex.core._or_characterization import (
    DEFAULT_OR_TOLERANCE_DEG,
    ORCharacterizationReport,
    ORParallelismStatement,
    ParallelismMatch,
    ParallelismReport,
    RationalizedORResult,
    characterize_orientation_relationship,
    describe_orientation_relationship,
    find_parallel_directions,
    find_parallel_planes,
    orientation_relationship_from_euler,
    variant_close_packed_groups,
)
from pytex.core._or_fitting import (
    ORDeviationReport,
    OrientationRelationshipFitReport,
    fit_orientation_relationship,
    or_deviation,
)
from pytex.core._or_indices import (
    DEFAULT_RATIONALIZATION_MAX_INDEX,
    DirectionCorrespondence,
    PlaneCorrespondence,
)
from pytex.core._or_model import (
    DeformationGradientReport,
    IntervariantMisorientation,
    OrientationRelationship,
    PhaseTransformationRecord,
    TransformationVariant,
)
from pytex.core._or_variants import (
    VariantCorrespondenceRow,
    VariantCorrespondenceTable,
    VariantPoleFigure,
    boundary_fingerprint_distances_deg,
    intervariant_boundary_fingerprint,
    intervariant_misorientation_angles_deg,
    intervariant_misorientations,
    map_direction_across_variants,
    map_plane_across_variants,
    variant_correspondence_table,
    variant_pole_figure,
)

__all__ = [
    "DEFAULT_OR_TOLERANCE_DEG",
    "DEFAULT_RATIONALIZATION_MAX_INDEX",
    "DeformationGradientReport",
    "DirectionCorrespondence",
    "IntervariantMisorientation",
    "ORCharacterizationReport",
    "ORDeviationReport",
    "ORParallelismStatement",
    "OrientationRelationship",
    "OrientationRelationshipFitReport",
    "ParallelismMatch",
    "ParallelismReport",
    "PhaseTransformationRecord",
    "PlaneCorrespondence",
    "RationalizedORResult",
    "TransformationVariant",
    "VariantCorrespondenceRow",
    "VariantCorrespondenceTable",
    "VariantPoleFigure",
    "boundary_fingerprint_distances_deg",
    "characterize_orientation_relationship",
    "describe_orientation_relationship",
    "find_parallel_directions",
    "find_parallel_planes",
    "fit_orientation_relationship",
    "intervariant_boundary_fingerprint",
    "intervariant_misorientation_angles_deg",
    "intervariant_misorientations",
    "map_direction_across_variants",
    "map_plane_across_variants",
    "or_deviation",
    "orientation_relationship_from_euler",
    "variant_close_packed_groups",
    "variant_correspondence_table",
    "variant_pole_figure",
]
