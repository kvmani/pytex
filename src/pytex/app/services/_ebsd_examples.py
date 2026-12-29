"""The EBSD panel's runnable examples, in the order the panel offers them.

Private part of :mod:`pytex.app.services.ebsd`, which imports it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pytex.app.registry import (
    REGISTRY,
    ExampleScenario,
)

if TYPE_CHECKING:
    pass


REGISTRY.add_examples(
    (
        ExampleScenario(
            id="ebsd.example.scan_summary",
            title="What is in this scan",
            panel="ebsd",
            summary="Points, grid, phases, indexing quality and microstructure, in one page.",
            teaches=(
                "The page of numbers that decides whether a map is worth reading, and the "
                "habit of looking at it first. Three questions are answered together and are "
                "usually asked apart. Is the *step* small enough for the microstructure - a "
                "scan whose grains are three pixels across cannot support a grain-size "
                "distribution whatever the map looks like. Is the *indexing* good, and good "
                "uniformly - the mean confidence index hides the difference between a scan "
                "that is uniformly fair and one that is half excellent and half unindexed, "
                "which is why the median and the percentiles are beside it. And is the "
                "*segmentation* sensible - the grain count is quoted with the threshold that "
                "produced it, because without that it is not a measurement of anything."
            ),
            operation="ebsd.scan_summary",
            request={"dataset": "equiaxed_polycrystal", "grain_threshold_deg": 5.0},
        ),
        ExampleScenario(
            id="ebsd.example.grain_size_distribution",
            title="Grain-size distribution",
            panel="ebsd",
            summary="Equivalent circular diameter over every segmented grain.",
            teaches=(
                "That a grain-size distribution is a statement about a *segmentation*, not "
                "only about a material. Every grain here is one entry, so the distribution is "
                "number-weighted: many small grains dominate it, while a micrograph - where "
                "each grain occupies its own area - reads as though the large ones do. Neither "
                "weighting is wrong and they answer different questions, which is why the "
                "weighting is named on the axis. Change the grain threshold and the whole "
                "distribution moves, because subgrains become grains."
            ),
            operation="ebsd.distribution",
            request={
                "dataset": "equiaxed_polycrystal",
                "quantity": "grain_diameter",
                "bins": 20,
            },
        ),
        ExampleScenario(
            id="ebsd.example.misorientation_distribution",
            title="Misorientation angles, against random pairs",
            panel="ebsd",
            summary="The boundary misorientation distribution, with its random reference.",
            teaches=(
                "How a misorientation distribution is read, which is never on its own. The "
                "measured curve is per boundary segment and weighted by length, so it is a "
                "distribution of boundary rather than of pixels. Beside it is the same "
                "measurement made on randomly paired points of this same scan - the reference "
                "a departure is judged against, and deliberately computed from this material "
                "rather than from the texture-free formula, because a textured material has a "
                "random-pair distribution of its own and comparing against the formula would "
                "report its texture as a boundary preference."
            ),
            operation="ebsd.distribution",
            request={
                "dataset": "equiaxed_polycrystal",
                "quantity": "misorientation_angle",
                "bins": 24,
            },
        ),
        ExampleScenario(
            id="ebsd.example.discrete_pole_figure",
            title="Discrete pole figure of the scan",
            panel="ebsd",
            summary="Every measured orientation as a point, rather than as a contour.",
            teaches=(
                "The difference between a measurement and an estimate of its density. A "
                "contoured pole figure has a kernel width in it, chosen by whoever drew it; "
                "the scatter has none, and shows the structure a kernel smooths away - variant "
                "clusters, a fibre that is a line of points rather than a smear, and the "
                "handful of outliers that a contour removes entirely. The subset drawn is "
                "random over measurement points and its size is stated, because a figure that "
                "silently drew a tenth of the data would be a different figure."
            ),
            operation="ebsd.discrete_figure",
            request={
                "dataset": "equiaxed_polycrystal",
                "kind": "pole",
                "pole": [1, 1, 1],
                "max_points": 600,
            },
        ),
        ExampleScenario(
            id="ebsd.example.ipf_with_boundaries",
            title="IPF map with grain boundaries",
            panel="ebsd",
            summary="The standard orientation map of an equiaxed polycrystal, boundaries on top.",
            teaches=(
                "What an EBSD map is before anything is derived from it: colour is crystal "
                "direction along Z, and the boundary network drawn over it is where that "
                "direction changes by more than the grain threshold."
            ),
            operation="ebsd.map",
            request={
                "dataset": "equiaxed_polycrystal",
                "colouring": "ipf",
                "ipf_direction": "Z",
                "modulate_by": "none",
                "modulation_floor": 0.25,
                "colour_map": "viridis",
                "show_boundaries": True,
                "grain_threshold_deg": 5.0,
                "high_angle_threshold_deg": 15.0,
                "kam_threshold_deg": 5.0,
                "kam_order": 1,
                "grid_points": 56,
            },
        ),
        ExampleScenario(
            id="ebsd.example.ipf_greyed_by_confidence",
            title="IPF map greyed by confidence index",
            panel="ebsd",
            summary="The same map, darkened where the indexing confidence fell.",
            teaches=(
                "Why scalar modulation exists: the boundaries go dark because a pattern collected "
                "there overlaps two lattices, so the map shows *where it should be believed* "
                "without giving up the orientation it is showing."
            ),
            operation="ebsd.map",
            request={
                "dataset": "equiaxed_polycrystal",
                "colouring": "ipf",
                "ipf_direction": "Z",
                "modulate_by": "confidence_index",
                "modulation_floor": 0.1,
                "colour_map": "viridis",
                "show_boundaries": False,
                "grain_threshold_deg": 5.0,
                "high_angle_threshold_deg": 15.0,
                "kam_threshold_deg": 5.0,
                "kam_order": 1,
                "grid_points": 56,
            },
        ),
        ExampleScenario(
            id="ebsd.example.grod_gradient",
            title="GROD across a deformation gradient",
            panel="ebsd",
            summary="A bicrystal whose right-hand grain carries a linear orientation gradient.",
            teaches=(
                "That GROD is a deviation from the grain's own reference orientation, not a ramp "
                "across it: the field falls to zero at the reference point and rises on both "
                "sides. Switch the colouring to KAM on the same map and the gradient becomes "
                "uniform, because a linear gradient presents the same step everywhere."
            ),
            operation="ebsd.map",
            request={
                "dataset": "bicrystal_gradient",
                "colouring": "grod",
                "ipf_direction": "Z",
                "modulate_by": "none",
                "modulation_floor": 0.25,
                "colour_map": "viridis",
                "show_boundaries": True,
                "grain_threshold_deg": 5.0,
                "high_angle_threshold_deg": 15.0,
                "kam_threshold_deg": 5.0,
                "kam_order": 1,
                "grid_points": 56,
            },
        ),
        ExampleScenario(
            id="ebsd.example.kam_gradient",
            title="KAM across the same gradient",
            panel="ebsd",
            summary="The bicrystal again, coloured by kernel average misorientation.",
            teaches=(
                "The complement of the GROD example. KAM is flat across the whole gradient at "
                "half the per-step rotation — half, because two of the four kernel neighbours lie "
                "across the gradient and are identical to the centre point."
            ),
            operation="ebsd.map",
            request={
                "dataset": "bicrystal_gradient",
                "colouring": "kam",
                "ipf_direction": "Z",
                "modulate_by": "none",
                "modulation_floor": 0.25,
                "colour_map": "viridis",
                "show_boundaries": True,
                "grain_threshold_deg": 5.0,
                "high_angle_threshold_deg": 15.0,
                "kam_threshold_deg": 5.0,
                "kam_order": 1,
                "grid_points": 56,
            },
        ),
        ExampleScenario(
            id="ebsd.example.sigma3_boundaries",
            title="Twin boundaries on a grain map",
            panel="ebsd",
            summary="Coherent annealing twins, every boundary at 60 degrees about <111>.",
            teaches=(
                "That a boundary map maps misorientation rather than contrast: every segment here "
                "is a Sigma 3 twin at exactly 60 degrees, so the boundary misorientation "
                "histogram is a single spike and every segment classifies as high-angle."
            ),
            operation="ebsd.map",
            request={
                "dataset": "sigma3_twin",
                "colouring": "grain",
                "ipf_direction": "Z",
                "modulate_by": "none",
                "modulation_floor": 0.25,
                "colour_map": "viridis",
                "show_boundaries": True,
                "grain_threshold_deg": 5.0,
                "high_angle_threshold_deg": 15.0,
                "kam_threshold_deg": 5.0,
                "kam_order": 1,
                "grid_points": 56,
            },
        ),
    )
)
