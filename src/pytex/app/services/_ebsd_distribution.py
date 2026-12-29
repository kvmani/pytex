"""Distributions of grain and boundary quantities.

Registers ``ebsd.distribution``.
Private part of :mod:`pytex.app.services.ebsd`, which imports it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from pytex.app.errors import InvalidInputError
from pytex.app.registry import (
    REGISTRY,
    ChoiceParameter,
    DocumentationLink,
    IntegerParameter,
    NumberParameter,
)
from pytex.app.results import AppResult, Column, ResultTable
from pytex.app.services._ebsd_summary_rows import (
    _SCALAR_CHANNELS,
)

if TYPE_CHECKING:
    pass
from pytex.app.services._ebsd_inputs import (
    _CITATION_RANDLE_ENGLER,
    _CITATION_WRIGHT_KAM,
    _request_map,
    _source_parameters,
)
from pytex.app.services._ebsd_map import _workbench_kam


def _histogram(
    values: np.ndarray, *, bins: int, weights: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Bin values, tolerating a quantity that has no spread at all.

    A coherent twin's boundaries are every one of them at 60 degrees, and a
    two-orientation map's random pairs likewise. That is a distribution — a very
    informative one — but numpy refuses a zero-width range. Widening it about the
    single value keeps the answer readable and honest: the bins are visible on
    the axis, and the whole population sits in the middle one.
    """

    lowest = float(np.min(values))
    highest = float(np.max(values))
    span = highest - lowest
    # The test is relative, not against zero. Sixty degrees computed two ways
    # differ in the last bit, which is a span of 1e-14 — not a distribution with
    # structure in it, but enough to get past `span > 0` and then produce
    # duplicate bin edges inside numpy.
    scale = max(abs(lowest), abs(highest), 1.0)
    if span > scale * 1e-9:
        return np.histogram(values, bins=bins, weights=weights)
    # One bin, not `bins` of them. Splitting a single value across the middle
    # two bins of a padded range would report half the boundary length at 59.998
    # degrees and half at 60.002, which is an artefact of the padding rather than
    # anything measured. One bin says what is true: all of it, at one value.
    centre = 0.5 * (lowest + highest)
    pad = max(abs(centre) * 1e-3, 1e-6)
    return np.histogram(values, bins=1, weights=weights, range=(centre - pad, centre + pad))


_DISTRIBUTION_QUANTITIES = {
    "grain_diameter": (
        "Grain equivalent diameter",
        "um",
        "The diameter of the circle with each grain's area. One entry per grain, so it is a "
        "number-weighted distribution: the many small grains dominate it, which is what makes "
        "it different from the area-weighted one a micrograph suggests.",
    ),
    "grain_area": (
        "Grain area",
        "um2",
        "One entry per grain. Its long tail is the usual reason a grain-size distribution is "
        "plotted against the logarithm of size rather than against size.",
    ),
    "grain_aspect_ratio": (
        "Grain aspect ratio",
        "",
        "Major over minor axis of the best-fit ellipse, one per grain: how elongated the "
        "microstructure is, which a diameter alone cannot say.",
    ),
    "misorientation_angle": (
        "Boundary misorientation angle",
        "deg",
        "One entry per boundary segment, weighted by its length, which is what makes it a "
        "distribution of *boundary* rather than of *pixels*. A peak near 60 degrees in a cubic "
        "material is the signature of annealing twins.",
    ),
    "kam": (
        "Kernel average misorientation",
        "deg",
        "Mean misorientation over admissible neighbours at each point. The histogram counts "
        "points with an estimate, including defined zeroes.",
    ),
    "grod": (
        "Grain reference orientation deviation",
        "deg",
        "Per point: the deviation from its own grain's reference orientation. Intragranular "
        "gradient, and therefore stored deformation, at a scale KAM cannot see.",
    ),
    "confidence_index": (
        "Confidence index",
        "",
        "Per point, as measured. Its shape says whether a scan is uniformly good or two "
        "populations averaged together.",
    ),
    "fit": (
        "Fit",
        "deg",
        "Per point, as measured: how well the indexed solution matched the pattern.",
    ),
    "image_quality": (
        "Image quality",
        "",
        "Per point, as measured. It falls with deformation and with surface damage alike, so it "
        "is read beside the orientation data rather than alone.",
    ),
}


@dataclass(frozen=True)
class _DistributionSample:
    """The values a distribution histograms, what they are values of, and how to weight them."""

    values: np.ndarray
    weights: np.ndarray | None
    population: str
    reference: dict[str, Any] | None
    kam_inputs: dict[str, Any]


def _scalar_channel_values(crystal_map: Any, quantity: str, label: str) -> np.ndarray:
    """A per-point channel the scan's own file carries, flattened."""

    channel = _SCALAR_CHANNELS[quantity][0]
    if channel not in crystal_map.property_names:
        raise InvalidInputError(
            f"This scan carries no {label.lower()} channel.",
            details={"field": "quantity"},
            hint=(
                "The channels a scan has come from its own file. Choose a quantity the "
                "scan actually measured, or a computed one such as KAM or GROD."
            ),
        )
    return np.asarray(crystal_map.get_property(channel), dtype=float).reshape(-1)


def _distribution_sample(
    crystal_map: Any,
    request: dict[str, Any],
    *,
    quantity: str,
    label: str,
    threshold: float,
    bins: int,
) -> _DistributionSample:
    """The quantity's values over its population: grains, boundary segments or points."""

    weights: np.ndarray | None = None
    reference: dict[str, Any] | None = None
    kam_inputs: dict[str, Any] = {}

    if quantity in {"grain_diameter", "grain_area", "grain_aspect_ratio"}:
        segmentation = crystal_map.segment_grains(max_misorientation_deg=threshold)
        source = {
            "grain_diameter": segmentation.grain_equivalent_diameters,
            "grain_area": segmentation.grain_areas,
            "grain_aspect_ratio": segmentation.grain_aspect_ratios,
        }[quantity]()
        values = np.asarray(list(source.values()), dtype=float)
        population = "grains"
    elif quantity == "misorientation_angle":
        segmentation = crystal_map.segment_grains(max_misorientation_deg=threshold)
        network = segmentation.boundary_network()
        values = np.asarray(
            [segment.misorientation_deg for segment in network.segments], dtype=float
        )
        weights = np.asarray([segment.length for segment in network.segments], dtype=float)
        population = "boundary segments"
        reference = _random_pair_reference(crystal_map, bins=bins)
    elif quantity == "kam":
        values = _workbench_kam(crystal_map, request)
        kam_inputs = {
            "kam_threshold_deg": float(request["kam_threshold_deg"]),
            "kam_order": int(request["kam_order"]),
        }
        population = "points"
    elif quantity == "grod":
        segmentation = crystal_map.segment_grains(max_misorientation_deg=threshold)
        values = np.asarray(segmentation.grod_map_deg(), dtype=float).reshape(-1)
        population = "points"
    else:
        values = _scalar_channel_values(crystal_map, quantity, label)
        population = "points"
    return _DistributionSample(
        values=values,
        weights=weights,
        population=population,
        reference=reference,
        kam_inputs=kam_inputs,
    )


def _distribution_statistics(
    values: np.ndarray,
    *,
    bins: int,
    weights: np.ndarray | None,
    population: str,
    unit_text: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | None], str]:
    """The histogram, its summary statistics and a one-sentence summary; empty for no values."""

    statistics: dict[str, float | None]
    if values.size:
        counts, edges = _histogram(values, bins=bins, weights=weights)
        statistics = {
            "count": int(values.size),
            "mean": float(np.average(values, weights=weights)),
            "median": float(np.median(values)),
            "std": float(np.std(values)),
            "minimum": float(np.min(values)),
            "maximum": float(np.max(values)),
            "p10": float(np.percentile(values, 10.0)),
            "p90": float(np.percentile(values, 90.0)),
        }
        summary = (
            f"{values.size:,} {population}, mean {statistics['mean']:.4g}{unit_text}, "
            f"median {statistics['median']:.4g}{unit_text}, spanning "
            f"{statistics['minimum']:.4g} to {statistics['maximum']:.4g}{unit_text} in "
            f"{bins} bins."
        )
    else:
        counts = edges = np.empty(0, dtype=float)
        statistics = dict.fromkeys(("mean", "median", "std", "minimum", "maximum", "p10", "p90"))
        statistics["count"] = 0
        summary = "No KAM estimates are available."
    return counts, edges, statistics, summary


@REGISTRY.operation(
    "ebsd.distribution",
    title="Distribution of a scan quantity",
    summary="Histogram of grain size, misorientation angle, KAM, GROD or a measured channel.",
    help_text=(
        "A map answers *where*; a distribution answers *how much of what*, and the two are read "
        "together. This histograms one quantity of the open scan and reports the statistics of "
        "it beside the bins.\n\n"
        "**Grain quantities** — equivalent diameter, area, aspect ratio — have one entry per "
        "grain, so they are *number-weighted*: a microstructure of a few large grains and many "
        "small ones looks small-grained here and large-grained in a micrograph, and neither is "
        "wrong. The grain threshold decides what a grain is and therefore what is being "
        "counted.\n\n"
        "**The misorientation-angle distribution** is per boundary segment, weighted by segment "
        "length. Its shape is diagnostic: a peak at 60 degrees in a cubic material is annealing "
        "twins, a concentration below the high-angle threshold is substructure, and a "
        "featureless spread matching the random distribution is a texture-free material. The "
        "random reference is computed too, from randomly paired points of this scan rather than "
        "from a formula, so it carries this material's own symmetry.\n\n"
        "**Point quantities** — KAM, GROD, and the measured channels — have one entry per "
        "point where the quantity is defined, using the same values as the corresponding map. "
        "Reading the map and this histogram together is how a colour scale is judged: a map "
        "whose range is set by a handful of outlying pixels shows a nearly uniform field, and "
        "the histogram says so at a glance."
    ),
    parameters=(
        *_source_parameters(),
        ChoiceParameter(
            name="quantity",
            label="Distribution of",
            help_text="Which quantity to histogram.",
            options=tuple(
                (key, label if not units else f"{label} ({units})", note)
                for key, (label, units, note) in _DISTRIBUTION_QUANTITIES.items()
            ),
            default="grain_diameter",
        ),
        IntegerParameter(
            name="bins",
            label="Bins",
            help_text=(
                "How many bins the range is divided into. Too few hides structure; too many "
                "turns a distribution into its own noise."
            ),
            default=24,
            minimum=4,
            maximum=120,
        ),
        NumberParameter(
            name="grain_threshold_deg",
            label="Grain threshold",
            help_text="What counts as one grain, for the grain and GROD quantities.",
            units="deg",
            default=5.0,
            minimum=0.1,
            maximum=62.8,
        ),
        NumberParameter(
            name="kam_threshold_deg",
            label="KAM threshold",
            help_text=(
                "Neighbour pairs above this are excluded from KAM, which is how grain "
                "boundaries are kept out of an intragranular measurement."
            ),
            units="deg",
            default=5.0,
            minimum=0.1,
            maximum=62.8,
            advanced=True,
        ),
        IntegerParameter(
            name="kam_order",
            label="KAM neighbour order",
            help_text="How many shells of neighbours enter the kernel average.",
            default=1,
            minimum=1,
            maximum=4,
            advanced=True,
        ),
    ),
    returns="One row per bin; the values' statistics and any reference series under `data`.",
    panel="ebsd",
    citations=(_CITATION_RANDLE_ENGLER, _CITATION_WRIGHT_KAM),
    documentation=DocumentationLink(
        "EBSD Kernel Average Misorientation and Disorientation",
        "theory/ebsd_kam_parameterization",
    ),
    tags=("EBSD", "distribution", "histogram", "grain size", "misorientation", "KAM", "GROD"),
)
def _distribution(request: dict[str, Any]) -> dict[str, Any]:
    crystal_map, entry = _request_map(request)
    quantity = str(request["quantity"])
    label, units, note = _DISTRIBUTION_QUANTITIES[quantity]
    threshold = float(request["grain_threshold_deg"])
    bins = int(request["bins"])

    sample = _distribution_sample(
        crystal_map, request, quantity=quantity, label=label, threshold=threshold, bins=bins
    )
    values, weights, population = sample.values, sample.weights, sample.population
    reference, kam_inputs = sample.reference, sample.kam_inputs
    kam_data: dict[str, Any] = {}

    finite = np.isfinite(values)
    values = values[finite]
    if weights is not None:
        weights = weights[finite]
    undefined_count = 0
    if quantity == "kam":
        undefined_count = int(finite.size - values.size)
        kam_data["kam_coverage"] = {
            "defined_point_count": int(values.size),
            "undefined_point_count": undefined_count,
        }
    elif values.size == 0:
        raise InvalidInputError(
            f"No {label.lower()} values to histogram in this scan.",
            details={"field": "quantity"},
            hint="A segmentation that finds one grain leaves nothing to distribute.",
        )

    unit_text = f" {units}" if units else ""
    counts, edges, statistics, summary = _distribution_statistics(
        values, bins=bins, weights=weights, population=population, unit_text=unit_text
    )
    if undefined_count:
        summary += f" KAM is undefined at {undefined_count:,} points without admissible neighbours."
    if reference:
        summary += (
            " The random reference is the same measurement on randomly paired points of "
            "this scan, so it carries this material's own symmetry rather than a formula's."
        )

    total = float(counts.sum())
    centres = 0.5 * (edges[:-1] + edges[1:])
    cumulative = np.cumsum(counts)
    rows = [
        {
            "centre": float(centre),
            "lower": float(edges[index]),
            "upper": float(edges[index + 1]),
            "count": float(counts[index]),
            "fraction": float(counts[index] / total) if total > 0.0 else 0.0,
            "cumulative": float(cumulative[index] / total) if total > 0.0 else 0.0,
        }
        for index, centre in enumerate(centres)
    ]

    result = AppResult(
        title=f"{label} distribution: {entry.title}",
        summary=summary,
        table=ResultTable(
            columns=(
                Column("centre", "Bin centre", units=units, numeric=True, digits=4),
                Column("lower", "From", units=units, numeric=True, digits=4),
                Column("upper", "To", units=units, numeric=True, digits=4),
                Column(
                    "count",
                    "Length" if weights is not None else "Count",
                    units="um" if weights is not None else "",
                    numeric=True,
                    digits=3,
                ),
                Column("fraction", "Fraction", numeric=True, digits=4),
                Column("cumulative", "Cumulative", numeric=True, digits=4),
            ),
            rows=tuple(rows),
            caption=f"{label} over {statistics['count']:,} {population} of {entry.title}.",
        ),
        data={
            "quantity": quantity,
            "label": label,
            "units": units,
            "population": population,
            "weighted_by_length": weights is not None,
            "edges": [float(value) for value in edges],
            "counts": [float(value) for value in counts],
            "statistics": statistics,
            "reference": reference,
            "grain_threshold_deg": threshold,
            "dataset": entry.describe(),
            **kam_data,
        },
        inputs={
            "dataset": entry.id,
            "quantity": quantity,
            "bins": bins,
            "grain_threshold_deg": threshold,
            "grid_points": int(request["grid_points"]),
            **kam_inputs,
        },
        notes=(note,),
        citations=(_CITATION_RANDLE_ENGLER, _CITATION_WRIGHT_KAM),
    )
    return result.to_json()


def _random_pair_reference(crystal_map: Any, *, bins: int, sample: int = 160) -> dict[str, Any]:
    """The misorientation distribution of randomly paired points of this scan.

    The reference a measured misorientation distribution is read against. Taken
    from the scan's own orientations rather than from an analytic random
    distribution, so it carries this material's symmetry and its texture: a
    strongly textured scan has a random-*pair* distribution unlike the
    texture-free one, and comparing against the texture-free curve would call
    the texture a boundary preference.
    """

    count = len(crystal_map.orientations)
    if count < 4:
        return {}
    generator = np.random.default_rng(0)
    size = min(sample, count // 2)
    if size < 2:
        return {}
    # Two disjoint random subsets, taken through the map's own point selection so
    # the phase and symmetry travel with them.
    chosen = generator.choice(count, size=2 * size, replace=False)
    left_mask = np.zeros(count, dtype=bool)
    right_mask = np.zeros(count, dtype=bool)
    left_mask[chosen[:size]] = True
    right_mask[chosen[size:]] = True
    left = crystal_map.select_points(left_mask).orientations
    right = crystal_map.select_points(right_mask).orientations
    angles = np.degrees(np.asarray(left.misorientation_angles_to(right), dtype=float)).reshape(-1)
    angles = angles[np.isfinite(angles) & (angles > 1e-9)]
    if angles.size == 0:
        return {}
    counts, edges = _histogram(angles, bins=bins)
    total = float(counts.sum())
    return {
        "label": "Randomly paired points",
        "edges": [float(value) for value in edges],
        "fractions": [float(value / total) if total else 0.0 for value in counts],
        "pair_count": int(angles.size),
        "mean": float(np.mean(angles)),
    }
