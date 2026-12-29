"""Discrete pole figures and inverse pole figures of a map.

Registers ``ebsd.discrete_figure``.
Private part of :mod:`pytex.app.services.ebsd`, which imports it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pytex.app.registry import (
    REGISTRY,
    ChoiceParameter,
    IndicesParameter,
    IntegerParameter,
)
from pytex.app.results import AppResult, Column, ResultTable

if TYPE_CHECKING:
    pass
from pytex.app.services._ebsd_inputs import (
    _CITATION_NOLZE_IPF,
    _CITATION_RANDLE_ENGLER,
    _request_map,
    _source_parameters,
)


@REGISTRY.operation(
    "ebsd.discrete_figure",
    title="Discrete pole and inverse pole figure",
    summary="Every measured orientation as a point, rather than as a contoured density.",
    help_text=(
        "The scatter a contoured pole figure is made from. A density map is an estimate with a "
        "kernel width in it; the discrete figure is the measurement, and the two answer "
        "different questions.\n\n"
        "**Where a discrete figure is the right one.** When the count is small — a few hundred "
        "grains rather than a million pixels — a contour is mostly kernel and the scatter is "
        "the honest picture. When looking for *structure* rather than intensity: variant "
        "clusters, a fibre that is a line of points rather than a smear, a handful of outliers "
        "a contour would smooth away entirely.\n\n"
        "**Pole figure** plots where a chosen crystal plane normal points in the specimen "
        "frame, one point per symmetry-related pole per measurement. **Inverse pole figure** "
        "plots which crystal direction lies along a chosen specimen axis, folded into the "
        "fundamental sector.\n\n"
        "**Subsampling is stated, not hidden.** A scan of a hundred thousand points cannot be "
        "drawn as a hundred thousand markers, so a random subset is taken with a fixed seed and "
        "its size is reported. It is a random subset of the *points*, so it is unbiased with "
        "respect to orientation; it is not unbiased with respect to grain size, because a large "
        "grain contributes more points, exactly as it does in the map."
    ),
    parameters=(
        *_source_parameters(),
        ChoiceParameter(
            name="kind",
            label="Figure",
            help_text="Which of the two projections to draw.",
            options=(
                (
                    "pole",
                    "Pole figure",
                    "Where a crystal plane normal points in the specimen frame.",
                ),
                (
                    "inverse",
                    "Inverse pole figure",
                    "Which crystal direction lies along a specimen axis.",
                ),
            ),
            default="pole",
        ),
        IndicesParameter(
            name="pole",
            label="Plane (hkl)",
            help_text=(
                "The plane whose normals are plotted, for a pole figure. Its whole symmetry "
                "family is drawn, as a measured pole figure inevitably contains."
            ),
            default=(1, 1, 1),
        ),
        ChoiceParameter(
            name="sample_direction",
            label="Specimen direction",
            help_text="Which specimen axis the inverse pole figure refers to.",
            options=(
                ("x", "X", "The first specimen axis."),
                ("y", "Y", "The second specimen axis."),
                ("z", "Z", "The map normal; the usual default."),
            ),
            default="z",
        ),
        IntegerParameter(
            name="max_points",
            label="Points drawn",
            help_text=(
                "How many measurement points to draw, at most. Beyond a few thousand markers a "
                "figure is a solid disc and says less than a contour would."
            ),
            default=1000,
            minimum=50,
            maximum=20000,
        ),
    ),
    returns="One row per drawn point; the projected coordinates and the figure's frame under "
    "`data`.",
    panel="ebsd",
    citations=(_CITATION_RANDLE_ENGLER, _CITATION_NOLZE_IPF),
    tags=("EBSD", "pole figure", "inverse pole figure", "discrete", "scatter", "texture"),
)
def _discrete_figure(request: dict[str, Any]) -> dict[str, Any]:
    from pytex.core.sphere import project_directions

    crystal_map, entry = _request_map(request)
    kind = str(request["kind"])
    limit = int(request["max_points"])
    count = len(crystal_map.orientations)

    # A fixed seed, so the same scan gives the same figure twice: a scatter that
    # reshuffles on every redraw cannot be compared with the one beside it.
    generator = np.random.default_rng(0)
    if count > limit:
        mask = np.zeros(count, dtype=bool)
        mask[generator.choice(count, size=limit, replace=False)] = True
        view = crystal_map.select_points(mask)
        drawn_from = limit
    else:
        view = crystal_map
        drawn_from = count

    if kind == "pole":
        indices = tuple(int(value) for value in request["pole"])
        figure = view.pole_figure(indices)
        directions = np.asarray(figure.sample_directions, dtype=float)
        label = f"{{{' '.join(str(value) for value in indices)}}} pole figure"
        frame_text = "specimen frame: X right, Y up"
    else:
        direction = str(request["sample_direction"])
        figure = view.inverse_pole_figure(direction)
        directions = np.asarray(figure.crystal_directions, dtype=float)
        label = f"Inverse pole figure of specimen {direction.upper()}"
        frame_text = "crystal frame, folded into the fundamental sector"

    projected = np.asarray(
        project_directions(directions, method="stereographic", antipodal=True), dtype=float
    )
    points = [
        {"x": round(float(point[0]), 4), "y": round(float(point[1]), 4)} for point in projected
    ]

    rows = [
        {"point": index + 1, "x": entry_point["x"], "y": entry_point["y"]}
        for index, entry_point in enumerate(points[:200])
    ]
    result = AppResult(
        title=f"{label}: {entry.title}",
        summary=(
            f"{len(points):,} projected points from {drawn_from:,} measurement point(s)"
            + (f", subsampled from {count:,}" if count > limit else "")
            + f". Stereographic, upper hemisphere, {frame_text}."
            + (
                " Every symmetry-related member of the family is plotted, which is why there "
                "are more points than measurements."
                if kind == "pole"
                else ""
            )
        ),
        table=ResultTable(
            columns=(
                Column("point", "Point", numeric=True),
                Column("x", "x", numeric=True, digits=4),
                Column("y", "y", numeric=True, digits=4),
            ),
            rows=tuple(rows),
            caption=f"The first {len(rows):,} projected points of the {label.lower()}.",
        ),
        data={
            "kind": kind,
            "label": label,
            "points": points,
            "drawn_points": len(points),
            "measurement_points": int(drawn_from),
            "scan_points": count,
            "subsampled": bool(count > limit),
            "projection": "stereographic",
            "dataset": entry.describe(),
        },
        inputs={
            "dataset": entry.id,
            "kind": kind,
            "pole": [int(value) for value in request["pole"]],
            "sample_direction": str(request["sample_direction"]),
            "max_points": limit,
            "grid_points": int(request["grid_points"]),
        },
        notes=(
            "A discrete figure is the measurement; a contoured one is an estimate of a density "
            "from it, with a kernel width that must be stated. Neither replaces the other.",
            "The subset is random over measurement points and therefore unbiased in "
            "orientation, but not in grain size: a large grain contributes more points, as it "
            "does in the map.",
        ),
        citations=(_CITATION_RANDLE_ENGLER, _CITATION_NOLZE_IPF),
    )
    return result.to_json()
