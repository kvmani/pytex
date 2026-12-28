"""Figures of the data an EBSD analysis starts from.

Purpose
-------
Show the quality channels and the grain-size distribution of the retained
orientations. The confidence threshold is a diagnostic on the finite
confidence values. Segmentation uses all retained orientations.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from pytex.app.figures import COLORS, render_figure
from pytex.app.results import ResultFigure

__all__ = ["scan_quality_figure"]


def scan_quality_figure(
    channels: Mapping[str, tuple[str, np.ndarray]],
    *,
    confidence_threshold: float,
    diameters_um: np.ndarray,
) -> ResultFigure:
    """Histograms of the indexing-quality channels and of the grain sizes."""

    panels = [(key, label, values) for key, (label, values) in channels.items()]
    count = len(panels) + (1 if diameters_um.size else 0)
    columns = min(2, max(1, count))
    rows = int(np.ceil(count / columns))

    def draw(figure: Any) -> None:
        grid = figure.subplots(rows, columns, squeeze=False)
        axes_list = list(grid.flat)
        for axes, (key, label, values) in zip(axes_list, panels, strict=False):
            finite = np.asarray(values, dtype=float)
            finite = finite[np.isfinite(finite)]
            axes.hist(
                finite, bins=50, color=COLORS["band_2"], edgecolor=COLORS["difference"], lw=0.4
            )
            if key == "confidence_index" and finite.size:
                passing = int(np.count_nonzero(finite >= confidence_threshold))
                axes.axvline(
                    confidence_threshold,
                    color=COLORS["warning"],
                    lw=1.0,
                    ls="--",
                    label=f"{passing} of {finite.size} pass CI ≥ {confidence_threshold:g}",
                )
                axes.legend(loc="best", frameon=False, fontsize=7)
            axes.set_xlabel(label)
            axes.set_ylabel("Points")
        if diameters_um.size:
            axes = axes_list[len(panels)]
            axes.hist(
                diameters_um,
                bins=min(40, max(5, diameters_um.size // 3)),
                color=COLORS["band_3"],
                edgecolor=COLORS["model"],
                lw=0.4,
            )
            axes.axvline(
                float(np.mean(diameters_um)),
                color=COLORS["model"],
                lw=1.0,
                label=f"Mean {float(np.mean(diameters_um)):.3g} µm",
            )
            axes.set_xlabel("Equivalent-circle diameter (µm)")
            axes.set_ylabel("Grains")
            axes.legend(loc="best", frameon=False, fontsize=7)
        for axes in axes_list[count:]:
            axes.set_visible(False)

    return render_figure(
        draw,
        key="scan_quality",
        title="Indexing quality and grain sizes",
        caption=(
            "Finite quality values on retained orientations, with the confidence-index "
            "threshold shown as a dashed line when CI is available. Grain sizes use all retained "
            "orientations and the declared sampling steps."
        ),
        interpretation=(
            "The confidence count shows how many of the available CI values meet the cut-off. "
            "The marked cut-off is independent of the misorientation threshold used for grains."
        ),
        height_in=2.4 * rows + 0.4,
    )
