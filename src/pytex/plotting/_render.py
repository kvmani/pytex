from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from pytex.core._arrays import as_float_array

if TYPE_CHECKING:
    from matplotlib.figure import Figure


@dataclass(frozen=True, slots=True)
class ScatterLayer2D:
    """Points in a 2-D panel, coloured by a fixed colour or by ``values``.

    ``points`` is ``(n, 2)``; ``values`` and an array of ``sizes`` must have one
    entry per point. With ``values`` the colours come from ``cmap`` and a colour
    bar labelled ``colorbar_label`` is drawn; set ``vmin`` and ``vmax`` together
    (and symmetric about zero for a diverging map) to fix the colour limits.
    """
    points: np.ndarray
    label: str | None = None
    colors: str | np.ndarray | None = None
    values: np.ndarray | None = None
    sizes: float | np.ndarray = 30.0
    cmap: str = "viridis"
    alpha: float = 0.9
    edgecolors: str | None = "black"
    linewidths: float = 0.4
    colorbar_label: str | None = None
    #: Explicit colour limits. Required whenever a diverging colormap is used:
    #: its neutral midpoint is only at zero if the limits are symmetric, and
    #: matplotlib's autoscaling puts the midpoint wherever the data happens to
    #: be centred, which silently miscolours the sign of every point.
    vmin: float | None = None
    vmax: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "points", as_float_array(self.points, shape=(None, 2)))
        if (self.vmin is None) != (self.vmax is None):
            raise ValueError("ScatterLayer2D vmin and vmax must be set together or not at all.")
        if self.vmin is not None and self.vmax is not None and not self.vmin < self.vmax:
            raise ValueError("ScatterLayer2D requires vmin < vmax.")
        if self.values is not None:
            object.__setattr__(
                self,
                "values",
                as_float_array(self.values, shape=(self.points.shape[0],)),
            )
        if isinstance(self.sizes, np.ndarray):
            object.__setattr__(
                self,
                "sizes",
                as_float_array(self.sizes, shape=(self.points.shape[0],)),
            )


@dataclass(frozen=True, slots=True)
class MarkerLayer2D:
    """Fixed-style markers in a 2-D panel, such as symmetry-axis symbols.

    ``points`` is ``(n, 2)``; ``marker`` is a matplotlib marker code, and face
    and edge colours may be one colour or one per point.
    """
    points: np.ndarray
    marker: str = "o"
    label: str | None = None
    facecolors: str | Sequence[str] | np.ndarray | None = None
    edgecolors: str | Sequence[str] | np.ndarray | None = "black"
    sizes: float | np.ndarray = 30.0
    alpha: float = 0.95
    linewidths: float = 0.8

    def __post_init__(self) -> None:
        object.__setattr__(self, "points", as_float_array(self.points, shape=(None, 2)))
        if isinstance(self.facecolors, np.ndarray):
            object.__setattr__(
                self,
                "facecolors",
                as_float_array(self.facecolors, shape=(self.points.shape[0],)),
            )
        if isinstance(self.edgecolors, np.ndarray):
            object.__setattr__(
                self,
                "edgecolors",
                as_float_array(self.edgecolors, shape=(self.points.shape[0],)),
            )
        if isinstance(self.sizes, np.ndarray):
            object.__setattr__(
                self,
                "sizes",
                as_float_array(self.sizes, shape=(self.points.shape[0],)),
            )


@dataclass(frozen=True, slots=True)
class LineLayer2D:
    """A polyline in a 2-D panel through ``(n, 2)`` points, closed if ``closed``."""
    points: np.ndarray
    label: str | None = None
    color: str = "black"
    linewidth: float = 1.5
    linestyle: str = "-"
    closed: bool = False
    alpha: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "points", as_float_array(self.points, shape=(None, 2)))


@dataclass(frozen=True, slots=True)
class ImageLayer2D:
    """A raster image in a 2-D panel, placed by ``extent = (left, right, bottom, top)``.

    ``image`` is ``(rows, cols)`` of values mapped through ``cmap``; a colour bar
    is drawn when ``colorbar_label`` is given.
    """
    image: np.ndarray
    extent: tuple[float, float, float, float]
    cmap: str = "viridis"
    alpha: float = 0.95
    colorbar_label: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "image", as_float_array(self.image, shape=(None, None)))


@dataclass(frozen=True, slots=True)
class ContourLayer2D:
    """Contours of ``values`` on the grid ``x`` by ``y`` in a 2-D panel.

    ``values`` has shape ``(len(y), len(x))``. ``levels`` is a count or the
    explicit level values. Filled bands (``filled``) and level lines
    (``line_color``) can be drawn together or alone, but not both turned off.
    """
    x: np.ndarray
    y: np.ndarray
    values: np.ndarray
    levels: int | np.ndarray = 12
    cmap: str = "viridis"
    alpha: float = 0.95
    colorbar_label: str | None = None
    line_color: str | None = "black"
    line_width: float = 0.45
    #: Draw filled bands. Turning it off leaves the level lines alone, which is
    #: what a single-colour journal figure needs; the colour bar then has
    #: nothing to describe and is skipped.
    filled: bool = True
    #: Write each level's value onto its line, so the drawing can be read
    #: without a colour bar at all.
    label_lines: bool = False
    label_format: str = "%.2f"

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", as_float_array(self.x, shape=(None,)))
        object.__setattr__(self, "y", as_float_array(self.y, shape=(None,)))
        object.__setattr__(self, "values", as_float_array(self.values, shape=(None, None)))
        if self.values.shape != (self.y.shape[0], self.x.shape[0]):
            raise ValueError("ContourLayer2D.values must have shape (len(y), len(x)).")
        if isinstance(self.levels, np.ndarray):
            object.__setattr__(self, "levels", as_float_array(self.levels, shape=(None,)))
        if not self.filled and self.line_color is None:
            raise ValueError("A ContourLayer2D that is neither filled nor lined draws nothing.")


@dataclass(frozen=True, slots=True)
class TextLayer2D:
    """A text label at ``position`` in a 2-D panel, with optional boxed background.

    Alignment (``ha``, ``va``), rotation in degrees and ``zorder`` follow
    matplotlib's meanings; the box is drawn when a face or edge colour is set.
    """
    position: np.ndarray
    text: str
    color: str = "black"
    fontsize: float = 10.0
    ha: str = "center"
    va: str = "center"
    rotation: float = 0.0
    bbox_facecolor: str | None = None
    bbox_edgecolor: str | None = None
    bbox_alpha: float = 0.0
    zorder: float = 6.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "position", as_float_array(self.position, shape=(2,)))


@dataclass(frozen=True, slots=True)
class FigureSpec2D:
    """A complete 2-D panel: axes settings and the layers drawn on them.

    A plotting builder returns one of these instead of a figure, so the same
    description can be rendered by :func:`render_figure_spec_2d`, inspected in
    tests, or composed into a :class:`MultiFigureSpec2D`. Layers are drawn in
    the order images, contours, scatter, markers, lines, text. For a projection
    of the sphere set ``boundary_circle_radius`` to the projection radius.
    """
    title: str | None = None
    xlabel: str = "x"
    ylabel: str = "y"
    xlim: tuple[float, float] | None = None
    ylim: tuple[float, float] | None = None
    equal_aspect: bool = True
    grid: bool = True
    show_axes: bool = True
    boundary_circle_radius: float | None = None
    boundary_circle_color: str = "dimgray"
    boundary_circle_linewidth: float = 1.2
    boundary_circle_linestyle: str = "--"
    scatter_layers: tuple[ScatterLayer2D, ...] = field(default_factory=tuple)
    marker_layers: tuple[MarkerLayer2D, ...] = field(default_factory=tuple)
    line_layers: tuple[LineLayer2D, ...] = field(default_factory=tuple)
    image_layers: tuple[ImageLayer2D, ...] = field(default_factory=tuple)
    contour_layers: tuple[ContourLayer2D, ...] = field(default_factory=tuple)
    text_layers: tuple[TextLayer2D, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class MultiFigureSpec2D:
    """A grid of 2-D panels, optionally sharing one colour bar.

    ``shared_colorbar_label`` is what makes a comparison plate honest: one bar
    for the whole grid states that every panel is on the same scale, where a
    bar per panel would suggest each had its own. It is drawn from the last
    panel's mappable, so the panels must already have been given identical
    levels — :meth:`pytex.plotting.pole_figures.PoleFigureSet.build` does that.
    """

    panels: tuple[FigureSpec2D, ...]
    ncols: int = 3
    figsize: tuple[float, float] | None = None
    suptitle: str | None = None
    shared_colorbar_label: str | None = None

    def __post_init__(self) -> None:
        if not self.panels:
            raise ValueError("MultiFigureSpec2D requires at least one panel.")
        if self.ncols <= 0:
            raise ValueError("MultiFigureSpec2D.ncols must be strictly positive.")


@dataclass(frozen=True, slots=True)
class ScatterLayer3D:
    """Points in a 3-D panel, coloured by a fixed colour or by ``values``.

    ``points`` is ``(n, 3)``; ``values`` and an array of ``sizes`` must have one
    entry per point. ``depthshade`` fades points further from the viewer.
    """
    points: np.ndarray
    label: str | None = None
    colors: str | np.ndarray | None = None
    values: np.ndarray | None = None
    sizes: float | np.ndarray = 36.0
    cmap: str = "viridis"
    alpha: float = 0.9
    depthshade: bool = True
    colorbar_label: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "points", as_float_array(self.points, shape=(None, 3)))
        if self.values is not None:
            object.__setattr__(
                self,
                "values",
                as_float_array(self.values, shape=(self.points.shape[0],)),
            )
        if isinstance(self.sizes, np.ndarray):
            object.__setattr__(
                self,
                "sizes",
                as_float_array(self.sizes, shape=(self.points.shape[0],)),
            )


@dataclass(frozen=True, slots=True)
class ArrowLayer3D:
    """Arrows from the origin to each ``(n, 3)`` vector in a 3-D panel.

    ``labels``, when given, has one entry per vector and is written at the arrow
    tip; ``normalize`` asks matplotlib to draw every arrow with unit length.
    """
    vectors: np.ndarray
    labels: tuple[str, ...] | None = None
    color: str = "tab:blue"
    linewidth: float = 1.4
    normalize: bool = False
    alpha: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "vectors", as_float_array(self.vectors, shape=(None, 3)))
        if self.labels is not None and len(self.labels) != self.vectors.shape[0]:
            raise ValueError("ArrowLayer3D.labels must match the number of vectors.")


@dataclass(frozen=True, slots=True)
class FigureSpec3D:
    """A complete 3-D panel: axis labels and the layers drawn on it.

    The 3-D counterpart of :class:`FigureSpec2D`, rendered by
    :func:`render_figure_spec_3d` with equal aspect. ``unit_sphere_radius``
    draws a reference sphere, used for unit vectors and quaternion plots.
    """
    title: str | None = None
    xlabel: str = "x"
    ylabel: str = "y"
    zlabel: str = "z"
    scatter_layers: tuple[ScatterLayer3D, ...] = field(default_factory=tuple)
    arrow_layers: tuple[ArrowLayer3D, ...] = field(default_factory=tuple)
    unit_sphere_radius: float | None = None
    grid: bool = True


def _matplotlib() -> tuple[Any, Any]:
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    return plt, Figure


def _set_equal_aspect_3d(ax: Any, all_points: np.ndarray) -> None:
    mins = np.min(all_points, axis=0)
    maxs = np.max(all_points, axis=0)
    center = 0.5 * (mins + maxs)
    radius = 0.5 * float(np.max(maxs - mins))
    radius = max(radius, 1.0)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    if hasattr(ax, "set_box_aspect"):
        ax.set_box_aspect((1.0, 1.0, 1.0))


def _expand_limits_for_text(axes: Any, spec: FigureSpec2D) -> None:
    """Grow the axes limits so annotation text is not clipped or over the title.

    A stereogram sets its limits to the projection boundary and then labels the
    rim just outside it, so the rim labels fell off the right edge and the top
    label printed on top of the title. Text is included in the extent instead,
    with a small margin for the glyphs themselves.
    """

    if not spec.text_layers or spec.xlim is None or spec.ylim is None:
        return
    positions = np.vstack(
        [np.asarray(layer.position, dtype=np.float64) for layer in spec.text_layers]
    )
    x_low, x_high = axes.get_xlim()
    y_low, y_high = axes.get_ylim()
    margin = 0.05 * max(x_high - x_low, y_high - y_low)
    axes.set_xlim(
        min(x_low, float(positions[:, 0].min()) - margin),
        max(x_high, float(positions[:, 0].max()) + margin),
    )
    axes.set_ylim(
        min(y_low, float(positions[:, 1].min()) - margin),
        max(y_high, float(positions[:, 1].max()) + margin),
    )


def render_figure_spec(
    spec: FigureSpec2D | FigureSpec3D | MultiFigureSpec2D,
    *,
    ax: Any | None = None,
) -> Any:
    """Render any figure specification to a matplotlib figure.

    Dispatches a :class:`MultiFigureSpec2D` to
    :func:`render_multi_figure_spec_2d`, a :class:`FigureSpec3D` to
    :func:`render_figure_spec_3d` and a :class:`FigureSpec2D` to
    :func:`render_figure_spec_2d`. ``ax`` draws into an existing axes instead of
    a new figure (not for a grid of panels).

    Returns
    -------
    matplotlib.figure.Figure
        The figure drawn on; the caller closes it.
    """

    if isinstance(spec, MultiFigureSpec2D):
        return render_multi_figure_spec_2d(spec)
    if isinstance(spec, FigureSpec3D):
        return render_figure_spec_3d(spec, ax=ax)
    return render_figure_spec_2d(spec, ax=ax)


def render_figure_spec_2d(spec: FigureSpec2D, *, ax: Any | None = None) -> Any:
    """Render one 2-D panel to a matplotlib figure.

    Draws into ``ax`` when given, otherwise into a new 6.2 x 6.2 inch figure, and
    applies ``tight_layout``. Returns the figure; the caller closes it.
    """

    plt, _ = _matplotlib()
    if ax is None:
        fig, axes = plt.subplots(figsize=(6.2, 6.2))
    else:
        axes = ax
        fig = axes.figure
    _draw_figure_spec_2d(spec, axes)
    fig.tight_layout()
    return fig


def _draw_figure_spec_2d(spec: FigureSpec2D, axes: Any) -> Any | None:
    """Draw one 2-D panel and return its colour mappable, if it has one.

    Separated from :func:`render_figure_spec_2d` so a grid of panels can attach
    a single shared colour bar to the mappable of the last one drawn; a panel
    rendered on its own attaches its own bar as before. Layers are drawn in a
    fixed order (images, contours, scatter, markers, lines, text), and the last
    layer that carries a colour scale provides the mappable.
    """

    mappable = _draw_image_layers(spec, axes, None)
    mappable = _draw_contour_layers(spec, axes, mappable)
    mappable = _draw_scatter_layers(spec, axes, mappable)
    _draw_marker_layers(spec, axes)
    _draw_line_layers(spec, axes)
    _draw_text_layers(spec, axes)
    _draw_boundary_circle(spec, axes)
    _decorate_axes(spec, axes)
    return mappable


def _draw_image_layers(spec: FigureSpec2D, axes: Any, mappable: Any | None) -> Any | None:
    for image_layer in spec.image_layers:
        image_artist = axes.imshow(
            image_layer.image,
            origin="lower",
            extent=image_layer.extent,
            cmap=image_layer.cmap,
            alpha=image_layer.alpha,
            aspect="auto",
        )
        mappable = image_artist
        if image_layer.colorbar_label is not None:
            colorbar = axes.figure.colorbar(image_artist, ax=axes)
            colorbar.set_label(image_layer.colorbar_label)
    return mappable


def _draw_contour_layers(spec: FigureSpec2D, axes: Any, mappable: Any | None) -> Any | None:
    # A colour bar belongs to the most recent filled set, or failing that to the
    # first line set, carried across layers.
    contour_artist: Any | None = None
    for contour_layer in spec.contour_layers:
        xx, yy = np.meshgrid(contour_layer.x, contour_layer.y)
        if contour_layer.filled:
            contour_artist = axes.contourf(
                xx,
                yy,
                contour_layer.values,
                levels=contour_layer.levels,
                cmap=contour_layer.cmap,
                alpha=contour_layer.alpha,
            )
            mappable = contour_artist
        if contour_layer.line_color is not None:
            lines = axes.contour(
                xx,
                yy,
                contour_layer.values,
                levels=contour_layer.levels,
                colors=contour_layer.line_color,
                linewidths=contour_layer.line_width,
                alpha=min(1.0, contour_layer.alpha + 0.05),
            )
            if contour_layer.label_lines:
                axes.clabel(lines, fmt=contour_layer.label_format, fontsize=7.0, inline=True)
            if contour_artist is None:
                contour_artist = lines
        if contour_layer.colorbar_label is not None and contour_artist is not None:
            colorbar = axes.figure.colorbar(contour_artist, ax=axes)
            colorbar.set_label(contour_layer.colorbar_label)
    return mappable


def _draw_scatter_layers(spec: FigureSpec2D, axes: Any, mappable: Any | None) -> Any | None:
    for scatter_layer in spec.scatter_layers:
        valued = scatter_layer.values is not None
        scatter_artist = axes.scatter(
            scatter_layer.points[:, 0],
            scatter_layer.points[:, 1],
            c=scatter_layer.values if valued else scatter_layer.colors,
            s=scatter_layer.sizes,
            cmap=scatter_layer.cmap if valued else None,
            vmin=scatter_layer.vmin,
            vmax=scatter_layer.vmax,
            alpha=scatter_layer.alpha,
            edgecolors=scatter_layer.edgecolors,
            linewidths=scatter_layer.linewidths,
            label=scatter_layer.label,
        )
        if valued:
            mappable = scatter_artist
            if scatter_layer.colorbar_label is not None:
                colorbar = axes.figure.colorbar(scatter_artist, ax=axes)
                colorbar.set_label(scatter_layer.colorbar_label)
    return mappable


def _draw_marker_layers(spec: FigureSpec2D, axes: Any) -> None:
    for marker_layer in spec.marker_layers:
        axes.scatter(
            marker_layer.points[:, 0],
            marker_layer.points[:, 1],
            s=marker_layer.sizes,
            marker=marker_layer.marker,
            facecolors=marker_layer.facecolors,
            edgecolors=marker_layer.edgecolors,
            linewidths=marker_layer.linewidths,
            alpha=marker_layer.alpha,
            label=marker_layer.label,
        )


def _draw_line_layers(spec: FigureSpec2D, axes: Any) -> None:
    for line_layer in spec.line_layers:
        points = line_layer.points
        if line_layer.closed:
            points = np.vstack([points, points[0]])
        axes.plot(
            points[:, 0],
            points[:, 1],
            color=line_layer.color,
            linewidth=line_layer.linewidth,
            linestyle=line_layer.linestyle,
            alpha=line_layer.alpha,
            label=line_layer.label,
        )


def _draw_text_layers(spec: FigureSpec2D, axes: Any) -> None:
    for text_layer in spec.text_layers:
        bbox: dict[str, Any] | None = None
        if text_layer.bbox_facecolor is not None:
            bbox = {
                "facecolor": text_layer.bbox_facecolor,
                "edgecolor": text_layer.bbox_edgecolor or "none",
                "alpha": text_layer.bbox_alpha,
                "boxstyle": "round,pad=0.18",
            }
        axes.text(
            float(text_layer.position[0]),
            float(text_layer.position[1]),
            text_layer.text,
            color=text_layer.color,
            fontsize=text_layer.fontsize,
            ha=text_layer.ha,
            va=text_layer.va,
            rotation=text_layer.rotation,
            bbox=bbox,
            zorder=text_layer.zorder,
        )


def _draw_boundary_circle(spec: FigureSpec2D, axes: Any) -> None:
    if spec.boundary_circle_radius is None:
        return
    from matplotlib.patches import Circle

    axes.add_patch(
        Circle(
            (0.0, 0.0),
            radius=spec.boundary_circle_radius,
            fill=False,
            linewidth=spec.boundary_circle_linewidth,
            linestyle=spec.boundary_circle_linestyle,
            color=spec.boundary_circle_color,
        )
    )


def _decorate_axes(spec: FigureSpec2D, axes: Any) -> None:
    """Labels, title, aspect, limits, grid and legend, after every layer is drawn."""

    if spec.show_axes:
        axes.set_xlabel(spec.xlabel)
        axes.set_ylabel(spec.ylabel)
    else:
        axes.set_xlabel("")
        axes.set_ylabel("")
        axes.set_xticks([])
        axes.set_yticks([])
        for spine in axes.spines.values():
            spine.set_visible(False)
    if spec.title is not None:
        axes.set_title(spec.title)
    if spec.equal_aspect:
        axes.set_aspect("equal", adjustable="box")
    if spec.xlim is not None:
        axes.set_xlim(*spec.xlim)
    if spec.ylim is not None:
        axes.set_ylim(*spec.ylim)
    _expand_limits_for_text(axes, spec)
    if spec.grid:
        axes.grid(True, alpha=0.3)
    else:
        axes.grid(False)
    if (
        any(layer.label is not None for layer in spec.scatter_layers)
        or any(layer.label is not None for layer in spec.marker_layers)
        or any(layer.label is not None for layer in spec.line_layers)
    ):
        axes.legend(loc="best")

def render_multi_figure_spec_2d(spec: MultiFigureSpec2D) -> Any:
    """Render a grid of 2-D panels to one matplotlib figure.

    Panels fill ``ncols`` columns row by row. When ``shared_colorbar_label`` is
    set, one colour bar for the whole grid is drawn from the last panel's
    colours, so the panels must share their levels. Returns the figure; the
    caller closes it.
    """

    plt, _ = _matplotlib()
    n_panels = len(spec.panels)
    ncols = min(spec.ncols, n_panels)
    nrows = int(np.ceil(n_panels / ncols))
    figsize = spec.figsize or (6.0 * ncols, 5.4 * nrows)
    # A shared colour bar has to be laid out with the panels rather than after
    # them: tight_layout runs before the bar exists, so the bar would steal its
    # space from the figure edge and its tick labels would fall off the canvas.
    shared_bar = spec.shared_colorbar_label is not None
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=figsize,
        squeeze=False,
        layout="constrained" if shared_bar else None,
    )
    flat_axes = axes.ravel()
    mappable: Any | None = None
    for axis, panel in zip(flat_axes, spec.panels, strict=False):
        panel_mappable = _draw_figure_spec_2d(panel, axis)
        mappable = mappable or panel_mappable
    for axis in flat_axes[n_panels:]:
        axis.set_visible(False)
    if spec.suptitle is not None:
        fig.suptitle(spec.suptitle, y=None if shared_bar else 0.995)
    if not shared_bar:
        if spec.suptitle is not None:
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.975))
        else:
            fig.tight_layout()
    elif mappable is not None:
        colorbar = fig.colorbar(
            mappable,
            ax=list(flat_axes[:n_panels]),
            fraction=0.04,
            pad=0.02,
        )
        colorbar.set_label(spec.shared_colorbar_label)
    return fig


def _draw_scatter_layer_3d(fig: Any, axes: Any, scatter_layer: ScatterLayer3D) -> np.ndarray:
    """Draw one point layer, coloured by value (with a colour bar if labelled) or by colour."""

    color_input = scatter_layer.colors if scatter_layer.values is None else scatter_layer.values
    scatter_artist = axes.scatter(
        scatter_layer.points[:, 0],
        scatter_layer.points[:, 1],
        scatter_layer.points[:, 2],
        c=color_input,
        s=scatter_layer.sizes,
        cmap=scatter_layer.cmap if scatter_layer.values is not None else None,
        alpha=scatter_layer.alpha,
        depthshade=scatter_layer.depthshade,
        label=scatter_layer.label,
    )
    if scatter_layer.values is not None and scatter_layer.colorbar_label is not None:
        colorbar = fig.colorbar(scatter_artist, ax=axes, shrink=0.75)
        colorbar.set_label(scatter_layer.colorbar_label)
    points: np.ndarray = scatter_layer.points
    return points


def _draw_arrow_layer_3d(axes: Any, arrow_layer: ArrowLayer3D) -> np.ndarray:
    """Draw one layer of vectors from the origin, with their labels at the tips if given."""

    vectors: np.ndarray = arrow_layer.vectors
    axes.quiver(
        np.zeros(vectors.shape[0], dtype=np.float64),
        np.zeros(vectors.shape[0], dtype=np.float64),
        np.zeros(vectors.shape[0], dtype=np.float64),
        vectors[:, 0],
        vectors[:, 1],
        vectors[:, 2],
        normalize=arrow_layer.normalize,
        color=arrow_layer.color,
        linewidth=arrow_layer.linewidth,
        alpha=arrow_layer.alpha,
    )
    if arrow_layer.labels is not None:
        for vector, label in zip(vectors, arrow_layer.labels, strict=True):
            axes.text(
                float(vector[0]),
                float(vector[1]),
                float(vector[2]),
                label,
                color=arrow_layer.color,
            )
    return vectors


def _draw_unit_sphere(axes: Any, radius: float) -> np.ndarray:
    """Draw a light wireframe sphere; return the six axis extremes it spans."""

    u = np.linspace(0.0, 2.0 * np.pi, 48)
    v = np.linspace(0.0, np.pi, 24)
    x = radius * np.outer(np.cos(u), np.sin(v))
    y = radius * np.outer(np.sin(u), np.sin(v))
    z = radius * np.outer(np.ones_like(u), np.cos(v))
    axes.plot_wireframe(x, y, z, color="lightgray", linewidth=0.5, alpha=0.35)
    return np.array(
        [
            [-radius, 0.0, 0.0],
            [radius, 0.0, 0.0],
            [0.0, -radius, 0.0],
            [0.0, radius, 0.0],
            [0.0, 0.0, -radius],
            [0.0, 0.0, radius],
        ],
        dtype=np.float64,
    )


def _finish_axes_3d(axes: Any, spec: FigureSpec3D, all_points: list[np.ndarray]) -> None:
    """Labels, title, grid, equal aspect over everything drawn, and a legend if any is named."""

    axes.set_xlabel(spec.xlabel)
    axes.set_ylabel(spec.ylabel)
    axes.set_zlabel(spec.zlabel)
    if spec.title is not None:
        axes.set_title(spec.title)
    if spec.grid:
        axes.grid(True, alpha=0.3)
    else:
        axes.grid(False)
    if all_points:
        _set_equal_aspect_3d(axes, np.vstack(all_points))
    if any(layer.label is not None for layer in spec.scatter_layers):
        axes.legend(loc="best")


def render_figure_spec_3d(spec: FigureSpec3D, *, ax: Any | None = None) -> Any:
    """Render one 3-D panel to a matplotlib figure with equal axis scaling.

    Draws into ``ax`` (a 3-D axes) when given, otherwise into a new figure.
    Returns the figure; the caller closes it.
    """

    plt, _ = _matplotlib()
    if ax is None:
        fig = plt.figure(figsize=(7.0, 6.2))
        axes = fig.add_subplot(111, projection="3d")
    else:
        axes = ax
        fig = axes.figure
    all_points: list[np.ndarray] = []
    for scatter_layer in spec.scatter_layers:
        all_points.append(_draw_scatter_layer_3d(fig, axes, scatter_layer))
    for arrow_layer in spec.arrow_layers:
        all_points.append(_draw_arrow_layer_3d(axes, arrow_layer))
    if spec.unit_sphere_radius is not None:
        all_points.append(_draw_unit_sphere(axes, spec.unit_sphere_radius))
    _finish_axes_3d(axes, spec, all_points)
    fig.tight_layout()
    return fig


def save_documentation_figure_svg(figure: Figure, path: str | Path) -> Path:
    """Render a figure specification to a canonical documentation SVG.

    For repository-tracked figures under ``docs/figures/`` only. Runtime
    plotting returns ordinary Matplotlib figures instead; SVG byte baselines
    are deliberately not used for routine regression testing.
    """

    destination = Path(path)
    if destination.suffix.lower() != ".svg":
        raise ValueError("Documentation figures must be saved with a .svg suffix.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, format="svg", bbox_inches="tight")
    return destination
