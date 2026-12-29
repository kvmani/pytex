"""Drawing a crystal scene with matplotlib.

Private part of :mod:`pytex.plotting.crystal3d`, which re-exports its public names.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import product
from typing import Any

import numpy as np

from pytex.core._arrays import as_float_array
from pytex.core.lattice import CrystalDirection, CrystalPlane, Phase
from pytex.plotting._crystal3d_glyphs import (
    CrystalCellOverlay,
    CrystalDirectionOverlay,
    CrystalPlaneOverlay,
    CrystalScene,
    _matplotlib,
    _merged_style_overrides,
)
from pytex.plotting._crystal3d_scene import build_crystal_scene
from pytex.plotting._crystal_mesh import (
    _accumulate_crystal_mesh,
    _to_rgb,
)
from pytex.plotting.frames import add_frame_indicator
from pytex.plotting.styles import resolve_style


def _view_angles_from_direction(direction: np.ndarray) -> tuple[float, float]:
    vector = np.asarray(direction, dtype=np.float64)
    vector = vector / np.linalg.norm(vector)
    azim = float(np.rad2deg(np.arctan2(vector[1], vector[0])))
    elev = float(np.rad2deg(np.arcsin(vector[2])))
    return elev, azim


def _normalize_light_direction(direction: Any) -> np.ndarray:
    vector = as_float_array(direction, shape=(3,))
    norm = np.linalg.norm(vector)
    if np.isclose(norm, 0.0):
        raise ValueError("crystal.light_direction must be non-zero.")
    return vector / norm


def _view_vector_from_angles(elev_deg: float, azim_deg: float) -> np.ndarray:
    """Unit vector from the scene toward the matplotlib camera."""

    elev = np.deg2rad(elev_deg)
    azim = np.deg2rad(azim_deg)
    return np.array(
        [np.cos(elev) * np.cos(azim), np.cos(elev) * np.sin(azim), np.sin(elev)],
        dtype=np.float64,
    )


def _apply_depth_cue(
    faces: np.ndarray,
    colors: np.ndarray,
    *,
    elev_deg: float,
    azim_deg: float,
    strength: float,
    background: str,
) -> np.ndarray:
    """Fade mesh face colors toward the background with distance from the viewer.

    VESTA-style depth cueing ("fog") computed for the initial view direction:
    faces farther along the line of sight blend toward the background color by
    up to ``strength``. Static per render — an interactively rotated axes keeps
    the fade of the export view, which is the publication use case.
    """

    if strength <= 0.0 or faces.shape[0] == 0:
        return colors
    view = _view_vector_from_angles(elev_deg, azim_deg)
    depth = faces.mean(axis=1) @ view
    span = float(np.max(depth) - np.min(depth))
    if span <= 1e-12:
        return colors
    nearness = (depth - float(np.min(depth))) / span
    fade = float(np.clip(strength, 0.0, 1.0)) * (1.0 - nearness)
    background_rgb = np.asarray(_to_rgb(background), dtype=np.float64)
    faded = colors.copy()
    faded[:, :3] = colors[:, :3] * (1.0 - fade[:, None]) + background_rgb[None, :] * fade[:, None]
    return faded


def _zoom_to_fit(
    axes: Any,
    *,
    spans: np.ndarray,
    center: np.ndarray,
    crystal_style: dict[str, Any],
) -> None:
    """Scale the axes so the structure fills the frame it is drawn in.

    A 3D axes sizes its bounding cube to stay inside the frame under *any*
    rotation, so at a fixed publication view most of the canvas is dead space
    and the structure reads as a small object floating in white. The corners of
    the data box are projected through the live camera and the axes is zoomed by
    whatever slack that projection leaves, capped so a strongly anisotropic cell
    (a layered structure with c >> a) can never be zoomed past the frame edge.
    """

    from mpl_toolkits.mplot3d import proj3d

    limit = float(crystal_style.get("view_zoom_limit", 1.6))
    fill = float(crystal_style.get("view_fill_fraction", 0.94))
    figure = axes.figure
    figure.canvas.draw()
    half = 0.5 * np.asarray(spans, dtype=np.float64)
    offsets = np.array(list(product((-1.0, 1.0), repeat=3)), dtype=np.float64)
    corners = np.asarray(center, dtype=np.float64)[None, :] + offsets * half[None, :]
    projected_x, projected_y, _ = proj3d.proj_transform(
        corners[:, 0], corners[:, 1], corners[:, 2], axes.get_proj()
    )
    display = axes.transData.transform(np.column_stack([projected_x, projected_y]))
    width = float(display[:, 0].max() - display[:, 0].min())
    height = float(display[:, 1].max() - display[:, 1].min())
    if width <= 1e-9 or height <= 1e-9:
        return
    window = axes.get_window_extent()
    zoom = min(fill * window.width / width, fill * window.height / height)
    # Below 1.0 the structure is overflowing the frame and must shrink; above,
    # it is floating in dead space and may grow up to the configured cap.
    zoom = float(np.clip(zoom, 0.4, limit))
    if abs(zoom - 1.0) > 1e-3:
        axes.set_box_aspect(axes.get_box_aspect(), zoom=zoom)


def _draw_crystal_frame(axes: Any, scene: CrystalScene, crystal_style: dict[str, Any]) -> None:
    """Draw the lattice box edges and any unit-cell overlays for one scene."""

    _, poly3d_collection = _matplotlib()
    lattice_linewidth = float(crystal_style.get("lattice_linewidth", 1.2))
    for edge in scene.lattice_edges:
        axes.plot(
            edge[:, 0],
            edge[:, 1],
            edge[:, 2],
            color=crystal_style["lattice_color"],
            linewidth=lattice_linewidth,
        )
    for cell in scene.cells:
        if cell.faces_angstrom:
            axes.add_collection3d(
                poly3d_collection(
                    list(cell.faces_angstrom),
                    facecolors=cell.color,
                    edgecolors="none",
                    linewidths=0.0,
                    alpha=cell.face_alpha,
                )
            )
        for edge in cell.edges_angstrom:
            axes.plot(
                edge[:, 0],
                edge[:, 1],
                edge[:, 2],
                color=cell.color,
                alpha=cell.alpha,
                linewidth=cell.linewidth,
            )


def _draw_crystal_planes_and_directions(
    axes: Any,
    scene: CrystalScene,
    crystal_style: dict[str, Any],
    *,
    scene_span: float,
) -> None:
    """Draw plane patches (with labels) and direction quivers (with labels)."""

    _, poly3d_collection = _matplotlib()
    for plane in scene.planes:
        axes.add_collection3d(
            poly3d_collection(
                [plane.vertices_angstrom],
                facecolors=plane.color,
                edgecolors=plane.color,
                linewidths=0.8,
                alpha=plane.alpha,
            )
        )
        if plane.label:
            # Anchor the label on the plane's rim rather than its centroid. A
            # centroid label lands in the middle of the atom cloud, where it is
            # hidden behind spheres and collides with the label of any second
            # plane cutting through the same region.
            vertices = plane.vertices_angstrom
            center = np.mean(vertices, axis=0)
            rim = vertices[int(np.argmax(np.linalg.norm(vertices - center, axis=1)))]
            outward = rim - center
            outward_norm = float(np.linalg.norm(outward))
            outward = outward / outward_norm if outward_norm > 1e-9 else np.zeros(3)
            offset = plane.annotation_style.offset_fraction * scene_span * (
                plane.normal_angstrom + 1.6 * outward
            )
            axes.text(
                rim[0] + offset[0],
                rim[1] + offset[1],
                rim[2] + offset[2],
                plane.label,
                color=plane.annotation_style.color or plane.color,
                fontsize=plane.annotation_style.fontsize,
                ha="center",
                va="center",
                zorder=10,
            )
    direction_arrow_ratio = float(crystal_style["direction_arrow_ratio"])
    direction_linewidth = float(crystal_style["direction_linewidth"])
    for direction in scene.directions:
        vector = direction.end_angstrom - direction.start_angstrom
        axes.quiver(
            direction.start_angstrom[0],
            direction.start_angstrom[1],
            direction.start_angstrom[2],
            vector[0],
            vector[1],
            vector[2],
            color=direction.color,
            alpha=direction.alpha,
            arrow_length_ratio=direction_arrow_ratio,
            linewidth=direction_linewidth,
        )
        if direction.label:
            unit = vector / np.linalg.norm(vector)
            offset = direction.annotation_style.offset_fraction * scene_span * unit
            label_point = direction.end_angstrom + offset
            axes.text(
                label_point[0],
                label_point[1],
                label_point[2],
                direction.label,
                color=direction.annotation_style.color or direction.color,
                fontsize=direction.annotation_style.fontsize,
                ha="center",
                va="center",
                zorder=10,
            )


def _crystal_figure_axes(
    plt: Any,
    ax: Any | None,
    common: Mapping[str, Any],
    crystal_style: dict[str, Any],
    *,
    projection: str,
) -> tuple[Any, Any]:
    """The figure and 3-D axes to draw on: the given axes, or a new styled figure."""

    if ax is None:
        fig = plt.figure(
            figsize=tuple(common["figure"]["figsize"]),
            dpi=int(common["figure"]["dpi"]),
            facecolor=crystal_style["background"],
        )
        axes = fig.add_subplot(111, projection="3d", proj_type=projection)
    else:
        axes = ax
        fig = axes.figure
    return fig, axes


def _resolved_view_angles(
    scene: CrystalScene,
    view_direction: CrystalDirection | np.ndarray | None,
    view_preset: str | None,
    *,
    elev_deg: float,
    azim_deg: float,
) -> tuple[float, float]:
    """The camera elevation and azimuth: along a direction, down a cell axis, or as given."""

    if view_direction is not None:
        if isinstance(view_direction, CrystalDirection):
            return _view_angles_from_direction(view_direction.unit_vector)
        return _view_angles_from_direction(np.asarray(view_direction, dtype=np.float64))
    if view_preset is not None:
        axis_index = {"a": 0, "b": 1, "c": 2}.get(view_preset.lower())
        if axis_index is None:
            raise ValueError("view_preset must be one of 'a', 'b', or 'c'.")
        lattice_vector = scene.phase.lattice.direct_basis().matrix[:, axis_index]
        return _view_angles_from_direction(lattice_vector / np.linalg.norm(lattice_vector))
    return elev_deg, azim_deg


def _add_crystal_mesh(
    axes: Any,
    scene: CrystalScene,
    crystal_style: dict[str, Any],
    poly3d_collection: Any,
    *,
    light_direction: np.ndarray,
    elev_deg: float,
    azim_deg: float,
) -> None:
    """Draw every atom and bond as one depth-cued mesh.

    Atoms and bonds accumulate into ONE Poly3DCollection so matplotlib depth-sorts every face
    globally: bonds correctly disappear behind atoms (and vice versa) from any viewing angle,
    which per-artist painter's ordering cannot guarantee.
    """

    camera_direction = _view_vector_from_angles(elev_deg, azim_deg)
    mesh_faces, mesh_colors = _accumulate_crystal_mesh(
        axes,
        scene,
        crystal_style,
        light_direction=light_direction,
        view_direction=camera_direction,
    )
    if not mesh_faces:
        return
    all_faces = np.concatenate(mesh_faces, axis=0)
    all_colors = _apply_depth_cue(
        all_faces,
        np.concatenate(mesh_colors, axis=0),
        elev_deg=elev_deg,
        azim_deg=azim_deg,
        strength=float(crystal_style.get("depth_cue_strength", 0.0)),
        background=str(crystal_style["background"]),
    )
    # Each quad is stroked in its own face colour. With `edgecolors="none"`
    # matplotlib antialiases every quad against the background, and the
    # hairline gaps between neighbouring quads read as a wireframe grid
    # drawn over each sphere. Stroking the seam closed is what makes the
    # surfaces render as solid bodies.
    mesh = poly3d_collection(
        all_faces,
        facecolors=all_colors,
        edgecolors=all_colors,
        linewidths=float(crystal_style.get("mesh_seam_linewidth", 0.3)),
    )
    mesh.set_zsort("average")
    axes.add_collection3d(mesh)


def _fit_crystal_view(
    axes: Any,
    scene: CrystalScene,
    crystal_style: dict[str, Any],
    *,
    elev_deg: float,
    azim_deg: float,
) -> None:
    """Size the axes to the scene, keep equal units on all three axes, and set the camera.

    Per-axis limits are sized to the data, with a matching box aspect. A single cubic bounding
    box wastes most of the canvas on an elongated cell (a layered structure with c >> a shrinks
    to a sliver); scaling the box the same way as the limits keeps the units-per-inch identical
    on all three axes, so spheres still render round.
    """

    bounds = scene.bounds()
    center = 0.5 * (bounds[0] + bounds[1])
    extent = np.asarray(bounds[1] - bounds[0], dtype=np.float64)
    pad = 1.0 + 2.0 * float(crystal_style.get("view_padding_fraction", 0.05))
    spans = np.maximum(extent * pad, float(np.max(extent)) * 0.15 + 1e-6)
    for setter, axis in (
        (axes.set_xlim, 0),
        (axes.set_ylim, 1),
        (axes.set_zlim, 2),
    ):
        half = 0.5 * float(spans[axis])
        setter(center[axis] - half, center[axis] + half)
    axes.set_box_aspect(tuple(spans / float(np.max(spans))))
    axes.view_init(elev=elev_deg, azim=azim_deg)
    _zoom_to_fit(axes, spans=spans, center=center, crystal_style=crystal_style)


def _add_species_legend(axes: Any, scene: CrystalScene) -> None:
    """A legend with one marker per species, in the colour of its first atom."""

    from matplotlib.lines import Line2D

    species_colors: dict[str, str] = {}
    for atom in scene.atoms:
        species_colors.setdefault(atom.species, atom.color)
    handles = [
        Line2D(
            [0.0],
            [0.0],
            marker="o",
            linestyle="none",
            markersize=9,
            markerfacecolor=color,
            markeredgecolor="#334155",
            markeredgewidth=0.4,
            label=species,
        )
        for species, color in sorted(species_colors.items())
    ]
    axes.legend(handles=handles, loc="upper right", framealpha=0.85)


def _finish_crystal_axes(
    axes: Any, scene: CrystalScene, crystal_style: dict[str, Any]
) -> None:
    """Grid, panes, axis labels (or none) and title, as the style asks."""

    if bool(crystal_style.get("hide_grid", True)):
        axes.grid(False)
    pane_rgba = (*_to_rgb(crystal_style["background"]), float(crystal_style["pane_alpha"]))
    axes.xaxis.set_pane_color(pane_rgba)
    axes.yaxis.set_pane_color(pane_rgba)
    axes.zaxis.set_pane_color(pane_rgba)
    if bool(crystal_style.get("show_axes", False)):
        axes.set_xlabel(scene.phase.crystal_frame.axes[0], color=crystal_style["axis_label_color"])
        axes.set_ylabel(scene.phase.crystal_frame.axes[1], color=crystal_style["axis_label_color"])
        axes.set_zlabel(scene.phase.crystal_frame.axes[2], color=crystal_style["axis_label_color"])
        axes.tick_params(colors=crystal_style["axis_label_color"])
    else:
        axes.set_axis_off()
    if bool(crystal_style.get("show_title", True)):
        axes.set_title(f"{scene.phase.name} Crystal Structure")


def plot_crystal_structure_3d(
    scene_or_phase: CrystalScene | Phase,
    *,
    repeats: tuple[int, int, int] = (1, 1, 1),
    render_style: str = "ball_and_stick",
    show_bonds: bool = True,
    bond_tolerance_angstrom: float = 0.45,
    include_boundary_atoms: bool = True,
    polyhedra_species: tuple[str, ...] = (),
    plane_hkls: tuple[tuple[int, int, int], ...] = (),
    plane_overlays: tuple[CrystalPlane | CrystalPlaneOverlay, ...] = (),
    direction_overlays: tuple[CrystalDirection | CrystalDirectionOverlay, ...] = (),
    show_unit_cells: bool = False,
    hexagonal_prism: bool = False,
    cell_overlays: tuple[CrystalCellOverlay, ...] = (),
    slab_hkl: tuple[int, int, int] | None = None,
    slab_thickness_angstrom: float | None = None,
    atom_label_mode: str = "none",
    site_vectors: Mapping[str, Any] | None = None,
    theme: str = "journal",
    style_path: str | None = None,
    style_overrides: dict[str, Any] | None = None,
    elev_deg: float = 22.0,
    azim_deg: float = 34.0,
    projection: str = "persp",
    view_direction: CrystalDirection | np.ndarray | None = None,
    view_preset: str | None = None,
    show_legend: bool = False,
    show_frame_indicator: bool = False,
    frame_indicator_loc: str = "lower left",
    ax: Any | None = None,
) -> Any:
    """Render a crystal scene (or phase) as a VESTA-class 3D figure.

    ``render_style`` switches the whole visual system in one keyword:
    ``"ball_and_stick"``, ``"space_filling"``, ``"stick"``, ``"wireframe"``, or
    ``"polyhedral"`` (see `build_crystal_scene`). ``view_preset`` selects a
    crystallographic viewing direction by name ("a", "b", or "c": look along
    that lattice vector); ``view_direction`` accepts an arbitrary vector or
    `CrystalDirection` and wins over the preset. ``show_legend`` adds a
    per-species color legend. Set the ``depth_cue_strength`` style key above
    zero for VESTA-style distance fog computed for the initial view.

    ``show_frame_indicator`` adds a small `pytex.plotting.frames` gizmo in the
    chosen corner showing where the phase's crystal axes point *in the rendered
    view*, so a reader can tell the orientation at a glance even when the camera
    is set by a crystallographic direction rather than by angles. The gizmo is
    drawn at the figure's own ``elev_deg``/``azim_deg``, so it always agrees with
    the scene. Off by default, so existing figures are unchanged.
    """

    plt, poly3d_collection = _matplotlib()
    effective_overrides = _merged_style_overrides(render_style, style_overrides)
    style = resolve_style(theme=theme, style_path=style_path, overrides=effective_overrides)
    common = style["common"]
    crystal_style = style["crystal"]
    if isinstance(scene_or_phase, CrystalScene):
        scene = scene_or_phase
    else:
        scene = build_crystal_scene(
            scene_or_phase,
            repeats=repeats,
            render_style=render_style,
            show_bonds=show_bonds,
            bond_tolerance_angstrom=bond_tolerance_angstrom,
            include_boundary_atoms=include_boundary_atoms,
            polyhedra_species=polyhedra_species,
            plane_hkls=plane_hkls,
            plane_overlays=plane_overlays,
            direction_overlays=direction_overlays,
            show_unit_cells=show_unit_cells,
            hexagonal_prism=hexagonal_prism,
            cell_overlays=cell_overlays,
            slab_hkl=slab_hkl,
            slab_thickness_angstrom=slab_thickness_angstrom,
            atom_label_mode=atom_label_mode,
            site_vectors=site_vectors,
            theme=theme,
            style_path=style_path,
            style_overrides=style_overrides,
        )
    fig, axes = _crystal_figure_axes(plt, ax, common, crystal_style, projection=projection)
    axes.set_facecolor(crystal_style["background"])
    light_direction = _normalize_light_direction(crystal_style["light_direction"])
    # resolve the viewing direction FIRST so depth cueing can fade along it
    elev_deg, azim_deg = _resolved_view_angles(
        scene, view_direction, view_preset, elev_deg=elev_deg, azim_deg=azim_deg
    )
    _draw_crystal_frame(axes, scene, crystal_style)
    _add_crystal_mesh(
        axes,
        scene,
        crystal_style,
        poly3d_collection,
        light_direction=light_direction,
        elev_deg=elev_deg,
        azim_deg=azim_deg,
    )
    scene_span = float(np.max(scene.bounds()[1] - scene.bounds()[0]) + 1e-6)
    _draw_crystal_planes_and_directions(axes, scene, crystal_style, scene_span=scene_span)
    _fit_crystal_view(axes, scene, crystal_style, elev_deg=elev_deg, azim_deg=azim_deg)
    if show_legend and scene.atoms:
        _add_species_legend(axes, scene)
    _finish_crystal_axes(axes, scene, crystal_style)
    if show_frame_indicator:
        # The lattice basis columns are the a/b/c edge vectors in crystal
        # Cartesian coordinates, which is the space the scene is drawn in, so an
        # oblique cell's gizmo leans the way the cell does.
        add_frame_indicator(
            axes,
            scene.phase.crystal_frame,
            loc=frame_indicator_loc,
            basis=scene.phase.lattice.direct_basis().matrix,
            elev_deg=elev_deg,
            azim_deg=azim_deg,
            label_frame=True,
        )
    fig.tight_layout()
    return fig
