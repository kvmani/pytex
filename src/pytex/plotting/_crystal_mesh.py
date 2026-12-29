"""Matplotlib mesh rendering of a crystal scene: lit spheres, bond cylinders and polyhedra.

Also the two colour conversions the scene builder shares with it. Private helpers of
:mod:`pytex.plotting.crystal3d`, which builds the scene these draw.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from pytex.plotting.crystal3d import (
        CrystalAtomGlyph,
        CrystalScene,
    )


def _to_hex(color: Any) -> str:
    """``matplotlib.colors.to_hex``, imported on demand.

    matplotlib is a required dependency, but a heavy one, and the repository
    forbids import-time coupling to heavy scientific stacks: a module-level
    ``from matplotlib.colors import to_hex`` would make every ``import pytex``
    pay for it. Importing inside the call costs one cached dict lookup.
    """

    from matplotlib.colors import to_hex

    return str(to_hex(color))


def _to_rgb(color: Any) -> tuple[float, float, float]:
    """``matplotlib.colors.to_rgb``, imported on demand. See :func:`_to_hex`."""

    from matplotlib.colors import to_rgb
    red, green, blue = to_rgb(color)
    return (float(red), float(green), float(blue))


@lru_cache(maxsize=8)
def _unit_sphere_quads(resolution: int) -> tuple[np.ndarray, np.ndarray]:
    """Quad faces and outward face normals of a unit sphere at the origin.

    Cached per resolution: every atom reuses the same unit mesh, scaled and
    translated by the renderer. Faces have shape ``(n_faces, 4, 3)``, normals
    ``(n_faces, 3)``.
    """

    if resolution < 4:
        raise ValueError("sphere mesh resolution must be at least 4.")
    u = np.linspace(0.0, 2.0 * np.pi, resolution)
    v = np.linspace(0.0, np.pi, resolution)
    uu, vv = np.meshgrid(u, v, indexing="xy")
    vertices = np.stack(
        [np.cos(uu) * np.sin(vv), np.sin(uu) * np.sin(vv), np.cos(vv)], axis=-1
    )
    quads = np.stack(
        [vertices[:-1, :-1], vertices[:-1, 1:], vertices[1:, 1:], vertices[1:, :-1]],
        axis=2,
    ).reshape(-1, 4, 3)
    centers = quads.mean(axis=1)
    lengths = np.linalg.norm(centers, axis=1, keepdims=True)
    normals = centers / np.where(lengths == 0.0, 1.0, lengths)
    quads.setflags(write=False)
    normals.setflags(write=False)
    return quads, normals


def _sector_quad_mask(
    quads: np.ndarray,
    start_fraction: float,
    span_fraction: float,
) -> np.ndarray:
    """Boolean mask of unit-sphere quads inside an azimuthal occupancy sector.

    The sector covers ``[start, start + span)`` as fractions of one full turn
    about +z (VESTA's pie-slice convention for partially occupied sites), with
    wrap-around handled. Quads are selected by their center azimuth.
    """

    if span_fraction <= 0.0:
        return np.zeros(quads.shape[0], dtype=bool)
    if span_fraction >= 1.0 - 1e-12:
        return np.ones(quads.shape[0], dtype=bool)
    centers = quads.mean(axis=1)
    azimuth_fraction = np.mod(np.arctan2(centers[:, 1], centers[:, 0]), 2.0 * np.pi) / (
        2.0 * np.pi
    )
    offset = np.mod(azimuth_fraction - float(start_fraction), 1.0)
    return np.asarray(offset < float(span_fraction))


def _cylinder_quads(
    start: np.ndarray,
    end: np.ndarray,
    radius: float,
    *,
    resolution: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Quad faces and outward face normals of an open cylinder start -> end."""

    axis = end - start
    length = np.linalg.norm(axis)
    if np.isclose(length, 0.0):
        raise ValueError("Bond cylinder requires distinct start and end points.")
    direction = axis / length
    trial = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if np.isclose(abs(float(np.dot(trial, direction))), 1.0, atol=1e-8):
        trial = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u_axis = np.cross(direction, trial)
    u_axis /= np.linalg.norm(u_axis)
    v_axis = np.cross(direction, u_axis)
    theta = np.linspace(0.0, 2.0 * np.pi, resolution)
    ring = np.cos(theta)[:, None] * u_axis[None, :] + np.sin(theta)[:, None] * v_axis[None, :]
    bottom = start[None, :] + radius * ring
    top = end[None, :] + radius * ring
    faces = np.stack([bottom[:-1], bottom[1:], top[1:], top[:-1]], axis=1)
    normals = ring[:-1] + ring[1:]
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.where(lengths == 0.0, 1.0, lengths)
    return faces, normals


def _lit_face_colors(
    color: str,
    normals: np.ndarray,
    *,
    alpha: float,
    light_direction: np.ndarray,
    view_direction: np.ndarray,
    ambient: float,
    diffuse: float,
    specular: float,
    shininess: float,
) -> np.ndarray:
    """Blinn-Phong-style RGBA per face for ``(n, 3)`` outward unit normals.

    Lambert diffuse plus a camera-aware specular highlight, matching the
    ball-and-stick look of dedicated crystal viewers. Returns ``(n, 4)``
    facecolors.
    """

    base_rgb = np.asarray(_to_rgb(color), dtype=np.float64)
    lambert = np.clip(normals @ light_direction, 0.0, 1.0)
    reflected = 2.0 * lambert[:, None] * normals - light_direction
    reflected_norm = np.linalg.norm(reflected, axis=-1, keepdims=True)
    reflected = np.divide(reflected, np.where(reflected_norm == 0.0, 1.0, reflected_norm))
    specular_term = np.clip(reflected @ view_direction, 0.0, 1.0) ** shininess
    intensity = np.clip(ambient + diffuse * lambert, 0.0, 1.35)
    rgb = np.clip(base_rgb[None, :] * intensity[:, None], 0.0, 1.0)
    rgb = np.clip(rgb + specular * specular_term[:, None], 0.0, 1.0)
    alpha_column = np.full((normals.shape[0], 1), alpha, dtype=np.float64)
    return np.concatenate([rgb, alpha_column], axis=-1)


def _accumulate_crystal_mesh(
    axes: Any,
    scene: CrystalScene,
    crystal_style: dict[str, Any],
    *,
    light_direction: np.ndarray,
    view_direction: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Accumulate lit atom/bond/polyhedron faces for one scene.

    Returns ``(mesh_faces, mesh_colors)`` lists that the caller concatenates into
    a single depth-sorted `Poly3DCollection`; sharing one collection across every
    scene in a composite figure is what keeps global occlusion correct. Line-mode
    bonds, scatter-mode atoms, and polyhedron edges are per-scene artists and are
    drawn directly onto ``axes`` here.
    """

    mesh_faces: list[np.ndarray] = []
    mesh_colors: list[np.ndarray] = []
    lighting = _MeshLighting(
        light_direction=light_direction,
        view_direction=view_direction,
        ambient=float(crystal_style["light_ambient"]),
        diffuse=float(crystal_style["light_diffuse"]),
        specular=float(crystal_style["light_specular"]),
    )
    bond_render_mode = str(crystal_style.get("bond_render_mode", "cylinder")).lower()
    if bond_render_mode == "line":
        _draw_line_bonds(axes, scene, crystal_style)
    else:
        _append_bond_cylinders(scene, crystal_style, lighting, mesh_faces, mesh_colors)
    if scene.atoms:
        atom_render_mode = str(crystal_style.get("atom_render_mode", "sphere")).lower()
        if atom_render_mode == "scatter":
            _draw_scatter_atoms(axes, scene, crystal_style)
        elif atom_render_mode != "none":  # "none": wireframe, bond network only
            _append_atom_spheres(scene, crystal_style, lighting, mesh_faces, mesh_colors)
        _draw_atom_labels(axes, scene, crystal_style)
    _append_polyhedra(axes, scene, lighting, mesh_faces, mesh_colors)
    return mesh_faces, mesh_colors


@dataclass(frozen=True)
class _MeshLighting:
    """The Phong lighting shared by every lit face of one scene."""

    light_direction: np.ndarray
    view_direction: np.ndarray
    ambient: float
    diffuse: float
    specular: float

    def colors(
        self, color: str, normals: np.ndarray, *, alpha: float, specular: float, shininess: float
    ) -> np.ndarray:
        return _lit_face_colors(
            color,
            normals,
            alpha=alpha,
            light_direction=self.light_direction,
            view_direction=self.view_direction,
            ambient=self.ambient,
            diffuse=self.diffuse,
            specular=specular,
            shininess=shininess,
        )


def _draw_line_bonds(axes: Any, scene: CrystalScene, crystal_style: dict[str, Any]) -> None:
    for bond in scene.bonds:
        for segment_start, segment_end, segment_color in bond.half_segments():
            axes.plot(
                [segment_start[0], segment_end[0]],
                [segment_start[1], segment_end[1]],
                [segment_start[2], segment_end[2]],
                color=segment_color,
                alpha=bond.alpha,
                linewidth=float(crystal_style["bond_radius"]),
            )


def _append_bond_cylinders(
    scene: CrystalScene,
    crystal_style: dict[str, Any],
    lighting: _MeshLighting,
    mesh_faces: list[np.ndarray],
    mesh_colors: list[np.ndarray],
) -> None:
    resolution = int(crystal_style["bond_surface_resolution"])
    shininess = float(crystal_style["bond_shininess"])
    specular = float(crystal_style["bond_specular_strength"]) * lighting.specular
    for bond in scene.bonds:
        for segment_start, segment_end, segment_color in bond.half_segments():
            faces, normals = _cylinder_quads(
                segment_start, segment_end, bond.radius_angstrom, resolution=resolution
            )
            mesh_faces.append(faces)
            mesh_colors.append(
                lighting.colors(
                    segment_color,
                    normals,
                    alpha=bond.alpha,
                    specular=specular,
                    shininess=shininess,
                )
            )


def _draw_scatter_atoms(axes: Any, scene: CrystalScene, crystal_style: dict[str, Any]) -> None:
    positions = np.vstack([atom.position_angstrom for atom in scene.atoms])
    sizes = np.array(
        [(atom.radius_angstrom * 175.0) ** 2 for atom in scene.atoms], dtype=np.float64
    )
    axes.scatter(
        positions[:, 0],
        positions[:, 1],
        positions[:, 2],
        s=sizes,
        c=[atom.color for atom in scene.atoms],
        alpha=float(crystal_style["atom_alpha"]),
        edgecolors=crystal_style["atom_edgecolor"],
        linewidths=float(crystal_style["atom_edgewidth"]),
    )


def _append_atom_spheres(
    scene: CrystalScene,
    crystal_style: dict[str, Any],
    lighting: _MeshLighting,
    mesh_faces: list[np.ndarray],
    mesh_colors: list[np.ndarray],
) -> None:
    """Lit sphere meshes, cut into VESTA occupancy sectors for partial sites."""

    shininess = float(crystal_style["atom_shininess"])
    specular = float(crystal_style["atom_specular_strength"]) * lighting.specular
    alpha = float(crystal_style["atom_alpha"])
    vacancy_color = str(crystal_style.get("vacancy_color", "#ffffff"))
    unit_quads, unit_normals = _unit_sphere_quads(int(crystal_style["atom_surface_resolution"]))

    def append_sector(atom: CrystalAtomGlyph, mask: np.ndarray | None, color: str) -> None:
        quads = unit_quads if mask is None else unit_quads[mask]
        normals = unit_normals if mask is None else unit_normals[mask]
        mesh_faces.append(atom.position_angstrom[None, None, :] + atom.radius_angstrom * quads)
        mesh_colors.append(
            lighting.colors(color, normals, alpha=alpha, specular=specular, shininess=shininess)
        )

    for atom in scene.atoms:
        if atom.is_full_sphere:
            append_sector(atom, None, atom.color)
            continue
        # VESTA occupancy pie: this glyph's species sector, plus the
        # vacancy remainder when this glyph closes an underfilled site
        occupied = _sector_quad_mask(unit_quads, atom.sector_start, atom.occupancy)
        if np.any(occupied):
            append_sector(atom, occupied, atom.color)
        if atom.vacancy_fraction > 1e-9:
            vacant = _sector_quad_mask(
                unit_quads, atom.sector_start + atom.occupancy, atom.vacancy_fraction
            )
            if np.any(vacant):
                append_sector(atom, vacant, vacancy_color)


def _draw_atom_labels(axes: Any, scene: CrystalScene, crystal_style: dict[str, Any]) -> None:
    label_fontsize = float(crystal_style.get("atom_label_fontsize", 10.0))
    label_color = str(crystal_style.get("atom_label_color", "#111111"))
    for atom in scene.atoms:
        if atom.label:
            axes.text(
                atom.position_angstrom[0],
                atom.position_angstrom[1],
                atom.position_angstrom[2] + 1.15 * atom.radius_angstrom,
                atom.label,
                color=label_color,
                fontsize=label_fontsize,
                ha="center",
            )


def _append_polyhedra(
    axes: Any,
    scene: CrystalScene,
    lighting: _MeshLighting,
    mesh_faces: list[np.ndarray],
    mesh_colors: list[np.ndarray],
) -> None:
    for polyhedron in scene.polyhedra:
        # triangles ride in the same depth-sorted mesh as degenerate quads
        triangles = polyhedron.triangles_angstrom
        mesh_faces.append(np.concatenate([triangles, triangles[:, 2:3, :]], axis=1))
        mesh_colors.append(
            lighting.colors(
                polyhedron.color,
                polyhedron.face_normals,
                alpha=polyhedron.alpha,
                specular=0.0,
                shininess=1.0,
            )
        )
        for triangle in triangles:
            closed = np.vstack([triangle, triangle[0]])
            axes.plot(
                closed[:, 0],
                closed[:, 1],
                closed[:, 2],
                color=polyhedron.edge_color,
                linewidth=polyhedron.edge_width,
                alpha=min(1.0, polyhedron.alpha + 0.25),
            )
