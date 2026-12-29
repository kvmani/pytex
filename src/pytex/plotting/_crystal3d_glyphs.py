"""Render styles and the glyphs and overlays a crystal scene is made of.

Private part of :mod:`pytex.plotting.crystal3d`, which re-exports its public names.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pytex.core._arrays import as_float_array
from pytex.core.lattice import CrystalDirection, CrystalPlane, Phase
from pytex.plotting.primitives import (
    Transform3D,
)
from pytex.plotting.styles import _deep_merge

# VESTA-style render presets: each maps to style overrides (and build behavior)
# so one keyword switches the whole visual system. User style_overrides win.
_RENDER_STYLE_OVERRIDES: dict[str, dict[str, Any]] = {
    "ball_and_stick": {},
    "space_filling": {
        "atom_radius_scale": 1.0,
        "atom_radius_kind": "atomic",
    },
    "stick": {
        "atom_radius_scale": 0.24,
        "bond_radius_scale": 1.0,
    },
    "wireframe": {
        # VESTA wireframe: the bond network alone, no atom bodies
        "bond_render_mode": "line",
        "atom_render_mode": "none",
        "atom_radius_scale": 0.3,
    },
    "polyhedral": {
        "atom_radius_scale": 0.4,
    },
}


# Minimum Euclidean sRGB separation between two species colours in one scene.
# Tuned so Jmol's Ni/Cl greens separate while chemically distinct pairs keep
# their exact CPK colours.
_SPECIES_COLOR_MIN_DISTANCE = 0.30


def _merged_style_overrides(
    render_style: str,
    style_overrides: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Merge a render-style preset under any explicit user overrides."""

    if render_style not in _RENDER_STYLE_OVERRIDES:
        raise ValueError(
            f"render_style must be one of {sorted(_RENDER_STYLE_OVERRIDES)!r}, "
            f"received {render_style!r}."
        )
    preset = _RENDER_STYLE_OVERRIDES[render_style]
    if not preset:
        return style_overrides
    merged: dict[str, Any] = {"crystal": dict(preset)}
    if style_overrides is not None:
        merged = _deep_merge(merged, style_overrides)
    return merged


def _matplotlib() -> tuple[Any, Any]:
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    return plt, Poly3DCollection


@dataclass(frozen=True, slots=True)
class CrystalAtomGlyph:
    """A rendered atom: position and display radius in angstrom, CPK color.

    Partially occupied and shared (mixed-species) sites carry VESTA-style
    sector metadata: the sphere is divided azimuthally, this glyph paints the
    fraction ``[sector_start, sector_start + occupancy)`` of one full turn in
    its species color, and ``vacancy_fraction`` (set on the last glyph of a
    shared site) paints the unoccupied remainder in the theme vacancy color.
    Fully occupied sites keep the defaults and render as plain spheres.
    """

    position_angstrom: np.ndarray
    species: str
    radius_angstrom: float
    color: str
    alpha: float
    occupancy: float = 1.0
    sector_start: float = 0.0
    vacancy_fraction: float = 0.0
    label: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "position_angstrom", as_float_array(self.position_angstrom, shape=(3,))
        )
        if not 0.0 < self.occupancy <= 1.0:
            raise ValueError("CrystalAtomGlyph.occupancy must lie in (0, 1].")
        if self.vacancy_fraction < 0.0:
            raise ValueError("CrystalAtomGlyph.vacancy_fraction must be non-negative.")

    @property
    def is_full_sphere(self) -> bool:
        """Whether this atom is drawn as a whole sphere rather than a partial one.

        Atoms on a cell boundary are drawn clipped when periodic images are
        shown, matching the VESTA convention.
        """

        return (
            self.occupancy >= 1.0 - 1e-9
            and self.sector_start <= 1e-9
            and self.vacancy_fraction <= 1e-9
        )


@dataclass(frozen=True, slots=True)
class CrystalBondGlyph:
    """A rendered bond cylinder between two atom centers.

    ``color`` is the uniform bond color; when ``start_color`` / ``end_color``
    are set (the two-tone VESTA convention: each half in its atom's color),
    renderers split the cylinder at the midpoint and color the halves
    independently. One glyph always represents one physical bond.
    """

    start_angstrom: np.ndarray
    end_angstrom: np.ndarray
    color: str
    alpha: float
    radius_angstrom: float
    start_color: str | None = None
    end_color: str | None = None
    start_species: str | None = None
    end_species: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "start_angstrom", as_float_array(self.start_angstrom, shape=(3,)))
        object.__setattr__(self, "end_angstrom", as_float_array(self.end_angstrom, shape=(3,)))

    @property
    def length_angstrom(self) -> float:
        """Length of the bond, in angstroms.
        """

        return float(np.linalg.norm(self.end_angstrom - self.start_angstrom))

    def half_segments(self) -> tuple[tuple[np.ndarray, np.ndarray, str], ...]:
        """Return renderable (start, end, color) segments honoring two-tone."""

        if self.start_color is None and self.end_color is None:
            return ((self.start_angstrom, self.end_angstrom, self.color),)
        midpoint = 0.5 * (self.start_angstrom + self.end_angstrom)
        return (
            (self.start_angstrom, midpoint, self.start_color or self.color),
            (midpoint, self.end_angstrom, self.end_color or self.color),
        )


@dataclass(frozen=True, slots=True)
class CrystalPolyhedronGlyph:
    """A coordination polyhedron around a central atom.

    ``triangles_angstrom`` holds the convex-hull triangles of the bonded
    neighbor positions as an ``(n_faces, 3, 3)`` array, with matching outward
    unit ``face_normals`` ``(n_faces, 3)``. Renderers draw the faces
    translucent over the ball-and-stick model (the classic VESTA polyhedral
    view) and may outline the edges.
    """

    center_angstrom: np.ndarray
    center_species: str
    triangles_angstrom: np.ndarray
    face_normals: np.ndarray
    color: str
    alpha: float
    edge_color: str
    edge_width: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "center_angstrom", as_float_array(self.center_angstrom, shape=(3,))
        )
        triangles = np.ascontiguousarray(
            np.asarray(self.triangles_angstrom, dtype=np.float64)
        )
        normals = np.ascontiguousarray(np.asarray(self.face_normals, dtype=np.float64))
        if triangles.ndim != 3 or triangles.shape[1:] != (3, 3):
            raise ValueError("triangles_angstrom must have shape (n_faces, 3, 3).")
        if normals.shape != (triangles.shape[0], 3):
            raise ValueError("face_normals must have shape (n_faces, 3).")
        triangles.setflags(write=False)
        normals.setflags(write=False)
        object.__setattr__(self, "triangles_angstrom", triangles)
        object.__setattr__(self, "face_normals", normals)


@dataclass(frozen=True, slots=True)
class CrystalCellOverlay:
    """A request to draw unit-cell outlines in a crystal-structure view.

    A declarative overlay: it states *what* to draw, and the renderer decides
    how. Kept separate from the resulting :class:`CrystalCellGlyph` so scene
    description stays independent of rendering.

    Attributes
    ----------
    kind : str
        Cell outline style.
    anchor_fractional : np.ndarray
        Where the outline starts, in fractional cell coordinates.
    span_cells : tuple of int
        How many cells to span along each axis.
    color, alpha, linewidth, show_faces, face_alpha : optional
        Appearance; ``None`` defers to the active style theme.
    """

    kind: str = "parallelepiped"
    anchor_fractional: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    span_cells: tuple[int, int, int] = (1, 1, 1)
    color: str | None = None
    alpha: float | None = None
    linewidth: float | None = None
    show_faces: bool = False
    face_alpha: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "anchor_fractional", as_float_array(self.anchor_fractional, shape=(3,))
        )
        if self.kind not in {"parallelepiped", "hexagonal_prism"}:
            raise ValueError(
                "CrystalCellOverlay.kind must be either 'parallelepiped' or 'hexagonal_prism'."
            )
        if any(value <= 0 for value in self.span_cells):
            raise ValueError(
                "CrystalCellOverlay.span_cells must contain strictly positive integers."
            )


@dataclass(frozen=True, slots=True)
class PlaneAnnotationStyle:
    """Label appearance for a crystal plane drawn in a 3-D view.

    Attributes
    ----------
    color : str, optional
        ``None`` defers to the active style theme.
    fontsize : float
    offset_fraction : float
        Label offset from the plane, as a fraction of the scene extent, so
        labels scale with the figure rather than being fixed in points.
    """

    color: str | None = None
    fontsize: float = 11.0
    offset_fraction: float = 0.035


@dataclass(frozen=True, slots=True)
class DirectionAnnotationStyle:
    """Label appearance for a crystal direction drawn in a 3-D view.

    Attributes
    ----------
    color : str, optional
        ``None`` defers to the active style theme.
    fontsize : float
    offset_fraction : float
        Label offset from the arrow, as a fraction of the scene extent.
    """

    color: str | None = None
    fontsize: float = 11.0
    offset_fraction: float = 0.03


@dataclass(frozen=True, slots=True)
class CrystalPlaneOverlay:
    """A request to draw a crystal plane in a structure view.

    Attributes
    ----------
    plane : CrystalPlane
        The plane to draw; carries its own phase, so the patch is placed
        correctly for the lattice rather than assuming cubic geometry.
    offset : float, optional
        Displacement along the normal, for drawing a plane away from the
        origin.
    color, alpha : optional
        Appearance; ``None`` defers to the style theme.
    label : str, optional
        Explicit label text; when omitted, ``label_indices`` is formatted in
        proper crystallographic notation.
    label_indices : tuple of int, optional
    annotation_style : PlaneAnnotationStyle, optional
    """

    plane: CrystalPlane
    offset: float | None = None
    color: str | None = None
    alpha: float | None = None
    label: str | None = None
    label_indices: tuple[int, ...] | None = None
    annotation_style: PlaneAnnotationStyle | None = None


@dataclass(frozen=True, slots=True)
class CrystalDirectionOverlay:
    """A request to draw a crystal direction arrow in a structure view.

    Attributes
    ----------
    direction : CrystalDirection
        The direction to draw; resolved through the direct basis, so it is
        correct in non-cubic lattices.
    anchor_fractional : np.ndarray
        Arrow origin in fractional cell coordinates.
    color, alpha : optional
    label : str, optional
        Explicit label text; when omitted, ``label_indices`` is formatted in
        proper crystallographic notation.
    label_indices : tuple of int, optional
    annotation_style : DirectionAnnotationStyle, optional
    arrow_length_scale : float
        Arrow length as a fraction of the lattice repeat, so the arrowhead
        stays inside the cell it belongs to.
    """

    direction: CrystalDirection
    anchor_fractional: np.ndarray
    color: str | None = None
    alpha: float | None = None
    label: str | None = None
    label_indices: tuple[int, ...] | None = None
    annotation_style: DirectionAnnotationStyle | None = None
    arrow_length_scale: float = 0.92

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "anchor_fractional", as_float_array(self.anchor_fractional, shape=(3,))
        )
        if not 0.0 < self.arrow_length_scale <= 1.0:
            raise ValueError(
                "CrystalDirectionOverlay.arrow_length_scale must lie in the interval (0, 1]."
            )


@dataclass(frozen=True, slots=True)
class CrystalPlaneGlyph:
    """A crystal plane resolved to drawable geometry in Cartesian coordinates.

    The rendered counterpart of :class:`CrystalPlaneOverlay`, with the
    lattice geometry already applied.

    Attributes
    ----------
    vertices_angstrom : np.ndarray
        Polygon vertices of the plane patch.
    normal_angstrom : np.ndarray
        Plane normal, for label placement and face orientation.
    color, alpha : str, float
        Resolved appearance, no longer deferred to the theme.
    label : str
    annotation_style : PlaneAnnotationStyle
    """

    vertices_angstrom: np.ndarray
    normal_angstrom: np.ndarray
    color: str
    alpha: float
    label: str
    annotation_style: PlaneAnnotationStyle

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "vertices_angstrom", as_float_array(self.vertices_angstrom, shape=(None, 3))
        )
        object.__setattr__(
            self, "normal_angstrom", as_float_array(self.normal_angstrom, shape=(3,))
        )


@dataclass(frozen=True, slots=True)
class CrystalDirectionGlyph:
    """A crystal direction resolved to a drawable arrow in Cartesian coordinates.

    The rendered counterpart of :class:`CrystalDirectionOverlay`.

    Attributes
    ----------
    start_angstrom, end_angstrom : np.ndarray
        Arrow endpoints.
    color, alpha : str, float
        Resolved appearance.
    label : str
    annotation_style : DirectionAnnotationStyle
    """

    start_angstrom: np.ndarray
    end_angstrom: np.ndarray
    color: str
    alpha: float
    label: str
    annotation_style: DirectionAnnotationStyle

    def __post_init__(self) -> None:
        object.__setattr__(self, "start_angstrom", as_float_array(self.start_angstrom, shape=(3,)))
        object.__setattr__(self, "end_angstrom", as_float_array(self.end_angstrom, shape=(3,)))


@dataclass(frozen=True, slots=True)
class CrystalCellGlyph:
    """Unit-cell outlines resolved to drawable geometry.

    The rendered counterpart of :class:`CrystalCellOverlay`.

    Attributes
    ----------
    kind : str
    edges_angstrom : tuple of np.ndarray
        Cell edge segments.
    faces_angstrom : tuple of np.ndarray
        Cell face polygons, drawn only when faces were requested.
    color, alpha, face_alpha, linewidth : str, float
        Resolved appearance.
    """

    kind: str
    edges_angstrom: tuple[np.ndarray, ...]
    faces_angstrom: tuple[np.ndarray, ...]
    color: str
    alpha: float
    face_alpha: float
    linewidth: float

    def __post_init__(self) -> None:
        normalized_edges = tuple(as_float_array(edge, shape=(2, 3)) for edge in self.edges_angstrom)
        normalized_faces = tuple(
            as_float_array(face, shape=(None, 3)) for face in self.faces_angstrom
        )
        object.__setattr__(self, "edges_angstrom", normalized_edges)
        object.__setattr__(self, "faces_angstrom", normalized_faces)


@dataclass(frozen=True, slots=True)
class CrystalScene:
    """Immutable, renderer-independent scene graph for one crystal structure.

    Produced by `build_crystal_scene`; consumed by `plot_crystal_structure_3d`
    (matplotlib) and by any future backend. All geometry is Cartesian
    angstrom in the crystal frame; glyph tuples are ordered but carry no
    drawing order semantics (renderers depth-sort).
    """

    phase: Phase
    atoms: tuple[CrystalAtomGlyph, ...]
    bonds: tuple[CrystalBondGlyph, ...]
    cells: tuple[CrystalCellGlyph, ...]
    planes: tuple[CrystalPlaneGlyph, ...]
    directions: tuple[CrystalDirectionGlyph, ...]
    lattice_edges: tuple[np.ndarray, ...]
    repeats: tuple[int, int, int]
    polyhedra: tuple[CrystalPolyhedronGlyph, ...] = ()

    def bounds(self) -> np.ndarray:
        """Axis-aligned bounding box of the scene, as min and max corners.

        Used to set equal-aspect 3-D axis limits so the cell is not visually
        distorted.
        """

        points: list[np.ndarray] = []
        points.extend(edge for edge in self.lattice_edges)
        points.extend(edge for cell in self.cells for edge in cell.edges_angstrom)
        # atoms contribute their full sphere extent (center +/- radius) so
        # space-filling spheres are never clipped by the axis limits
        points.extend(
            np.vstack(
                [
                    atom.position_angstrom - atom.radius_angstrom,
                    atom.position_angstrom + atom.radius_angstrom,
                ]
            )
            for atom in self.atoms
        )
        points.extend(
            np.vstack([direction.start_angstrom, direction.end_angstrom])
            for direction in self.directions
        )
        if self.planes:
            points.extend(plane.vertices_angstrom for plane in self.planes)
        stacked = np.vstack(points) if points else np.zeros((1, 3), dtype=np.float64)
        return np.vstack([np.min(stacked, axis=0), np.max(stacked, axis=0)])

    def bond_lengths_angstrom(self) -> np.ndarray:
        """Length of every bond glyph in angstrom, aligned with `bonds`.

        The programmatic analog of VESTA's interactive distance readout: every
        detected bond becomes a measurable number, so bond statistics can be
        scripted, tested, and tabulated instead of clicked one at a time.
        """

        if not self.bonds:
            return as_float_array(np.zeros(0, dtype=np.float64), shape=(0,))
        return as_float_array(
            np.array([bond.length_angstrom for bond in self.bonds], dtype=np.float64),
            shape=(len(self.bonds),),
        )

    def bond_length_summary(self) -> dict[tuple[str, str], dict[str, float]]:
        """Per species-pair bond statistics: count, min, mean, max (angstrom).

        Pairs are alphabetically ordered tuples such as ``("Cl", "Na")``. Bonds
        whose glyphs carry no species metadata are grouped under ``("?", "?")``.
        """

        grouped: dict[tuple[str, str], list[float]] = {}
        for bond in self.bonds:
            pair = tuple(sorted((bond.start_species or "?", bond.end_species or "?")))
            grouped.setdefault((pair[0], pair[1]), []).append(bond.length_angstrom)
        return {
            pair: {
                "count": float(len(lengths)),
                "min": float(np.min(lengths)),
                "mean": float(np.mean(lengths)),
                "max": float(np.max(lengths)),
            }
            for pair, lengths in sorted(grouped.items())
        }

    def transformed(self, transform: Transform3D) -> CrystalScene:
        """Return a copy with all geometry placed by ``transform``.

        Maps every glyph's world coordinates (atoms, bonds, cells, planes,
        directions, lattice box, polyhedra) through the placement while keeping
        colors, radii, and labels. Intended for **rigid** transforms (a
        `Rotation`/`Orientation` plus a translation); with a rigid transform the
        lit sphere/cylinder meshes stay geometrically exact, so a placed crystal
        renders identically to one built in its own frame. This is what lets two
        crystals in an orientation relationship share one scene.
        """

        if not transform.is_rigid:
            raise ValueError(
                "CrystalScene.transformed requires a rigid (rotation + translation) "
                "Transform3D so atom spheres and bond cylinders stay undistorted."
            )
        return CrystalScene(
            phase=self.phase,
            atoms=tuple(
                CrystalAtomGlyph(
                    position_angstrom=transform.apply_points(atom.position_angstrom),
                    species=atom.species,
                    radius_angstrom=atom.radius_angstrom,
                    color=atom.color,
                    alpha=atom.alpha,
                    occupancy=atom.occupancy,
                    sector_start=atom.sector_start,
                    vacancy_fraction=atom.vacancy_fraction,
                    label=atom.label,
                )
                for atom in self.atoms
            ),
            bonds=tuple(
                CrystalBondGlyph(
                    start_angstrom=transform.apply_points(bond.start_angstrom),
                    end_angstrom=transform.apply_points(bond.end_angstrom),
                    color=bond.color,
                    alpha=bond.alpha,
                    radius_angstrom=bond.radius_angstrom,
                    start_color=bond.start_color,
                    end_color=bond.end_color,
                    start_species=bond.start_species,
                    end_species=bond.end_species,
                )
                for bond in self.bonds
            ),
            cells=tuple(
                CrystalCellGlyph(
                    kind=cell.kind,
                    edges_angstrom=tuple(
                        transform.apply_points(edge) for edge in cell.edges_angstrom
                    ),
                    faces_angstrom=tuple(
                        transform.apply_points(face) for face in cell.faces_angstrom
                    ),
                    color=cell.color,
                    alpha=cell.alpha,
                    face_alpha=cell.face_alpha,
                    linewidth=cell.linewidth,
                )
                for cell in self.cells
            ),
            planes=tuple(
                CrystalPlaneGlyph(
                    vertices_angstrom=transform.apply_points(plane.vertices_angstrom),
                    normal_angstrom=transform.apply_normal(plane.normal_angstrom),
                    color=plane.color,
                    alpha=plane.alpha,
                    label=plane.label,
                    annotation_style=plane.annotation_style,
                )
                for plane in self.planes
            ),
            directions=tuple(
                CrystalDirectionGlyph(
                    start_angstrom=transform.apply_points(direction.start_angstrom),
                    end_angstrom=transform.apply_points(direction.end_angstrom),
                    color=direction.color,
                    alpha=direction.alpha,
                    label=direction.label,
                    annotation_style=direction.annotation_style,
                )
                for direction in self.directions
            ),
            lattice_edges=tuple(transform.apply_points(edge) for edge in self.lattice_edges),
            repeats=self.repeats,
            polyhedra=tuple(
                CrystalPolyhedronGlyph(
                    center_angstrom=transform.apply_points(polyhedron.center_angstrom),
                    center_species=polyhedron.center_species,
                    triangles_angstrom=transform.apply_points(
                        polyhedron.triangles_angstrom.reshape(-1, 3)
                    ).reshape(polyhedron.triangles_angstrom.shape),
                    face_normals=transform.apply_normal(polyhedron.face_normals),
                    color=polyhedron.color,
                    alpha=polyhedron.alpha,
                    edge_color=polyhedron.edge_color,
                    edge_width=polyhedron.edge_width,
                )
                for polyhedron in self.polyhedra
            ),
        )
