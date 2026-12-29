"""Supercell, prism and polyhedron geometry, overlays and species colours.

Private part of :mod:`pytex.plotting.crystal3d`, which re-exports its public names.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from pytex.core._arrays import as_float_array
from pytex.core._chemistry import (
    covalent_radius_angstrom,
    cpk_color,
)
from pytex.core.lattice import AtomicSite, CrystalDirection, CrystalPlane, Phase
from pytex.plotting._crystal3d_glyphs import (
    _SPECIES_COLOR_MIN_DISTANCE,
    CrystalAtomGlyph,
    CrystalCellOverlay,
    CrystalDirectionOverlay,
    CrystalPlaneOverlay,
    CrystalPolyhedronGlyph,
)
from pytex.plotting._crystal_mesh import (
    _to_hex,
    _to_rgb,
)
from pytex.plotting.primitives import (
    CellRegion,
    hexagonal_prism_region,
    lattice_plane_polygon,
)


def has_hexagonal_axes(phase: Phase) -> bool:
    """Whether this lattice is on hexagonal axes: ``a = b``, 90/90/120.

    The test the prism needs, and the reason it is a function: "hexagonal" as a
    *crystal system* is a symmetry statement, while the prism is a statement
    about the axes the cell is written on. Trigonal phases on hexagonal axes
    get the prism too, and correctly so — the drawing follows the cell.
    """

    lattice = phase.lattice
    return bool(
        np.isclose(lattice.a, lattice.b, atol=1e-6)
        and np.isclose(lattice.alpha_deg, 90.0, atol=1e-6)
        and np.isclose(lattice.beta_deg, 90.0, atol=1e-6)
        and np.isclose(lattice.gamma_deg, 120.0, atol=1e-6)
    )


def prism_axis_anchor(phase: Phase) -> np.ndarray:
    """Where to put the prism's axis: through a column of atoms.

    The prism's placement is a free choice — it is a drawing of the lattice,
    not a cell of it — and the choice that gives the familiar picture is an
    axis through an atomic column, so the six corner columns carry atoms too.
    A site already at the cell origin keeps the origin; otherwise the first
    site's basal coordinates are used, which for hcp written with sites at
    ``(1/3, 2/3)`` and ``(2/3, 1/3)`` is the column that makes the corners.
    """

    if phase.unit_cell is None or not phase.unit_cell.sites:
        return np.zeros(2, dtype=np.float64)
    for site in phase.unit_cell.sites:
        basal = np.asarray(site.fractional_coordinates, dtype=np.float64)[:2]
        if np.allclose(basal % 1.0, 0.0, atol=1e-9):
            return np.zeros(2, dtype=np.float64)
    first = np.asarray(phase.unit_cell.sites[0].fractional_coordinates, dtype=np.float64)
    return np.asarray(first[:2], dtype=np.float64)


def prism_region_for(phase: Phase, repeats: tuple[int, int, int]) -> CellRegion:
    """The prism this phase is drawn as, at these repeats."""

    return hexagonal_prism_region(
        scale=max(repeats[0], repeats[1]),
        height=repeats[2],
        anchor=prism_axis_anchor(phase),
    )


def _hexagonal_prism_atom_positions(
    phase: Phase,
    repeats: tuple[int, int, int],
    *,
    include_boundary_atoms: bool = True,
) -> list[tuple[AtomicSite, np.ndarray]]:
    """Every atom of the hexagonal prism, which is three rhombic cells.

    The prism is not a supercell of the rhombic cell, so its atoms cannot come
    from a block of translations: they come from a *larger* block, filtered by
    the prism itself. Drawn without the filter the picture is a parallelogram
    of atoms with a hexagon outlined over part of it, which is worse than
    either alone.

    Boundary atoms are kept, as everywhere else in this module: an atom on the
    prism wall belongs to the drawing of the prism, and dropping it would leave
    the six corner columns — the columns that make it *look* hexagonal — half
    empty.
    """

    if phase.unit_cell is None or not phase.unit_cell.sites:
        raise ValueError("Crystal visualization requires phase.unit_cell with atomic sites.")
    scale = int(max(repeats[0], repeats[1]))
    height = int(repeats[2])
    region = prism_region_for(phase, repeats)
    direct_basis = phase.lattice.direct_basis().matrix
    tolerance = 1e-9 if include_boundary_atoms else -1e-9
    atoms: list[tuple[AtomicSite, np.ndarray]] = []
    seen: set[tuple[str, tuple[float, float, float]]] = set()
    for site in phase.unit_cell.sites:
        base = np.asarray(site.fractional_coordinates, dtype=np.float64)
        for i in range(-scale - 1, scale + 2):
            for j in range(-scale - 1, scale + 2):
                for k in range(-1, height + 2):
                    frac = base + np.array([i, j, k], dtype=np.float64)
                    if not region.contains(frac, tolerance=tolerance):
                        continue
                    position = direct_basis @ frac
                    key = (
                        site.species,
                        (
                            round(float(position[0]), 6),
                            round(float(position[1]), 6),
                            round(float(position[2]), 6),
                        ),
                    )
                    if key in seen:
                        continue
                    seen.add(key)
                    atoms.append((site, position))
    return atoms


def _supercell_atom_positions(
    phase: Phase,
    repeats: tuple[int, int, int],
    *,
    include_boundary_atoms: bool = True,
) -> list[tuple[AtomicSite, np.ndarray]]:
    """Atom (site, Cartesian position) list for the repeated cell block.

    With ``include_boundary_atoms`` (the VESTA convention), sites lying on
    the supercell boundary also appear as translated copies on the opposite
    faces/edges/corners, so the displayed block looks complete: a corner atom
    of a single cell renders eight times. Coincident duplicates (e.g. a
    boundary copy landing on an explicitly listed far-face site) are removed.
    Distinct sites sharing one position (mixed occupancy) both survive, so the
    renderer can draw them as occupancy sectors of one sphere.
    """

    if phase.unit_cell is None or not phase.unit_cell.sites:
        raise ValueError("Crystal visualization requires phase.unit_cell with atomic sites.")
    direct_basis = phase.lattice.direct_basis().matrix
    tolerance = 1e-9
    atoms: list[tuple[AtomicSite, np.ndarray]] = []
    seen: set[tuple[str, tuple[float, float, float]]] = set()
    for site in phase.unit_cell.sites:
        base = np.asarray(site.fractional_coordinates, dtype=np.float64)
        axis_translations = []
        for axis in range(3):
            if include_boundary_atoms:
                low = int(np.ceil(-base[axis] - tolerance))
                high = int(np.floor(repeats[axis] - base[axis] + tolerance))
                axis_translations.append(range(low, high + 1))
            else:
                axis_translations.append(range(repeats[axis]))
        for i in axis_translations[0]:
            for j in axis_translations[1]:
                for k in axis_translations[2]:
                    frac = base + np.array([i, j, k], dtype=np.float64)
                    position = direct_basis @ frac
                    # dedup by (species, position): boundary copies collapse onto
                    # explicitly listed far-face sites of the same species, while
                    # mixed-species shared sites survive for occupancy sectors
                    key = (
                        site.species,
                        (round(position[0], 6), round(position[1], 6), round(position[2], 6)),
                    )
                    if key in seen:
                        continue
                    seen.add(key)
                    atoms.append((site, position))
    return atoms


def _supercell_box_edges(phase: Phase, repeats: tuple[int, int, int]) -> tuple[np.ndarray, ...]:
    corners = _supercell_corners_cartesian(phase, repeats)
    return _polyhedron_edges_from_corners(corners)


def _polyhedron_edges_from_corners(corners: np.ndarray) -> tuple[np.ndarray, ...]:
    edge_pairs = (
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 4),
        (1, 5),
        (2, 4),
        (2, 6),
        (3, 5),
        (3, 6),
        (4, 7),
        (5, 7),
        (6, 7),
    )
    return tuple(np.vstack([corners[a], corners[b]]) for a, b in edge_pairs)


def _polyhedron_faces_from_corners(corners: np.ndarray) -> tuple[np.ndarray, ...]:
    face_indices = (
        (0, 1, 4, 2),
        (0, 1, 5, 3),
        (0, 2, 6, 3),
        (7, 4, 1, 5),
        (7, 4, 2, 6),
        (7, 5, 3, 6),
    )
    return tuple(np.vstack([corners[index] for index in face]) for face in face_indices)


def _supercell_corners_fractional(repeats: tuple[int, int, int]) -> np.ndarray:
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [repeats[0], 0.0, 0.0],
            [0.0, repeats[1], 0.0],
            [0.0, 0.0, repeats[2]],
            [repeats[0], repeats[1], 0.0],
            [repeats[0], 0.0, repeats[2]],
            [0.0, repeats[1], repeats[2]],
            [repeats[0], repeats[1], repeats[2]],
        ],
        dtype=np.float64,
    )


def _supercell_corners_cartesian(phase: Phase, repeats: tuple[int, int, int]) -> np.ndarray:
    basis = phase.lattice.direct_basis().matrix
    corners_frac = _supercell_corners_fractional(repeats)
    return np.asarray((basis @ corners_frac.T).T, dtype=np.float64)


def _parallelepiped_corners_fractional(
    anchor_fractional: np.ndarray,
    span_cells: tuple[int, int, int],
) -> np.ndarray:
    anchor = as_float_array(anchor_fractional, shape=(3,))
    span = np.array(span_cells, dtype=np.float64)
    unit_offsets = np.array(
        [
            [0.0, 0.0, 0.0],
            [span[0], 0.0, 0.0],
            [0.0, span[1], 0.0],
            [0.0, 0.0, span[2]],
            [span[0], span[1], 0.0],
            [span[0], 0.0, span[2]],
            [0.0, span[1], span[2]],
            [span[0], span[1], span[2]],
        ],
        dtype=np.float64,
    )
    return anchor + unit_offsets


def _cell_overlay_cartesian(
    phase: Phase,
    overlay: CrystalCellOverlay,
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    basis = phase.lattice.direct_basis().matrix
    if overlay.kind == "parallelepiped":
        corners = (
            basis
            @ _parallelepiped_corners_fractional(overlay.anchor_fractional, overlay.span_cells).T
        ).T
        return _polyhedron_edges_from_corners(corners), _polyhedron_faces_from_corners(corners)
    return _hexagonal_prism_geometry(phase, overlay)


def _hexagonal_prism_geometry(
    phase: Phase,
    overlay: CrystalCellOverlay,
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    lattice = phase.lattice
    if not (
        np.isclose(lattice.alpha_deg, 90.0, atol=1e-6)
        and np.isclose(lattice.beta_deg, 90.0, atol=1e-6)
        and np.isclose(lattice.gamma_deg, 120.0, atol=1e-6)
        and np.isclose(lattice.a, lattice.b, atol=1e-6)
    ):
        raise ValueError(
            "hexagonal_prism cell overlays require a lattice with a=b, "
            "alpha=beta=90 deg, gamma=120 deg."
        )
    basis = lattice.direct_basis().matrix
    # The hexagon's circumradius in cells. One is the single prism — three
    # rhombic cells, the figure every hexagonal crystal is drawn as — and
    # larger values scale it, so "cells along each axis" still means something
    # in prism mode instead of being quietly ignored.
    scale = float(max(overlay.span_cells[0], overlay.span_cells[1]))
    a_vec = scale * basis[:, 0]
    b_vec = scale * basis[:, 1]
    c_vec = float(overlay.span_cells[2]) * basis[:, 2]
    anchor_cart = basis @ overlay.anchor_fractional
    basal_vectors = (
        a_vec,
        a_vec + b_vec,
        b_vec,
        -a_vec,
        -(a_vec + b_vec),
        -b_vec,
    )
    planar_u = a_vec / np.linalg.norm(a_vec)
    basal_normal = np.cross(a_vec, b_vec)
    basal_normal /= np.linalg.norm(basal_normal)
    planar_v = np.cross(basal_normal, planar_u)
    ordered_basal = sorted(
        (anchor_cart + vector for vector in basal_vectors),
        key=lambda point: np.arctan2(
            float(np.dot(point - anchor_cart, planar_v)),
            float(np.dot(point - anchor_cart, planar_u)),
        ),
    )
    bottom = tuple(ordered_basal)
    top = tuple(point + c_vec for point in bottom)
    edges = (
        tuple(np.vstack([bottom[index], bottom[(index + 1) % 6]]) for index in range(6))
        + tuple(np.vstack([top[index], top[(index + 1) % 6]]) for index in range(6))
        + tuple(np.vstack([bottom[index], top[index]]) for index in range(6))
    )
    faces = (
        np.vstack(bottom),
        np.vstack(top),
        *[
            np.vstack(
                [
                    bottom[index],
                    bottom[(index + 1) % 6],
                    top[(index + 1) % 6],
                    top[index],
                ]
            )
            for index in range(6)
        ],
    )
    return edges, faces


def _plane_polygon_for_box(
    phase: Phase,
    hkl: tuple[int, ...],
    repeats: tuple[int, int, int],
    offset: float | None,
    *,
    region: CellRegion | None = None,
) -> np.ndarray | None:
    """The lattice plane clipped to the supercell box.

    One line, because the geometry belongs to `pytex.plotting.primitives` where
    every other overlay can reach it. It used to live here, which is why the
    orientation-relationship overlays — built in `scene3d` — drew origin-centred
    squares instead: the correct construction was in a module they did not use.

    ``offset`` of ``None`` takes the policy the shared function documents: the
    member of the family with the largest cross-section through the box.
    """

    return lattice_plane_polygon(phase, hkl, repeats=repeats, offset=offset, region=region)


def _coerce_plane_overlay(
    overlay: CrystalPlane | CrystalPlaneOverlay, *, phase: Phase
) -> CrystalPlaneOverlay:
    if isinstance(overlay, CrystalPlaneOverlay):
        if overlay.plane.phase != phase:
            raise ValueError("CrystalPlaneOverlay.plane.phase must match the scene phase.")
        return overlay
    if overlay.phase != phase:
        raise ValueError("CrystalPlane.phase must match the scene phase.")
    return CrystalPlaneOverlay(plane=overlay)


def _coerce_direction_overlay(
    overlay: CrystalDirection | CrystalDirectionOverlay,
    *,
    phase: Phase,
) -> CrystalDirectionOverlay:
    if isinstance(overlay, CrystalDirectionOverlay):
        if overlay.direction.phase != phase:
            raise ValueError("CrystalDirectionOverlay.direction.phase must match the scene phase.")
        return overlay
    if overlay.phase != phase:
        raise ValueError("CrystalDirection.phase must match the scene phase.")
    return CrystalDirectionOverlay(
        direction=overlay, anchor_fractional=np.zeros(3, dtype=np.float64)
    )


def _coerce_cell_overlay(overlay: CrystalCellOverlay, *, phase: Phase) -> CrystalCellOverlay:
    del phase
    if np.any(overlay.anchor_fractional < -1e-9):
        raise ValueError("CrystalCellOverlay.anchor_fractional must be non-negative.")
    return overlay


def _direction_fractional_vector(direction: CrystalDirection) -> np.ndarray:
    direct_basis = direction.phase.lattice.direct_basis().matrix
    cartesian = direction.unit_vector
    fractional = np.linalg.solve(direct_basis, cartesian)
    if np.allclose(fractional, 0.0):
        raise ValueError("CrystalDirection overlay produced a degenerate fractional vector.")
    return fractional


def _direction_endpoint_fractional(
    direction: CrystalDirection,
    *,
    anchor_fractional: np.ndarray,
    repeats: tuple[int, int, int],
    arrow_length_scale: float,
) -> np.ndarray:
    fractional_vector = _direction_fractional_vector(direction)
    candidates: list[float] = []
    for anchor_value, vector_value, repeat in zip(
        anchor_fractional, fractional_vector, repeats, strict=True
    ):
        if vector_value > 1e-12:
            candidates.append((repeat - anchor_value) / vector_value)
        elif vector_value < -1e-12:
            candidates.append((0.0 - anchor_value) / vector_value)
    positive_candidates = [value for value in candidates if value > 1e-12]
    if not positive_candidates:
        raise ValueError("CrystalDirection overlay does not intersect the repeated cell volume.")
    return np.asarray(
        anchor_fractional + arrow_length_scale * min(positive_candidates) * fractional_vector,
        dtype=np.float64,
    )


def _default_direction_indices(direction: CrystalDirection) -> tuple[int, ...] | None:
    rounded = np.rint(direction.coordinates).astype(np.int64)
    if np.allclose(direction.coordinates, rounded.astype(np.float64), atol=1e-8):
        return tuple(int(value) for value in rounded)
    return None


def _default_plane_indices(plane: CrystalPlane) -> tuple[int, ...]:
    return tuple(int(value) for value in plane.miller.indices)


def _coordination_polyhedra(
    atoms: tuple[CrystalAtomGlyph, ...],
    *,
    species: tuple[str, ...],
    bond_tolerance_angstrom: float,
    crystal_style: dict[str, Any],
) -> tuple[CrystalPolyhedronGlyph, ...]:
    """Convex-hull coordination polyhedra around every atom of the species.

    Neighbors are the atoms within the chemical bond cutoff of the center
    (covalent-radius sum plus tolerance, the same rule bonds use). Centers
    with fewer than four neighbors, or with degenerate (coplanar) neighbor
    sets, produce no polyhedron.
    """

    from scipy.spatial import ConvexHull, QhullError

    if not species:
        return ()
    positions = np.vstack([atom.position_angstrom for atom in atoms])
    radii = np.array([covalent_radius_angstrom(atom.species) for atom in atoms])
    polyhedra: list[CrystalPolyhedronGlyph] = []
    for index, atom in enumerate(atoms):
        if atom.species not in species:
            continue
        distances = np.linalg.norm(positions - positions[index], axis=1)
        cutoffs = radii[index] + radii + bond_tolerance_angstrom
        neighbor_mask = (distances <= cutoffs) & (distances > 1e-9)
        neighbors = positions[neighbor_mask]
        if neighbors.shape[0] < 4:
            continue
        try:
            hull = ConvexHull(neighbors)
        except QhullError:
            continue
        triangles = neighbors[hull.simplices]
        # Qhull's facet normals point out of the ligand hull even when the
        # central atom is outside it. Match triangle winding to those normals.
        normals = np.asarray(hull.equations[:, :3], dtype=np.float64)
        cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        reversed_faces = np.einsum("ni,ni->n", cross, normals) < 0
        triangles[reversed_faces] = triangles[reversed_faces, ::-1]
        polyhedra.append(
            CrystalPolyhedronGlyph(
                center_angstrom=positions[index],
                center_species=atom.species,
                triangles_angstrom=triangles,
                face_normals=normals,
                color=str(crystal_style.get("polyhedron_color") or atom.color),
                alpha=float(crystal_style["polyhedron_alpha"]),
                edge_color=str(crystal_style["polyhedron_edge_color"]),
                edge_width=float(crystal_style["polyhedron_edge_width"]),
            )
        )
    return tuple(polyhedra)


def _relative_luminance(color: str) -> float:
    """Perceived brightness of a colour on the 0-1 sRGB luminance scale."""

    red, green, blue = _to_rgb(color)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _rgb_tuple(values: np.ndarray) -> tuple[float, float, float]:
    """Matplotlib-facing RGB triple from a length-3 float array."""

    red, green, blue = (float(value) for value in values)
    return (red, green, blue)


def _separated_species_colors(species: Sequence[str]) -> dict[str, str]:
    """CPK colours for one scene's species, pulled apart where they collide.

    The CPK/Jmol palette assigns colours per element with no regard for which
    elements share a structure, so a real phase can put two near-identical
    colours side by side — NiCl2 draws Jmol's Ni (#50d050) against its Cl
    (#1ff01f) and the two species become indistinguishable, which defeats the
    purpose of colouring by element at all. Every species keeps its CPK identity
    when there is no clash; when two do clash the later one (in a stable
    alphabetical order, so a figure never changes between runs) is darkened or
    lightened until it separates.
    """

    ordered = sorted({str(name) for name in species})
    assigned: dict[str, str] = {}
    placed: list[np.ndarray] = []
    for name in ordered:
        base = np.asarray(_to_rgb(cpk_color(name)), dtype=np.float64)
        candidate = base
        for _ in range(6):
            if all(
                float(np.linalg.norm(candidate - existing)) >= _SPECIES_COLOR_MIN_DISTANCE
                for existing in placed
            ):
                break
            # Darken bright colours and lighten dark ones, so the adjustment
            # always moves into the available contrast range.
            if _relative_luminance(_to_hex(_rgb_tuple(candidate))) > 0.45:
                candidate = candidate * 0.68
            else:
                candidate = candidate + (1.0 - candidate) * 0.34
            candidate = np.clip(candidate, 0.0, 1.0)
        placed.append(candidate)
        assigned[name] = _to_hex(_rgb_tuple(candidate))
    return assigned
