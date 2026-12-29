"""Building a crystal scene from a phase.

Private part of :mod:`pytex.plotting.crystal3d`, which re-exports its public names.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from pytex.core._arrays import as_float_array
from pytex.core._chemistry import (
    covalent_radius_angstrom,
    display_radius_angstrom,
)
from pytex.core.lattice import AtomicSite, CrystalDirection, CrystalPlane, MillerIndex, Phase
from pytex.core.notation import format_direction_indices, format_plane_indices
from pytex.plotting._crystal3d_geometry import (
    _cell_overlay_cartesian,
    _coerce_cell_overlay,
    _coerce_direction_overlay,
    _coerce_plane_overlay,
    _coordination_polyhedra,
    _default_direction_indices,
    _default_plane_indices,
    _direction_endpoint_fractional,
    _hexagonal_prism_atom_positions,
    _plane_polygon_for_box,
    _separated_species_colors,
    _supercell_atom_positions,
    _supercell_box_edges,
    has_hexagonal_axes,
    prism_axis_anchor,
    prism_region_for,
)
from pytex.plotting._crystal3d_glyphs import (
    CrystalAtomGlyph,
    CrystalBondGlyph,
    CrystalCellGlyph,
    CrystalCellOverlay,
    CrystalDirectionGlyph,
    CrystalDirectionOverlay,
    CrystalPlaneGlyph,
    CrystalPlaneOverlay,
    CrystalScene,
    DirectionAnnotationStyle,
    PlaneAnnotationStyle,
    _merged_style_overrides,
)
from pytex.plotting._crystal_mesh import (
    _to_hex,
)
from pytex.plotting.styles import resolve_style


def _atom_glyphs_from_sites(
    atom_data: list[tuple[AtomicSite, np.ndarray]],
    crystal_style: dict[str, Any],
    *,
    atom_label_mode: str,
) -> tuple[CrystalAtomGlyph, ...]:
    """Turn (site, position) pairs into atom glyphs with occupancy sectors.

    Sites sharing one Cartesian position (mixed occupancy, the VESTA pie-sphere
    case) become consecutive azimuthal sectors of one shared-radius sphere; a
    total occupancy below one leaves a vacancy sector on the last glyph. Fully
    occupied lone sites keep the plain full-sphere defaults.
    """

    if atom_label_mode not in {"none", "species", "site"}:
        raise ValueError("atom_label_mode must be 'none', 'species', or 'site'.")
    radius_scale = float(crystal_style["atom_radius_scale"])
    radius_kind = str(crystal_style.get("atom_radius_kind", "covalent"))
    alpha = float(crystal_style["atom_alpha"])
    species_colors = _separated_species_colors([site.species for site, _ in atom_data])
    configured_colors = crystal_style.get("species_colors", {})
    if isinstance(configured_colors, Mapping):
        for species, color in configured_colors.items():
            if species in species_colors:
                species_colors[species] = _to_hex(color)
    groups: dict[tuple[float, float, float], list[tuple[AtomicSite, np.ndarray]]] = {}
    for site, position in atom_data:
        key = (round(position[0], 6), round(position[1], 6), round(position[2], 6))
        groups.setdefault(key, []).append((site, position))
    glyphs: list[CrystalAtomGlyph] = []
    for members in groups.values():
        shared_radius = radius_scale * max(
            display_radius_angstrom(site.species, kind=radius_kind) for site, _ in members
        )
        total_occupancy = sum(site.occupancy for site, _ in members)
        plain = len(members) == 1 and total_occupancy >= 1.0 - 1e-9
        cumulative = 0.0
        for index, (site, position) in enumerate(members):
            label: str | None = None
            if atom_label_mode == "species":
                label = site.species
            elif atom_label_mode == "site":
                label = site.label
            is_last = index == len(members) - 1
            vacancy = max(0.0, 1.0 - total_occupancy) if is_last and not plain else 0.0
            glyphs.append(
                CrystalAtomGlyph(
                    position_angstrom=position,
                    species=site.species,
                    radius_angstrom=shared_radius,
                    color=species_colors[site.species],
                    alpha=alpha,
                    occupancy=1.0 if plain else site.occupancy,
                    sector_start=0.0 if plain else cumulative,
                    vacancy_fraction=vacancy,
                    label=label,
                )
            )
            cumulative += site.occupancy
    return tuple(glyphs)


def build_crystal_scene(
    phase: Phase,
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
) -> CrystalScene:
    """Build a renderer-independent `CrystalScene` for one phase.

    ``render_style`` selects a VESTA-style visual system in one keyword:
    ``"ball_and_stick"`` (default), ``"space_filling"`` (atomic-radius spheres,
    bonds suppressed), ``"stick"`` (uniform thin cylinders), ``"wireframe"``
    (line bonds, marker atoms), or ``"polyhedral"`` (coordination polyhedra for
    every eligible species unless ``polyhedra_species`` narrows it). Partially
    occupied or mixed-species sites automatically render as VESTA-style
    occupancy sectors. ``atom_label_mode`` stamps per-atom text labels
    (``"species"`` or ``"site"``), and ``site_vectors`` maps site labels to
    crystal-Cartesian vectors (angstrom) drawn as arrows on every periodic copy
    of that site — the magnetic-moment / displacement-vector convention.
    """

    if any(value <= 0 for value in repeats):
        raise ValueError("repeats must contain strictly positive integers.")
    effective_overrides = _merged_style_overrides(render_style, style_overrides)
    style = resolve_style(theme=theme, style_path=style_path, overrides=effective_overrides)
    crystal_style = style["crystal"]
    if render_style == "space_filling":
        show_bonds = False
    # The prism is the conventional drawing of a hexagonal cell, and it is a
    # different volume from the rhombic block: three cells rather than one, so
    # its atoms are filtered out of a larger block rather than tiled.
    as_prism = bool(hexagonal_prism) and has_hexagonal_axes(phase)
    atom_data = _scene_atom_data(
        phase,
        repeats,
        as_prism=as_prism,
        include_boundary_atoms=include_boundary_atoms,
        slab_hkl=slab_hkl,
        slab_thickness_angstrom=slab_thickness_angstrom,
    )
    atoms = _atom_glyphs_from_sites(atom_data, crystal_style, atom_label_mode=atom_label_mode)
    bonds = _scene_bonds(atoms, crystal_style, bond_tolerance_angstrom) if show_bonds else []
    cells = _scene_cells(
        phase,
        repeats,
        as_prism=as_prism,
        show_unit_cells=show_unit_cells,
        cell_overlays=cell_overlays,
        crystal_style=crystal_style,
    )
    planes = _scene_planes(
        phase,
        repeats,
        as_prism=as_prism,
        plane_hkls=plane_hkls,
        plane_overlays=plane_overlays,
        crystal_style=crystal_style,
    )
    directions = _scene_directions(phase, repeats, direction_overlays, crystal_style)
    if site_vectors:
        directions.extend(_scene_site_vectors(atom_data, site_vectors, crystal_style))
    effective_polyhedra_species = polyhedra_species
    if render_style == "polyhedral" and not effective_polyhedra_species:
        # VESTA polyhedral style: every species that achieves >= 4-coordination
        # gets its coordination polyhedron unless the caller narrows the set.
        effective_polyhedra_species = tuple(
            dict.fromkeys(site.species for site, _ in atom_data)
        )
    return CrystalScene(
        phase=phase,
        atoms=atoms,
        bonds=tuple(bonds),
        cells=tuple(cells),
        planes=tuple(planes),
        directions=tuple(directions),
        # In prism mode the prism *is* the cell being shown, so the rhombic
        # supercell box is not drawn around it: two outlines would say the
        # crystal has boundaries in two different places.
        lattice_edges=() if as_prism else _supercell_box_edges(phase, repeats),
        repeats=repeats,
        polyhedra=_coordination_polyhedra(
            atoms,
            species=effective_polyhedra_species,
            bond_tolerance_angstrom=bond_tolerance_angstrom,
            crystal_style=crystal_style,
        ),
    )


def _scene_atom_data(
    phase: Phase,
    repeats: tuple[int, int, int],
    *,
    as_prism: bool,
    include_boundary_atoms: bool,
    slab_hkl: tuple[int, int, int] | None,
    slab_thickness_angstrom: float | None,
) -> list[tuple[AtomicSite, np.ndarray]]:
    """The displayed sites and their crystal-Cartesian positions, slab-filtered."""

    atom_data = (
        _hexagonal_prism_atom_positions(
            phase, repeats, include_boundary_atoms=include_boundary_atoms
        )
        if as_prism
        else _supercell_atom_positions(
            phase, repeats, include_boundary_atoms=include_boundary_atoms
        )
    )
    if slab_hkl is None or slab_thickness_angstrom is None:
        return list(atom_data)
    normal = phase.lattice.reciprocal_basis().matrix @ np.array(slab_hkl, dtype=np.float64)
    normal = normal / np.linalg.norm(normal)
    filtered: list[tuple[AtomicSite, np.ndarray]] = []
    for site, position in atom_data:
        distance = abs(float(np.dot(position, normal)) - 1.0 / np.linalg.norm(normal))
        if distance <= slab_thickness_angstrom:
            filtered.append((site, position))
    return filtered


def _scene_bonds(
    atoms: Sequence[CrystalAtomGlyph],
    crystal_style: Mapping[str, Any],
    bond_tolerance_angstrom: float,
) -> list[CrystalBondGlyph]:
    """Bonds between atom pairs closer than their covalent radii plus the tolerance."""

    two_tone = str(crystal_style.get("bond_color_mode", "two_tone")).lower() == "two_tone"
    bonds: list[CrystalBondGlyph] = []
    for i, atom_i in enumerate(atoms):
        for atom_j in atoms[i + 1 :]:
            cutoff = (
                covalent_radius_angstrom(atom_i.species)
                + covalent_radius_angstrom(atom_j.species)
                + bond_tolerance_angstrom
            )
            pair_distance = float(
                np.linalg.norm(atom_i.position_angstrom - atom_j.position_angstrom)
            )
            if not 1e-6 < pair_distance <= cutoff:
                continue
            bonds.append(
                CrystalBondGlyph(
                    start_angstrom=atom_i.position_angstrom,
                    end_angstrom=atom_j.position_angstrom,
                    color=crystal_style["bond_color"],
                    alpha=float(crystal_style["bond_alpha"]),
                    radius_angstrom=float(crystal_style["bond_radius_scale"])
                    * min(atom_i.radius_angstrom, atom_j.radius_angstrom),
                    start_color=atom_i.color if two_tone else None,
                    end_color=atom_j.color if two_tone else None,
                    start_species=atom_i.species,
                    end_species=atom_j.species,
                )
            )
    return bonds


def _styled(override: Any, crystal_style: Mapping[str, Any], key: str) -> float:
    """An overlay's own value, or the theme's when the overlay leaves it unset."""

    return float(crystal_style[key] if override is None else override)


def _scene_cells(
    phase: Phase,
    repeats: tuple[int, int, int],
    *,
    as_prism: bool,
    show_unit_cells: bool,
    cell_overlays: tuple[CrystalCellOverlay, ...],
    crystal_style: Mapping[str, Any],
) -> list[CrystalCellGlyph]:
    """The default cell outlines, if asked for, followed by the caller's overlays."""

    if not show_unit_cells:
        default_cells: tuple[CrystalCellOverlay, ...] = ()
    elif as_prism:
        # One outline, not three: the prism *is* the cell being shown, and
        # drawing the rhombi inside it would say the crystal has boundaries
        # where the picture does not.
        anchor = prism_axis_anchor(phase)
        default_cells = (
            CrystalCellOverlay(
                kind="hexagonal_prism",
                anchor_fractional=np.array([anchor[0], anchor[1], 0.0], dtype=np.float64),
                span_cells=(max(repeats[0], repeats[1]), max(repeats[0], repeats[1]), repeats[2]),
            ),
        )
    else:
        default_cells = tuple(
            CrystalCellOverlay(anchor_fractional=np.array([i, j, k], dtype=np.float64))
            for i in range(repeats[0])
            for j in range(repeats[1])
            for k in range(repeats[2])
        )
    merged_cell_overlays = default_cells + tuple(
        _coerce_cell_overlay(overlay, phase=phase) for overlay in cell_overlays
    )
    cells: list[CrystalCellGlyph] = []
    for cell_overlay in merged_cell_overlays:
        edges, faces = _cell_overlay_cartesian(phase, cell_overlay)
        cells.append(
            CrystalCellGlyph(
                kind=cell_overlay.kind,
                edges_angstrom=edges,
                faces_angstrom=faces if cell_overlay.show_faces else (),
                color=cell_overlay.color or crystal_style["cell_color"],
                alpha=_styled(cell_overlay.alpha, crystal_style, "cell_alpha"),
                face_alpha=_styled(cell_overlay.face_alpha, crystal_style, "cell_face_alpha"),
                linewidth=_styled(cell_overlay.linewidth, crystal_style, "cell_linewidth"),
            )
        )
    return cells


def _scene_planes(
    phase: Phase,
    repeats: tuple[int, int, int],
    *,
    as_prism: bool,
    plane_hkls: tuple[tuple[int, int, int], ...],
    plane_overlays: tuple[CrystalPlane | CrystalPlaneOverlay, ...],
    crystal_style: Mapping[str, Any],
) -> list[CrystalPlaneGlyph]:
    """Plane polygons clipped to the displayed volume; planes missing it are dropped."""

    merged_plane_overlays = tuple(
        CrystalPlaneOverlay(
            plane=CrystalPlane(MillerIndex(np.array(hkl), phase=phase), phase=phase),
            label_indices=tuple(int(value) for value in hkl),
        )
        for hkl in plane_hkls
    ) + tuple(_coerce_plane_overlay(overlay, phase=phase) for overlay in plane_overlays)
    planes: list[CrystalPlaneGlyph] = []
    for plane_overlay in merged_plane_overlays:
        display_indices = plane_overlay.label_indices or _default_plane_indices(plane_overlay.plane)
        polygon = _plane_polygon_for_box(
            phase,
            tuple(int(value) for value in plane_overlay.plane.miller.indices),
            repeats,
            region=prism_region_for(phase, repeats) if as_prism else None,
            # `None` asks for the family member with the largest cross-section
            # through the box, which is what a reader means by "the (110) plane
            # of this cell". An explicit overlay offset still wins.
            offset=(
                None if plane_overlay.offset is None else float(plane_overlay.offset)
            ),
        )
        if polygon is None:
            continue
        planes.append(
            CrystalPlaneGlyph(
                vertices_angstrom=polygon,
                normal_angstrom=plane_overlay.plane.normal,
                color=plane_overlay.color or crystal_style["plane_color"],
                alpha=_styled(plane_overlay.alpha, crystal_style, "plane_alpha"),
                label=plane_overlay.label or format_plane_indices(display_indices),
                annotation_style=plane_overlay.annotation_style
                or PlaneAnnotationStyle(
                    color=plane_overlay.color or crystal_style["plane_color"],
                    fontsize=float(crystal_style["plane_label_fontsize"]),
                    offset_fraction=float(crystal_style["plane_label_offset_fraction"]),
                ),
            )
        )
    return planes


def _scene_directions(
    phase: Phase,
    repeats: tuple[int, int, int],
    direction_overlays: tuple[CrystalDirection | CrystalDirectionOverlay, ...],
    crystal_style: Mapping[str, Any],
) -> list[CrystalDirectionGlyph]:
    """Direction arrows from anchors inside the repeated cell volume."""

    directions: list[CrystalDirectionGlyph] = []
    direct_basis = phase.lattice.direct_basis().matrix
    max_repeats = np.array(repeats, dtype=np.float64)
    for direction_overlay in tuple(
        _coerce_direction_overlay(item, phase=phase) for item in direction_overlays
    ):
        if np.any(direction_overlay.anchor_fractional < -1e-9) or np.any(
            direction_overlay.anchor_fractional > max_repeats + 1e-9
        ):
            raise ValueError(
                "CrystalDirectionOverlay.anchor_fractional must lie within the "
                "repeated cell volume."
            )
        endpoint_fractional = _direction_endpoint_fractional(
            direction_overlay.direction,
            anchor_fractional=direction_overlay.anchor_fractional,
            repeats=repeats,
            arrow_length_scale=direction_overlay.arrow_length_scale,
        )
        direction_display_indices: tuple[int, ...] | None = (
            direction_overlay.label_indices
            or _default_direction_indices(direction_overlay.direction)
        )
        directions.append(
            CrystalDirectionGlyph(
                start_angstrom=direct_basis @ direction_overlay.anchor_fractional,
                end_angstrom=direct_basis @ endpoint_fractional,
                color=direction_overlay.color or crystal_style["direction_color"],
                alpha=_styled(direction_overlay.alpha, crystal_style, "direction_alpha"),
                label=direction_overlay.label
                or (
                    format_direction_indices(direction_display_indices)
                    if direction_display_indices is not None
                    else ""
                ),
                annotation_style=direction_overlay.annotation_style
                or DirectionAnnotationStyle(
                    color=direction_overlay.color or crystal_style["direction_color"],
                    fontsize=float(crystal_style["direction_label_fontsize"]),
                    offset_fraction=float(crystal_style["direction_label_offset_fraction"]),
                ),
            )
        )
    return directions


def _scene_site_vectors(
    atom_data: list[tuple[AtomicSite, np.ndarray]],
    site_vectors: Mapping[str, Any],
    crystal_style: Mapping[str, Any],
) -> list[CrystalDirectionGlyph]:
    """One arrow per periodic copy of each labelled site.

    VESTA vector convention: every copy carries the same arrow (magnetic moment,
    displacement, force), drawn from the atom centre in crystal Cartesian
    angstrom.
    """

    vector_color = str(crystal_style.get("site_vector_color", "#b91c1c"))
    vector_style = DirectionAnnotationStyle(
        color=vector_color,
        fontsize=float(crystal_style["direction_label_fontsize"]),
        offset_fraction=float(crystal_style["direction_label_offset_fraction"]),
    )
    vectors_by_label = {
        str(label): as_float_array(vector, shape=(3,)) for label, vector in site_vectors.items()
    }
    unknown_labels = set(vectors_by_label) - {site.label for site, _ in atom_data}
    if unknown_labels:
        raise ValueError(
            f"site_vectors labels not present in the displayed cell: {sorted(unknown_labels)!r}"
        )
    arrows: list[CrystalDirectionGlyph] = []
    for site, position in atom_data:
        vector = vectors_by_label.get(site.label)
        if vector is None:
            continue
        arrows.append(
            CrystalDirectionGlyph(
                start_angstrom=position,
                end_angstrom=position + vector,
                color=vector_color,
                alpha=float(crystal_style["direction_alpha"]),
                label="",
                annotation_style=vector_style,
            )
        )
    return arrows
