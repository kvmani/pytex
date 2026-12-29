"""The viewer's render styles and appearance controls, scene overlays and camera
angles.

Private part of :mod:`pytex.app.services.crystal`, which imports it.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import numpy as np

from pytex.app.errors import InvalidInputError
from pytex.core.lattice import CrystalDirection, CrystalPlane, MillerIndex, Phase

_CITATION_VESTA = (
    "Momma & Izumi, VESTA 3, J. Appl. Crystallogr. 44 (2011) 1272 (visual conventions)."
)


_RENDER_STYLES = (
    (
        "ball_and_stick",
        "Ball and stick",
        "Spheres at covalent-radius scale joined by bonds. The default, and the clearest for "
        "seeing how planes cut a structure.",
    ),
    (
        "space_filling",
        "Space filling",
        "Atomic-radius spheres, bonds suppressed. Shows packing and free volume.",
    ),
    ("stick", "Stick", "Uniform thin bonds with small atoms. Best for open framework structures."),
    ("wireframe", "Wireframe", "Line bonds and marker atoms. Lightest to read behind overlays."),
    (
        "polyhedral",
        "Polyhedral",
        "Show the convex hull of nearby atoms around each eligible site.",
    ),
)


_HEX_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")


_APPEARANCE_DEFAULTS: dict[str, Any] = {
    "show_atoms": True,
    "show_bonds": True,
    "show_cells": True,
    "show_planes": True,
    "show_directions": True,
    "show_labels": True,
    "show_gizmo": True,
    "atom_scale": 1.0,
    "atom_opacity": 1.0,
    "surface_finish": "glossy",
    "light_direction": [-0.5, 0.5, 0.7071067811865476],
    "light_ambient": 0.42,
    "light_diffuse": 0.78,
    "light_specular": 0.38,
    "atom_shininess": 26.0,
    "depth_cue_strength": 0.18,
    "species_colors": {},
    "bond_color": "#64748b",
    "bond_width": 1.0,
    "bond_opacity": 0.85,
    "cell_color": "#64748b",
    "cell_width": 1.0,
    "cell_opacity": 0.5,
    "plane_color": "#0f766e",
    "plane_opacity": 0.28,
    "direction_color": "#2563eb",
    "direction_width": 1.0,
    "direction_opacity": 0.96,
    "annotation_scale": 1.0,
}


def _appearance(request_value: Any) -> dict[str, Any]:
    """Validate presentation-only crystal properties from the shared frontend."""

    raw = dict(request_value or {})
    unknown = sorted(set(raw) - set(_APPEARANCE_DEFAULTS))
    if unknown:
        raise InvalidInputError(
            f"Unknown crystal appearance setting(s): {', '.join(unknown)}.",
            field="appearance",
            hint="Reset object properties in the Crystal Viewer and try again.",
        )
    result = {**_APPEARANCE_DEFAULTS, **raw}
    for key in (
        "show_atoms",
        "show_bonds",
        "show_cells",
        "show_planes",
        "show_directions",
        "show_labels",
        "show_gizmo",
    ):
        if not isinstance(result[key], bool):
            raise InvalidInputError(f"appearance.{key} must be true or false.", field="appearance")
    if result["surface_finish"] not in {"flat", "matte", "glossy"}:
        raise InvalidInputError(
            "appearance.surface_finish must be 'flat', 'matte', or 'glossy'.",
            field="appearance",
        )
    for key, (minimum, maximum) in _APPEARANCE_BOUNDS.items():
        result[key] = _bounded_appearance_number(key, result[key], minimum, maximum)
    result["light_direction"] = _appearance_light_direction(result["light_direction"])
    for key in ("bond_color", "cell_color", "plane_color", "direction_color"):
        if not isinstance(result[key], str) or not _HEX_COLOR.fullmatch(result[key]):
            raise InvalidInputError(
                f"appearance.{key} must be a #RRGGBB colour.", field="appearance"
            )
        result[key] = result[key].lower()
    result["species_colors"] = _appearance_species_colors(result["species_colors"])
    return result


_APPEARANCE_BOUNDS: dict[str, tuple[float, float]] = {
    "atom_scale": (0.2, 2.5),
    "atom_opacity": (0.1, 1.0),
    "light_ambient": (0.05, 1.0),
    "light_diffuse": (0.0, 1.25),
    "light_specular": (0.0, 1.0),
    "atom_shininess": (2.0, 96.0),
    "depth_cue_strength": (0.0, 0.75),
    "bond_width": (0.2, 3.0),
    "bond_opacity": (0.05, 1.0),
    "cell_width": (0.2, 3.0),
    "cell_opacity": (0.05, 1.0),
    "plane_opacity": (0.02, 0.85),
    "direction_width": (0.2, 3.0),
    "direction_opacity": (0.05, 1.0),
    "annotation_scale": (0.5, 2.5),
}


def _bounded_appearance_number(key: str, raw: Any, minimum: float, maximum: float) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError) as error:
        raise InvalidInputError(
            f"appearance.{key} must be a number.", field="appearance"
        ) from error
    if not np.isfinite(value) or not minimum <= value <= maximum:
        raise InvalidInputError(
            f"appearance.{key} must be between {minimum:g} and {maximum:g}.",
            field="appearance",
        )
    return value


def _appearance_light_direction(raw: Any) -> list[float]:
    """The light direction as a unit three-vector."""

    try:
        light_direction = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise InvalidInputError(
            "appearance.light_direction must contain three numbers.", field="appearance"
        ) from error
    if (
        light_direction.shape != (3,)
        or not np.all(np.isfinite(light_direction))
        or np.linalg.norm(light_direction) <= 1e-12
    ):
        raise InvalidInputError(
            "appearance.light_direction must be a finite, non-zero three-vector.",
            field="appearance",
        )
    unit: list[float] = (light_direction / np.linalg.norm(light_direction)).tolist()
    return unit


def _appearance_species_colors(species_colors: Any) -> dict[str, str]:
    """Per-species colour overrides, with names checked and colours lower-cased."""

    if not isinstance(species_colors, dict) or len(species_colors) > 64:
        raise InvalidInputError(
            "appearance.species_colors must be an object with at most 64 entries.",
            field="appearance",
        )
    clean_species: dict[str, str] = {}
    for species, color in species_colors.items():
        if not isinstance(species, str) or not species.strip() or len(species) > 16:
            raise InvalidInputError(
                "Invalid species name in appearance colours.", field="appearance"
            )
        if not isinstance(color, str) or not _HEX_COLOR.fullmatch(color):
            raise InvalidInputError(
                f"The appearance colour for {species!r} must be #RRGGBB.", field="appearance"
            )
        clean_species[species] = color.lower()
    return clean_species


def _appearance_style(appearance: dict[str, Any], render_style: str) -> dict[str, Any]:
    atom_base = {
        "space_filling": 1.0,
        "stick": 0.24,
        "wireframe": 0.3,
        "polyhedral": 0.4,
    }.get(render_style, 0.55)
    bond_base = 1.0 if render_style == "stick" else 0.22
    finish = str(appearance["surface_finish"])
    finish_specular = {"flat": 0.0, "matte": 0.12, "glossy": 1.0}[finish]
    light_ambient = 1.0 if finish == "flat" else appearance["light_ambient"]
    light_diffuse = 0.0 if finish == "flat" else appearance["light_diffuse"]
    light_specular = 0.0 if finish == "flat" else appearance["light_specular"]
    crystal: dict[str, Any] = {
        "atom_radius_scale": atom_base * appearance["atom_scale"],
        "atom_alpha": appearance["atom_opacity"],
        "species_colors": appearance["species_colors"],
        "light_direction": appearance["light_direction"],
        "light_ambient": light_ambient,
        "light_diffuse": light_diffuse,
        "light_specular": light_specular,
        "atom_specular_strength": finish_specular,
        "bond_specular_strength": 0.28 * finish_specular,
        "atom_shininess": appearance["atom_shininess"],
        "bond_shininess": max(4.0, appearance["atom_shininess"] * 0.55),
        "depth_cue_strength": appearance["depth_cue_strength"],
        "bond_color_mode": "uniform",
        "bond_color": appearance["bond_color"],
        "bond_alpha": appearance["bond_opacity"],
        "bond_radius_scale": bond_base * appearance["bond_width"],
        "bond_radius": 1.2 * appearance["bond_width"],
        "cell_color": appearance["cell_color"],
        "cell_alpha": appearance["cell_opacity"],
        "cell_linewidth": appearance["cell_width"],
        "lattice_color": appearance["cell_color"],
        "lattice_linewidth": 1.5 * appearance["cell_width"],
        "plane_color": appearance["plane_color"],
        "plane_alpha": appearance["plane_opacity"],
        "direction_color": appearance["direction_color"],
        "direction_alpha": appearance["direction_opacity"],
        "direction_linewidth": 2.2 * appearance["direction_width"],
        "atom_label_fontsize": 10.0 * appearance["annotation_scale"],
        "plane_label_fontsize": 11.0 * appearance["annotation_scale"],
        "direction_label_fontsize": 11.0 * appearance["annotation_scale"],
    }
    if not appearance["show_atoms"]:
        crystal["atom_render_mode"] = "none"
    if not appearance["show_cells"]:
        crystal["cell_alpha"] = 0.0
        crystal["cell_linewidth"] = 0.0
        crystal["lattice_linewidth"] = 0.0
    if not appearance["show_labels"]:
        crystal["atom_label_fontsize"] = 0.01
        crystal["plane_label_fontsize"] = 0.01
        crystal["direction_label_fontsize"] = 0.01
    return {"crystal": crystal}


def _plane_overlay(indices: tuple[int, ...], phase: Phase) -> CrystalPlane:
    return CrystalPlane(
        miller=MillerIndex(indices=np.asarray(indices, dtype=int), phase=phase), phase=phase
    )


def _direction_overlay(indices: tuple[int, ...], phase: Phase) -> CrystalDirection:
    return CrystalDirection(coordinates=np.asarray(indices, dtype=float), phase=phase)


def _overlay_label(default: str, replacements: Sequence[str] | None, index: int) -> str:
    """The caller's label for overlay ``index``, or the scene's own."""

    if replacements is None or index >= len(replacements):
        return str(default)
    return str(replacements[index])


def camera_angles_from_matrix(matrix: Any) -> tuple[float, float]:
    """Convert a browser camera matrix into the renderer's elevation and azimuth.

    Purpose
    -------
    The interactive view holds its camera as a 3x3 rotation, because that is
    what a drag composes cleanly; the publication renderer is driven by an
    elevation and an azimuth. This is the one conversion between them, and it
    lives here rather than in JavaScript so that the exported figure and the
    on-screen view cannot disagree through two slightly different derivations.

    The third row of the camera matrix is the direction the viewer looks along,
    expressed in crystal coordinates. Elevation is its angle above the xy-plane
    and azimuth is its bearing within that plane, which is precisely how
    matplotlib's 3-D axes define ``elev`` and ``azim``.

    Parameters
    ----------
    matrix : array-like
        Nine numbers in row-major order, or a ``(3, 3)`` array.

    Returns
    -------
    tuple of (float, float)
        Elevation and azimuth in degrees.

    Raises
    ------
    InvalidInputError
        If the matrix is not nine finite numbers, or its view row is degenerate.
    """

    values = np.asarray(matrix, dtype=float).reshape(-1)
    if values.size != 9 or not np.all(np.isfinite(values)):
        raise InvalidInputError(
            "The camera matrix must be nine finite numbers in row-major order.",
            field="camera_matrix",
            hint="Reset the view and try again.",
        )
    forward = values.reshape(3, 3)[2]
    norm = float(np.linalg.norm(forward))
    if norm < 1e-9:
        raise InvalidInputError(
            "The camera matrix has a degenerate viewing direction.",
            field="camera_matrix",
            hint="Reset the view and try again.",
        )
    forward = forward / norm
    elevation = float(np.degrees(np.arcsin(np.clip(forward[2], -1.0, 1.0))))
    azimuth = float(np.degrees(np.arctan2(forward[1], forward[0])))
    return elevation, azimuth
