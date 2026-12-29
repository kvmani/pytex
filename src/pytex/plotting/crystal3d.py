"""VESTA-class 3D crystal-structure scenes and their matplotlib renderer.

Architecture (kept strictly two-layer so the scene model stays portable):

1. **Scene model** — `build_crystal_scene` turns a `Phase` (lattice + unit
   cell + symmetry) into a `CrystalScene`: an immutable, renderer-independent
   scene graph of typed glyphs (`CrystalAtomGlyph`, `CrystalBondGlyph`,
   `CrystalCellGlyph`, `CrystalPlaneGlyph`, `CrystalDirectionGlyph`). Glyphs
   carry only geometry (angstrom coordinates), colors, and annotation intent;
   nothing matplotlib-specific. Any future backend (OpenGL/GUI, ray tracer,
   web) can consume a `CrystalScene` unchanged.
2. **Renderer** — `plot_crystal_structure_3d` rasterizes a scene with
   matplotlib. Atoms and bonds become quad meshes lit by a Blinn-Phong-style
   model (`_lit_face_colors`) and are drawn as ONE depth-sorted
   `Poly3DCollection`, so atoms and bonds occlude each other correctly from
   every viewing angle (per-artist painter's-order artifacts are avoided by
   construction). Bonds render two-tone (each half in its atom's color, the
   VESTA convention) whenever their glyphs carry per-end colors.

Styling comes from the YAML theme system (`crystal` section); every knob used
here (lighting strengths, mesh resolutions, render modes, bond color mode)
has a theme default and can be overridden per call via ``style_overrides``.

The implementation lives in private part modules: ``_crystal3d_glyphs``,
``_crystal3d_geometry``, ``_crystal3d_scene`` and ``_crystal3d_draw``. Every
public name is importable from here.
"""

from __future__ import annotations

from pytex.plotting._crystal3d_draw import plot_crystal_structure_3d
from pytex.plotting._crystal3d_geometry import (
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
    CrystalPolyhedronGlyph,
    CrystalScene,
    DirectionAnnotationStyle,
    PlaneAnnotationStyle,
)
from pytex.plotting._crystal3d_scene import build_crystal_scene

__all__ = [
    "CrystalAtomGlyph",
    "CrystalBondGlyph",
    "CrystalCellGlyph",
    "CrystalCellOverlay",
    "CrystalDirectionGlyph",
    "CrystalDirectionOverlay",
    "CrystalPlaneGlyph",
    "CrystalPlaneOverlay",
    "CrystalPolyhedronGlyph",
    "CrystalScene",
    "DirectionAnnotationStyle",
    "PlaneAnnotationStyle",
    "build_crystal_scene",
    "has_hexagonal_axes",
    "plot_crystal_structure_3d",
    "prism_axis_anchor",
    "prism_region_for",
]
