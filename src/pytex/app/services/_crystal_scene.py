"""A crystal structure as a scene the viewer turns in the hand.

Registers ``crystal.scene``.
Private part of :mod:`pytex.app.services.crystal`, which imports it.
"""

from __future__ import annotations

from typing import Any

from pytex.app.errors import InvalidInputError
from pytex.app.phases import phase_from_request
from pytex.app.registry import (
    REGISTRY,
    BooleanParameter,
    ChoiceParameter,
    IndicesListParameter,
    IntegerParameter,
    NumberParameter,
)
from pytex.app.results import AppResult, Column, ResultTable
from pytex.app.services._crystal_appearance import (
    _CITATION_VESTA,
    _RENDER_STYLES,
    _direction_overlay,
    _plane_overlay,
)
from pytex.app.services._crystal_camera import scene_payload
from pytex.app.services.calculator import (
    direction_label,
    phase_parameter,
    plane_label,
)


@REGISTRY.operation(
    "crystal.scene",
    title="Crystal structure",
    summary="The 3D structure, with any number of planes and directions superimposed.",
    help_text=(
        "Builds the structure as a scene you can rotate: drag to turn it, scroll to zoom, and "
        "hover any atom or bond for its identity and its bond length.\n\n"
        "Enter as many planes and directions as you like — each plane is clipped to the cell and "
        "drawn as a translucent polygon with its indices, and each direction is drawn as a "
        "labelled arrow from the cell origin. Superimposing a slip plane and its Burgers "
        "direction is the canonical use: the arrow must lie *in* the polygon, and seeing that it "
        "does is worth more than checking that the zone-law integer is zero.\n\n"
        "The render style changes the whole visual system at once. Ball-and-stick reads best "
        "behind plane overlays; space-filling shows packing; polyhedral is the mineralogist's "
        "view of a framework structure."
    ),
    parameters=(
        phase_parameter(),
        ChoiceParameter(
            name="render_style",
            label="Style",
            help_text="The visual system for atoms and bonds.",
            options=_RENDER_STYLES,
            default="ball_and_stick",
        ),
        IntegerParameter(
            name="repeat_a",
            label="Repeats along a",
            help_text="How many cells to build along a. More cells show longer-range structure.",
            default=1,
            minimum=1,
            maximum=6,
            group="Extent",
            symbol="a",
            row="Repeats",
        ),
        IntegerParameter(
            name="repeat_b",
            label="Repeats along b",
            help_text="How many cells to build along b.",
            default=1,
            minimum=1,
            maximum=6,
            group="Extent",
            symbol="b",
            row="Repeats",
        ),
        IntegerParameter(
            name="repeat_c",
            label="Repeats along c",
            help_text="How many cells to build along c.",
            default=1,
            minimum=1,
            maximum=6,
            group="Extent",
            symbol="c",
            row="Repeats",
        ),
        IndicesListParameter(
            name="planes",
            label="Planes to superimpose (hkl)",
            help_text=(
                "One plane per row. Each is drawn as a translucent polygon clipped to the cell "
                "and labelled with its indices. Leave empty for none."
            ),
            required=False,
            group="Overlays",
        ),
        IndicesListParameter(
            name="directions",
            label="Directions to superimpose [uvw]",
            help_text="One direction per row, drawn as a labelled arrow from the cell origin.",
            required=False,
            group="Overlays",
        ),
        BooleanParameter(
            name="show_bonds",
            label="Draw bonds",
            help_text=(
                "Bonds are inferred from covalent radii plus a tolerance, not read from a file, "
                "so they are an aid to reading the picture rather than a statement about "
                "chemistry."
            ),
            default=True,
            group="Overlays",
        ),
        BooleanParameter(
            name="show_unit_cells",
            label="Outline every cell",
            help_text="Draw the edges of each repeated cell, not only the outer box.",
            default=False,
            group="Overlays",
        ),
        BooleanParameter(
            name="hexagonal_prism",
            label="Draw hexagonal phases as the prism",
            help_text=(
                "Draw a hexagonal phase as its hexagonal prism — three cells about one "
                "atomic column — rather than as the 120-degree rhombus the lattice is "
                "written on. The prism is the figure the sixfold symmetry is visible in; the "
                "rhombus shows a third of it. Plane overlays follow, so a basal plane is "
                "clipped to the hexagon. Ignored for phases that are not on hexagonal axes."
            ),
            default=True,
            group="Extent",
        ),
        ChoiceParameter(
            name="atom_labels",
            label="Atom labels",
            help_text="Label every atom with its element or its site name.",
            options=(
                ("none", "None", "No labels; cleanest for dense structures."),
                ("species", "Element", "The element symbol on each atom."),
                ("site", "Site", "The crystallographic site label, as in the CIF."),
            ),
            default="none",
            advanced=True,
            group="Overlays",
        ),
        NumberParameter(
            name="bond_tolerance_angstrom",
            label="Bond tolerance",
            help_text=(
                "Added to the sum of covalent radii when deciding whether two atoms are bonded. "
                "Raise it to catch long bonds; raise it too far and everything bonds to "
                "everything."
            ),
            units="Å",
            default=0.45,
            minimum=0.0,
            maximum=2.0,
            advanced=True,
            group="Overlays",
        ),
    ),
    returns="The scene under `data.scene`; the atom list as the table.",
    panel="crystal",
    citations=(_CITATION_VESTA,),
    tags=("crystal", "structure", "3D", "viewer", "plane", "direction", "unit cell", "bonds"),
)
def _crystal_scene(request: dict[str, Any]) -> dict[str, Any]:
    from pytex.plotting.crystal3d import build_crystal_scene

    spec, phase = phase_from_request(request["phase"])
    if not spec.has_structure:
        raise InvalidInputError(
            f"{spec.name} carries no atomic basis, so there is nothing to draw.",
            field="phase",
            hint=(
                "Choose a built-in phase, or add atomic sites to the phase description. Lattice "
                "geometry alone supports the calculator but not the viewer."
            ),
        )
    repeats = (int(request["repeat_a"]), int(request["repeat_b"]), int(request["repeat_c"]))
    plane_rows = tuple(request.get("planes") or ())
    direction_rows = tuple(request.get("directions") or ())

    scene = build_crystal_scene(
        phase,
        repeats=repeats,
        render_style=str(request["render_style"]),
        show_bonds=bool(request["show_bonds"]),
        bond_tolerance_angstrom=float(request["bond_tolerance_angstrom"]),
        show_unit_cells=bool(request["show_unit_cells"]),
        hexagonal_prism=bool(request["hexagonal_prism"]),
        atom_label_mode=str(request["atom_labels"]),
        plane_overlays=tuple(_plane_overlay(row, phase) for row in plane_rows),
        direction_overlays=tuple(_direction_overlay(row, phase) for row in direction_rows),
    )
    plane_texts = tuple(plane_label(row, spec=spec) for row in plane_rows)
    direction_texts = tuple(direction_label(row, spec=spec) for row in direction_rows)
    payload = scene_payload(
        scene,
        spec=spec,
        plane_labels=plane_texts,
        direction_labels=direction_texts,
        plane_rows=plane_rows,
        direction_rows=direction_rows,
    )

    rows = tuple(
        {
            "index": index + 1,
            "species": atom["species"],
            "x": atom["position"][0],
            "y": atom["position"][1],
            "z": atom["position"][2],
            "occupancy": atom["occupancy"],
        }
        for index, atom in enumerate(payload["atoms"])
    )
    bond_summary = {
        f"{pair[0]}-{pair[1]}": stats for pair, stats in scene.bond_length_summary().items()
    }
    overlay_text = ", ".join([*plane_texts, *direction_texts])
    result = AppResult(
        title=f"{spec.name}: crystal structure",
        summary=(
            f"{len(rows)} atoms in a {repeats[0]}x{repeats[1]}x{repeats[2]} block of "
            f"{spec.name} ({spec.crystal_system}, {spec.point_group})"
            + (f", with {overlay_text} superimposed" if overlay_text else "")
            + ". Positions are Cartesian angstrom in the crystal frame. Bonds are inferred from "
            "covalent radii plus the stated tolerance, so they aid reading rather than assert "
            "chemistry."
        ),
        table=ResultTable(
            columns=(
                Column("index", "#", numeric=True),
                Column("species", "Element"),
                Column("x", "x", units="Å", numeric=True, digits=5),
                Column("y", "y", units="Å", numeric=True, digits=5),
                Column("z", "z", units="Å", numeric=True, digits=5),
                Column("occupancy", "Occupancy", numeric=True, digits=3),
            ),
            rows=rows,
            caption=f"Atom positions in the displayed block of {spec.name}.",
        ),
        data={
            "scene": payload,
            "bond_summary": bond_summary,
            "repeats": list(repeats),
        },
        inputs={
            "phase": spec.to_json(),
            "render_style": request["render_style"],
            "repeat_a": repeats[0],
            "repeat_b": repeats[1],
            "repeat_c": repeats[2],
            "planes": [list(row) for row in plane_rows],
            "directions": [list(row) for row in direction_rows],
            "show_bonds": bool(request["show_bonds"]),
            "show_unit_cells": bool(request["show_unit_cells"]),
            "hexagonal_prism": bool(request["hexagonal_prism"]),
            "atom_labels": request["atom_labels"],
            "bond_tolerance_angstrom": float(request["bond_tolerance_angstrom"]),
        },
        citations=(_CITATION_VESTA,),
    )
    return result.to_json()
