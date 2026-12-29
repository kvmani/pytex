"""The crystal viewer's runnable examples, in the order the panel offers them.

Private part of :mod:`pytex.app.services.crystal`, which imports it.
"""

from __future__ import annotations

from pytex.app.registry import (
    REGISTRY,
    ExampleScenario,
)

# --------------------------------------------------------------------------
# Canonical examples
# --------------------------------------------------------------------------

REGISTRY.add_examples(
    (
        ExampleScenario(
            id="crystal.example.nacl",
            title="Rock salt: two interpenetrating fcc lattices",
            panel="crystal",
            summary="NaCl with the (100) cube face and the (111) close-packed plane drawn in.",
            teaches=(
                "Rotate until you look down [100]: sodium and chlorine alternate along every "
                "cube edge. The (111) plane, by contrast, cuts through atoms of only one species "
                "at a time — which is why the 111 reflection of NaCl is weak while 200 is strong."
            ),
            operation="crystal.scene",
            request={
                "phase": {"builtin": "nacl"},
                "planes": [[1, 0, 0], [1, 1, 1]],
                "atom_labels": "species",
            },
        ),
        ExampleScenario(
            id="crystal.example.reo3",
            title="Rhenium trioxide octahedron",
            panel="crystal",
            summary="One complete oxygen coordination shell in ideal cubic ReO₃.",
            teaches=(
                "Each of the six oxygen atoms lies half a cell edge from Re. "
                "Increase the repeat count along one axis to see how adjacent octahedra "
                "share an oxygen corner."
            ),
            operation="crystal.scene",
            request={
                "phase": {"builtin": "reo3"},
                "render_style": "polyhedral",
                "show_bonds": False,
            },
        ),
        ExampleScenario(
            id="crystal.example.fcc_slip",
            title="The fcc slip system, drawn",
            panel="crystal",
            summary="Austenite with (111) and the [1-10] slip direction superimposed.",
            teaches=(
                "The arrow lies *in* the polygon — that is what h·u + k·v + l·w = 0 looks like. "
                "Turn the structure until the (111) plane is edge-on and the atoms in it line up "
                "into the close-packed rows the dislocation actually moves along."
            ),
            operation="crystal.scene",
            request={
                "phase": {"builtin": "austenite_fcc"},
                "planes": [[1, 1, 1]],
                "directions": [[1, -1, 0]],
                "repeat_a": 2,
                "repeat_b": 2,
                "repeat_c": 2,
            },
        ),
        ExampleScenario(
            id="crystal.example.bcc",
            title="Ferrite and its {110} planes",
            panel="crystal",
            summary="bcc iron with two members of the {110} family drawn in.",
            teaches=(
                "The body-centring atom sits in every (110) plane, not between them — which is "
                "why {110} is the most densely packed plane of a bcc metal and carries most of "
                "its slip, despite bcc having no truly close-packed plane at all."
            ),
            operation="crystal.scene",
            request={
                "phase": {"builtin": "fe_bcc"},
                "planes": [[1, 1, 0], [1, -1, 0]],
                "repeat_a": 2,
                "repeat_b": 2,
                "repeat_c": 2,
            },
        ),
        ExampleScenario(
            id="crystal.example.zr_basal",
            title="Zirconium: basal and prism planes together",
            panel="crystal",
            summary="hcp zirconium with (0001) and a prism plane, plus the a-direction.",
            teaches=(
                "The basal plane is close-packed and the prism plane is not, and the picture "
                "shows why: turn it so the basal plane is edge-on and the ABAB stacking is "
                "visible as two offset layers. That stacking, not symmetry alone, is what makes "
                "prism slip compete with basal slip in zirconium."
            ),
            operation="crystal.scene",
            request={
                "phase": {"builtin": "zr_hcp"},
                "planes": [[0, 0, 1], [1, 0, 0]],
                "directions": [[1, 0, 0]],
                "repeat_a": 2,
                "repeat_b": 2,
                "repeat_c": 2,
            },
        ),
    )
)
