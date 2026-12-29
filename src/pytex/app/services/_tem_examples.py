"""The TEM panel's runnable examples, in the order the panel offers them.

Private part of :mod:`pytex.app.services.tem`, which imports it.
"""

from __future__ import annotations

from pytex.app.registry import (
    REGISTRY,
    ExampleScenario,
)

REGISTRY.add_examples(
    (
        ExampleScenario(
            id="tem.example.gallery_fcc_001",
            title="Practice: index an fcc [001] pattern",
            panel="tem",
            summary="A simulated aluminium plate down [001], with the answer known.",
            teaches=(
                "Start here. The four innermost spots are 200-type, at 90° to each other and all "
                "the same length; the next four are 220-type, at 45° and longer by √2. That "
                "ratio-and-angle signature identifies a cubic ⟨001⟩ zone without using the camera "
                "constant at all — the calibration only enters when you want the lattice "
                "parameter, which is exactly why a wrong camera constant produces a "
                "self-consistent pattern of the wrong material."
            ),
            operation="tem.gallery_pattern",
            request={"pattern": "fcc_al_001"},
        ),
        ExampleScenario(
            id="tem.example.gallery_bcc_110",
            title="Practice: the bcc [110] rectangle",
            panel="tem",
            summary="A simulated ferrite plate down [110], off-centre and rolled.",
            teaches=(
                "The two shortest vectors here are perpendicular but unequal, in the ratio √2 for "
                "any bcc metal — so the rectangle is a lattice-independent check on your beam "
                "centre and your calibration. This is the pattern most often misread as a cubic "
                "⟨001⟩ square, which then indexes to a plausible and entirely wrong lattice "
                "parameter. Note also that the beam is not at the middle of the frame, as it "
                "generally is not on a real plate."
            ),
            operation="tem.gallery_pattern",
            request={"pattern": "bcc_fe_110"},
        ),
        ExampleScenario(
            id="tem.example.gallery_hcp_prism",
            title="Practice: measuring c/a from one hcp pattern",
            panel="tem",
            summary="A simulated zirconium plate down [2̄110], the prism zone.",
            teaches=(
                "The rectangle's aspect ratio here is √3·a/c — 1.088 for zirconium, 1.091 for "
                "titanium, 1.067 for magnesium — so this single pattern measures the axial ratio "
                "and separates the hcp metals from one another with no calibration whatsoever, "
                "because a ratio of two lengths on the same plate does not care what the camera "
                "constant is. Note that 0001 is absent while 0002 is present: the hcp basis "
                "extinguishes odd l on the 000l row, so a 0001 spot on a real plate is double "
                "diffraction rather than a lattice reflection."
            ),
            operation="tem.gallery_pattern",
            request={"pattern": "hcp_zr_2-1-10"},
        ),
        ExampleScenario(
            id="tem.example.atlas_from_bcc_110",
            title="Where can I go from bcc [110]?",
            panel="tem",
            summary="Every zone axis within 60° of ⟨110⟩ in ferrite, ranked and checked.",
            teaches=(
                "The answer is not the axis with the smallest angle. ⟨210⟩ is nearest at 18.43° "
                "but shows twelve reflections; ⟨111⟩ is twice as far at 35.26° and shows "
                "thirty-six, with six-fold symmetry that is unmistakable the moment it arrives. "
                "The cost of a tilt is a few minutes and the risk of losing the grain; the value "
                "is the information the new pattern carries, and this table is what lets you "
                "weigh one against the other before touching the controls. Raise the index limit "
                "to 3 and nearer families appear — ⟨320⟩ at 11.31° with eight reflections — which "
                "is the trade-off made explicit."
            ),
            operation="tem.zone_axis_atlas",
            request={
                "phase": {"builtin": "fe_bcc"},
                "current_zone_axis": [1, 1, 0],
                "alpha_limit_deg": 30.0,
                "beta_limit_deg": 20.0,
            },
        ),
        ExampleScenario(
            id="tem.example.tilt_001_to_011",
            title="A 45 degree move a standard holder cannot make",
            panel="tem",
            summary="Austenite [001] to [011] on a ±30°/±20° double-tilt holder.",
            teaches=(
                "⟨011⟩ is 45° from [001], and no combination of ±30° alpha and ±20° beta reaches "
                "45°. The planner says so and reports the closest approach instead of refusing — "
                "which is the useful answer, because a pole 15° off axis is often still workable. "
                "This is the case worth recognising before the tilting starts, not after."
            ),
            operation="tem.plan_tilt",
            request={
                "phase": {"builtin": "austenite_fcc"},
                "current_zone_axis": [0, 0, 1],
                "target_zone_axis": [0, 1, 1],
                "alpha_limit_deg": 30.0,
                "beta_limit_deg": 20.0,
            },
        ),
        ExampleScenario(
            id="tem.example.tilt_roll_matters",
            title="The same move, reachable — because of the roll",
            panel="tem",
            summary="The identical target on a ±40°/±40° holder, rolled 45° about the beam.",
            teaches=(
                "Change only the rotation about the beam and eight members of ⟨011⟩ become "
                "reachable where none were. That is the point of the roll field: one indexed "
                "pattern cannot give it, every roll produces identical spot positions, and yet "
                "reachability depends on it entirely. Set it from a second pattern rather than "
                "guessing, and read the waypoint list for the axes on the way."
            ),
            operation="tem.plan_tilt",
            request={
                "phase": {"builtin": "austenite_fcc"},
                "current_zone_axis": [0, 0, 1],
                "target_zone_axis": [0, 1, 1],
                "alpha_limit_deg": 40.0,
                "beta_limit_deg": 40.0,
                "beam_rotation_deg": 45.0,
            },
        ),
        ExampleScenario(
            id="tem.example.tilt_111",
            title="Reaching [111] from [001]",
            panel="tem",
            summary="A 54.7° move that needs a wide holder, on a ±60° stage.",
            teaches=(
                "A given zone axis corresponds to essentially one (alpha, beta) pair, not to a "
                "choice of routes that can be traded off — so reachability is that single pair "
                "against the envelope, and there is no combining a large alpha with a large beta "
                "to reach further. Here the move is 54.7° and lands almost entirely on one axis, "
                "which is why a ±30° holder cannot make it however the tilts are divided."
            ),
            operation="tem.plan_tilt",
            request={
                "phase": {"builtin": "austenite_fcc"},
                "current_zone_axis": [0, 0, 1],
                "target_zone_axis": [1, 1, 1],
                "alpha_limit_deg": 60.0,
                "beta_limit_deg": 60.0,
                "beam_rotation_deg": 45.0,
            },
        ),
        ExampleScenario(
            id="tem.example.simulate_hcp_basal",
            title="Basal zirconium, the pattern to recognise",
            panel="tem_simulator",
            summary="Zirconium down [0001]: the six-fold plate every hcp session starts from.",
            teaches=(
                "The basal pattern of an hcp metal is the one a microscopist recognises on "
                "sight, and it is worth knowing why it looks the way it does. Every reflection "
                "in the zone of [0001] has l = 0, so the pattern is the reciprocal net of the "
                "basal plane alone: a six-fold arrangement whose innermost ring is the six "
                "{10-10} prism reflections and whose next is the six {11-20}. Their radii are "
                "in the ratio sqrt(3), which is a statement about the hexagonal net rather than "
                "about zirconium, and it is the first thing to check on a real plate. Nothing "
                "here depends on c/a: the c axis is along the beam and does not appear."
            ),
            operation="tem.simulate_saed",
            request={
                "phase": {"builtin": "zr_hcp"},
                "orientation_source": "uvw",
                "zone_axis": [0, 0, 1],
                "camera_length_mm": 400.0,
                "beam_energy_kev": 200.0,
            },
        ),
        ExampleScenario(
            id="tem.example.simulate_fcc_110_kikuchi",
            title="Austenite down [110], with its bands",
            panel="tem_simulator",
            summary="A rectangular fcc net, and the Kikuchi bands that cross it.",
            teaches=(
                "The [110] pattern of an fcc phase is rectangular rather than square, and the "
                "ratio of its two axes is the check that it is [110] and not [100]. Drawing the "
                "bands on the same orientation shows the relation the overlay exists for: the "
                "band belonging to (hkl) runs perpendicular to the line from the transmitted "
                "beam to its own spot, and is as wide as that spot is far out. Both are "
                "consequences of the band and the spot being pole and polar of one reciprocal "
                "vector, so a plate on which they disagree has a calibration error rather than "
                "an indexing one."
            ),
            operation="tem.simulate_saed",
            request={
                "phase": {"builtin": "austenite_fcc"},
                "orientation_source": "uvw",
                "zone_axis": [1, 1, 0],
                "in_plane_rotation_deg": 15.0,
                "camera_length_mm": 500.0,
                "show_kikuchi": True,
            },
        ),
        ExampleScenario(
            id="tem.example.simulate_from_orientation",
            title="A measured orientation, resolved to its zone axis",
            panel="tem_simulator",
            summary="Bunge angles in, the nearest zone axis and its deviation out.",
            teaches=(
                "An orientation measured by EBSD is three angles, and a diffraction pattern is "
                "a zone axis: the two are the same information only when the orientation "
                "happens to put a rational direction on the beam. Given (phi1, Phi, phi2) this "
                "reports which low-index axis is nearest, how many degrees away the orientation "
                "actually is, and the roll about the beam it implies - then draws that exact "
                "zone. This orientation is five degrees off [011], and the panel says so: at a "
                "fraction of a degree the drawn pattern is what the microscope would show, and "
                "at several degrees it is a neighbouring zone rather than the orientation asked "
                "for, which is a difference nobody should have to infer."
            ),
            operation="tem.simulate_saed",
            request={
                "phase": {"builtin": "fe_bcc"},
                "orientation_source": "bunge",
                "phi1_deg": 30.0,
                "Phi_deg": 50.0,
                "phi2_deg": 0.0,
                "camera_length_mm": 400.0,
            },
        ),
        ExampleScenario(
            id="tem.example.tilt_hcp",
            title="Basal to prism in zirconium",
            panel="tem",
            summary="A 90° move in a hexagonal crystal.",
            teaches=(
                "Basal and prism axes are exactly 90° apart whatever c/a is, so this is beyond "
                "any conventional holder in one step and the planner reports the nearest "
                "approach. The honest route is the waypoint list: tilt to an intermediate axis, "
                "re-index there, and plan the rest from the new orientation — which also resets "
                "the accumulated calibration error rather than compounding it."
            ),
            operation="tem.plan_tilt",
            request={
                "phase": {"builtin": "zr_hcp"},
                "current_zone_axis": [0, 0, 1],
                "target_zone_axis": [1, 0, 0],
                "alpha_limit_deg": 60.0,
                "beta_limit_deg": 60.0,
            },
        ),
    )
)
