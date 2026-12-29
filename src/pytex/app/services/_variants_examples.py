"""The variants panel's runnable examples, in the order the panel offers them.

Private part of :mod:`pytex.app.services.variants`, which imports it.
"""

from __future__ import annotations

from pytex.app.registry import (
    REGISTRY,
    ExampleScenario,
)

REGISTRY.add_examples(
    (
        ExampleScenario(
            id="variants.example.stated_ks",
            title="Kurdjumov-Sachs, typed in rather than looked up",
            panel="variants",
            summary="The same relationship stated as two parallelisms and given a name.",
            teaches=(
                "This is the check to run on any relationship you type in. Nothing here selects "
                "Kurdjumov-Sachs from a list: the four index rows are the whole input, and the "
                "24 variants, the four packets of six and the ten intervariant disorientations "
                "come out of them. Because those numbers are published, agreement means the "
                "statement was entered correctly — and a relationship from a paper that gives "
                "the paper's variant count is a relationship you can then trust the rest of the "
                "workbench with."
            ),
            operation="variants.custom_relationship",
            request={
                "phase": {"builtin": "austenite_fcc"},
                "child_phase": {"builtin": "fe_bcc"},
                "or_name": "Kurdjumov-Sachs (stated, not selected)",
                "custom_parent_plane": [1, 1, 1],
                "custom_child_plane": [0, 1, 1],
                "custom_parent_direction": [-1, 0, 1],
                "custom_child_direction": [-1, -1, 1],
                "packet_plane": [1, 1, 1],
                "report": "boundaries",
                "reduce_by_child_symmetry": True,
            },
        ),
        ExampleScenario(
            id="variants.example.stated_pitsch_schrader",
            title="A relationship with no entry in the catalogue",
            panel="variants",
            summary="Pitsch-Schrader stated by hand between beta and alpha zirconium.",
            teaches=(
                "The Pitsch-Schrader relationship — (110)beta parallel to (0001)alpha with "
                "[001]beta parallel to [11-20]alpha — is not one of the constructors PyTex "
                "catalogues, and it does not have to be. Stated here it yields its own variant "
                "count and its own boundary spectrum, reported under the name given rather "
                "than as an anonymous custom entry. It gives six variants where Burgers gives "
                "twelve on the very same phase pair, and the two statements differ only in "
                "which direction is held parallel within the shared plane parallelism — which "
                "is exactly the comparison this tool exists for. Note also what the panel says "
                "about the packets: grouping by the parent (110) family no longer divides six "
                "variants evenly, and rather than quietly reporting a number the result says "
                "the grouping plane is not the family this relationship is built on."
            ),
            operation="variants.custom_relationship",
            request={
                "phase": {"builtin": "zr_bcc_beta"},
                "child_phase": {"builtin": "zr_hcp"},
                "or_name": "Pitsch-Schrader",
                "custom_parent_plane": [1, 1, 0],
                "custom_child_plane": [0, 0, 1],
                "custom_parent_direction": [0, 0, 1],
                "custom_child_direction": [1, 1, 0],
                "packet_plane": [1, 1, 0],
                "report": "variants",
                "reduce_by_child_symmetry": True,
            },
        ),
        ExampleScenario(
            id="variants.example.burgers_wall",
            title="Burgers in zirconium: the parent and all twelve variants",
            panel="variants",
            summary="The canonical case as crystals: twelve pairs, six packets, one camera.",
            teaches=(
                "The whole statement of an orientation relationship, drawn. Each panel holds "
                "the parent beta crystal beside one alpha variant, with the {110} plane and "
                "the close-packed direction drawn across both — so the parallelism is seen "
                "rather than read. The twelve panels fall into six packets of two, one packet "
                "per member of the parent {110} family, and the caption of each panel names "
                "which member it is.\n\n"
                "Every variant is the same 45.29 degree disorientation; what differs between "
                "them is the axis and which family member is carried into parallelism. Turn "
                "any panel and all twelve turn with it, which is what makes the comparison "
                "between them a comparison rather than twelve separate impressions."
            ),
            operation="variants.contact_sheet",
            request={
                "phase": {"builtin": "zr_bcc_beta"},
                "child_phase": {"builtin": "zr_hcp"},
                "relationship": "burgers",
                "repeats": 1,
                "placement": "side_by_side",
                "packet_plane": [1, 1, 0],
            },
        ),
        ExampleScenario(
            id="variants.example.ks_packets",
            title="The 24 variants, and the 4 packets they fall into",
            panel="variants",
            summary="Kurdjumov-Sachs {100} poles of austenite-to-ferrite, coloured by packet.",
            teaches=(
                "Twenty-four variants put seventy-two poles on the figure, and they are not "
                "scattered: colouring by packet shows four groups of six, one per member of the "
                "parent {111} family. That grouping is what a lath martensite micrograph shows "
                "as a block, and it is why one parent grain gives twenty-four orientations but "
                "only four apparent plate directions."
            ),
            operation="variants.pole_figure",
            request={
                "phase": {"builtin": "austenite_fcc"},
                "child_phase": {"builtin": "fe_bcc"},
                "relationship": "kurdjumov_sachs",
                "pole": [1, 0, 0],
                "packet_plane": [1, 1, 1],
            },
        ),
        ExampleScenario(
            id="variants.example.nw_twelve",
            title="Nishiyama-Wassermann: half as many variants",
            panel="variants",
            summary="The same figure under the 12-variant relationship, for comparison.",
            teaches=(
                "Run this straight after the Kurdjumov-Sachs figure. The same parent, the same "
                "poles plotted, half the variants — and the packets still number four, because "
                "packets are counted by the parent {111} family, which has four members "
                "whatever relationship sits on it. Nishiyama-Wassermann simply puts three "
                "variants in each rather than six."
            ),
            operation="variants.pole_figure",
            request={
                "phase": {"builtin": "austenite_fcc"},
                "child_phase": {"builtin": "fe_bcc"},
                "relationship": "nishiyama_wassermann",
                "pole": [1, 0, 0],
                "packet_plane": [1, 1, 1],
            },
        ),
        ExampleScenario(
            id="variants.example.bain_three",
            title="Bain: three variants and nothing to choose between",
            panel="variants",
            summary="The pure-strain path, whose three variants are the cube axes themselves.",
            teaches=(
                "The Bain path has no shear and only three variants, and its {100} poles land "
                "on the parent's own cube poles. That is why Bain is the reference the "
                "shear-carrying relationships are read against: it shows what the lattice "
                "correspondence alone requires, before any rotation is added to make a plane "
                "and a direction match."
            ),
            operation="variants.pole_figure",
            request={
                "phase": {"builtin": "austenite_fcc"},
                "child_phase": {"builtin": "fe_bcc"},
                "relationship": "bain",
                "pole": [1, 0, 0],
                "packet_plane": [1, 1, 1],
            },
        ),
        ExampleScenario(
            id="variants.example.burgers_poles",
            title="Burgers: six packets of two in zirconium",
            panel="variants",
            summary="The bcc-to-hcp path, with the basal pole of every variant plotted.",
            teaches=(
                "Burgers is grouped on the parent {110} family, which has six members, so the "
                "twelve variants fall into six packets of two rather than four of six. Plotting "
                "the child (0001) shows it directly: each packet contributes one basal pole "
                "position, because both of its variants share the parent plane the basal plane "
                "lies on."
            ),
            operation="variants.pole_figure",
            request={
                "phase": {"builtin": "zr_bcc_beta"},
                "child_phase": {"builtin": "zr_hcp"},
                "relationship": "burgers",
                "pole": [0, 0, 1],
                "packet_plane": [1, 1, 0],
            },
        ),
        ExampleScenario(
            id="variants.example.or_from_grains_ks",
            title="Two grains in, Kurdjumov-Sachs out",
            panel="variants",
            summary="An austenite and a ferrite orientation, and the relationship between them.",
            teaches=(
                "This is the everyday EBSD question run end to end. The two Euler triples are an "
                "exact Kurdjumov-Sachs pair, so pressing the button without touching anything "
                "recovers a known answer rather than producing an unverifiable number: "
                "Kurdjumov-Sachs at zero, Greninger-Troiano 2.40 degrees behind it and "
                "Nishiyama-Wassermann 5.26 degrees behind that. Those spacings are the "
                "literature's, and seeing the whole ladder is what makes the naming a judgement "
                "rather than an assertion."
            ),
            operation="variants.or_from_grains",
            request={
                "phase": {"builtin": "austenite_fcc"},
                "child_phase": {"builtin": "fe_bcc"},
                "euler_convention": "bunge",
                "parent_angle1": 30.0,
                "parent_angle2": 40.0,
                "parent_angle3": 10.0,
                "child_angle1": 45.2774,
                "child_angle2": 34.9979,
                "child_angle3": 316.2482,
                "max_index": 3,
            },
        ),
        ExampleScenario(
            id="variants.example.or_from_grains_gt_cost",
            title="What the tidy statement costs",
            panel="variants",
            summary=(
                "A Greninger-Troiano pair written with low indices, and the price of doing so."
            ),
            teaches=(
                "Run this after the Kurdjumov-Sachs example. The pair is exact "
                "Greninger-Troiano and the panel names it correctly at zero — but the integer "
                "statement, held to index two, comes out as the *Kurdjumov-Sachs* one, because "
                "Greninger-Troiano has no low-index direction pair. The cost of writing it that "
                "way is 2.40 degrees, exactly the separation between the two relationships, and "
                "it is reported beside the statement. Raise the index bound and watch the cost "
                "fall as the indices get untidier: that trade is the user's to make, so it is "
                "shown rather than decided."
            ),
            operation="variants.or_from_grains",
            request={
                "phase": {"builtin": "austenite_fcc"},
                "child_phase": {"builtin": "fe_bcc"},
                "euler_convention": "bunge",
                "parent_angle1": 30.0,
                "parent_angle2": 40.0,
                "parent_angle3": 10.0,
                "child_angle1": 126.5536,
                "child_angle2": 73.6774,
                "child_angle3": 352.9432,
                "max_index": 2,
            },
        ),
        ExampleScenario(
            id="variants.example.measured_composite_gt",
            title="What 2.4 degrees looks like",
            panel="variants",
            summary=(
                "An exact Greninger-Troiano pair, with the child the tidy statement would "
                "have drawn beside it."
            ),
            teaches=(
                "Run this after the tidy-statement example, which reports the cost of the "
                "idealization as 2.40 degrees. Here that number is a crystal: the grey child "
                "is where the integer statement would put it, and the orange one is where "
                "the measurement does. Turn the view and the two stay 2.40 degrees apart. "
                "The overlays are drawn on both sides for the same reason — the gap between "
                "a parent object and its child partner is the clause deviation, so the "
                "picture is honest about being approximate rather than showing a "
                "parallelism the measurement does not have."
            ),
            operation="variants.measured_composite",
            request={
                "phase": {"builtin": "austenite_fcc"},
                "child_phase": {"builtin": "fe_bcc"},
                "euler_convention": "bunge",
                "parent_angle1": 30.0,
                "parent_angle2": 40.0,
                "parent_angle3": 10.0,
                "child_angle1": 126.5536,
                "child_angle2": 73.6774,
                "child_angle3": 352.9432,
                "max_index": 2,
                "show_idealized": True,
            },
        ),
        ExampleScenario(
            id="variants.example.composite_variant_one",
            title="One plane through two lattices",
            panel="variants",
            summary="Austenite and ferrite in the Kurdjumov-Sachs relationship, variant 1.",
            teaches=(
                "The parallelism statement stops being a line of notation here. The parent and "
                "the product are drawn in one frame, and the plane the relationship holds "
                "parallel is a single translucent sheet cutting through both lattices with the "
                "shared direction as an arrow lying in it. Rotate it until you are looking down "
                "that arrow: the two structures are edge-on to the same plane, which is what "
                "(111) austenite parallel to (011) ferrite actually means."
            ),
            operation="variants.composite_scene",
            request={
                "phase": {"builtin": "austenite_fcc"},
                "child_phase": {"builtin": "fe_bcc"},
                "relationship": "kurdjumov_sachs",
                "variant": 1,
                "repeats": 1,
                "placement": "interpenetrating",
            },
        ),
        ExampleScenario(
            id="variants.example.composite_variant_seventeen",
            title="The same relationship, a different variant",
            panel="variants",
            summary="Variant 17 of the same Kurdjumov-Sachs pair, for comparison with variant 1.",
            teaches=(
                "Run this straight after variant 1. The relationship has not changed and the "
                "two crystals are the same, but the product sits somewhere else entirely -- and "
                "the overlay is labelled with a different parent plane. That is the point: a "
                "variant is not a redrawing of the same picture, it is a different member of "
                "the parent family being carried into parallelism, and the label has to move "
                "with it. Drawing variant 1's indices here would give a figure that looks right "
                "and is wrong."
            ),
            operation="variants.composite_scene",
            request={
                "phase": {"builtin": "austenite_fcc"},
                "child_phase": {"builtin": "fe_bcc"},
                "relationship": "kurdjumov_sachs",
                "variant": 17,
                "repeats": 1,
                "placement": "interpenetrating",
            },
        ),
        ExampleScenario(
            id="variants.example.contact_sheet_ks",
            title="All 24 variants, and the 4 packets in the table",
            panel="variants",
            summary="The Kurdjumov-Sachs contact sheet: one placement per variant.",
            teaches=(
                "Twenty-four rows, four values in the parallel-plane column, six rows each. "
                "That is the packet structure of lath martensite as a table rather than as a "
                "claim, and it comes out of the variants themselves: each carries exactly one "
                "member of the parent {111} family into parallelism, and there are four "
                "members. Compare the same run under Burgers, where the parent {110} family "
                "has six members and the twelve variants fall into six packets of two."
            ),
            operation="variants.contact_sheet",
            request={
                "phase": {"builtin": "austenite_fcc"},
                "child_phase": {"builtin": "fe_bcc"},
                "relationship": "kurdjumov_sachs",
                "repeats": 1,
                "placement": "interpenetrating",
                "packet_plane": [1, 1, 1],
            },
        ),
        ExampleScenario(
            id="variants.example.ks_spectrum",
            title="The boundaries 24 variants can make with each other",
            panel="variants",
            summary="The Kurdjumov-Sachs intervariant disorientation spectrum.",
            teaches=(
                "The 276 variant pairs do not spread over the angle range: they collapse onto a "
                "handful of discrete disorientations. That discreteness is the test — a "
                "measured misorientation histogram from prior-austenite grains should show "
                "peaks here and nowhere else, and a peak somewhere else is a boundary between "
                "two different parent grains."
            ),
            operation="variants.intervariant_misorientations",
            request={
                "phase": {"builtin": "austenite_fcc"},
                "child_phase": {"builtin": "fe_bcc"},
                "relationship": "kurdjumov_sachs",
                "packet_plane": [1, 1, 1],
                "merge_equal_angles": True,
            },
        ),
        ExampleScenario(
            id="variants.example.ks_pairs",
            title="Which pairs are the low-angle ones",
            panel="variants",
            summary="Every Kurdjumov-Sachs variant pair, sorted by disorientation.",
            teaches=(
                "Sorted by angle, the top of the table is almost entirely same-packet pairs: "
                "variants sharing a parent {111} differ by small rotations about it, and those "
                "are the sub-block boundaries within a packet. Scroll down and the same-packet "
                "column turns to 'no' — those are the block boundaries a micrograph shows as "
                "sharp lines."
            ),
            operation="variants.intervariant_misorientations",
            request={
                "phase": {"builtin": "austenite_fcc"},
                "child_phase": {"builtin": "fe_bcc"},
                "relationship": "kurdjumov_sachs",
                "packet_plane": [1, 1, 1],
                "merge_equal_angles": False,
            },
        ),
    )
)
