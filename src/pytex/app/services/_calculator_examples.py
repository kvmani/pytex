"""The calculator panel's runnable examples, in the order the panel offers them.

Private part of :mod:`pytex.app.services.calculator`, which imports it.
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
            id="calc.example.fcc_powder",
            title="Why an fcc powder pattern starts at {111}",
            panel="calculator",
            summary="The reflection families of austenite, sorted by spacing.",
            teaches=(
                "The first four allowed families are 111, 200, 220 and 311 — the mixed-parity "
                "families such as 100 and 110 are absent because the F centring cancels them "
                "exactly. The multiplicity column, 8/6/12/24, is what makes 311 a strong peak "
                "despite its small spacing."
            ),
            operation="calc.d_spacings",
            request={
                "phase": {"builtin": "austenite_fcc"},
                "max_index": 4,
                "min_d_angstrom": 0.8,
            },
        ),
        ExampleScenario(
            id="calc.example.bcc_vs_fcc",
            title="Ferrite: the other centring condition",
            panel="calculator",
            summary="The reflection families of bcc iron, for comparison with austenite.",
            teaches=(
                "Body centring keeps h+k+l even, so the sequence is 110, 200, 211, 220 — a "
                "different fingerprint from the fcc one. Comparing the two tables is how a bcc "
                "pattern is told from an fcc pattern without indexing a single spot."
            ),
            operation="calc.d_spacings",
            request={"phase": {"builtin": "fe_bcc"}, "max_index": 4, "min_d_angstrom": 0.8},
        ),
        ExampleScenario(
            id="calc.example.hcp_angles",
            title="Basal, prism and pyramidal planes in zirconium",
            panel="calculator",
            summary="Angles among the three plane families that carry hcp slip.",
            teaches=(
                "The basal plane is exactly perpendicular to every prism plane whatever c/a is, "
                "but the pyramidal angle is not fixed by symmetry — it depends on c/a, which is "
                "why the same table for magnesium or titanium gives a different number."
            ),
            operation="calc.plane_angles",
            request={
                "phase": {"builtin": "zr_hcp"},
                "planes": [[0, 0, 1], [1, 0, 0], [1, 0, 1]],
            },
        ),
        ExampleScenario(
            id="calc.example.basal_slip_indices",
            title="Why the hcp slip direction is written [2-1-10] and not [100]",
            panel="calculator",
            summary="The close-packed basal direction of titanium, in both notations.",
            teaches=(
                "The three close-packed basal directions are crystallographically identical, but "
                "in three-index form they read [100], [010] and [-1-10], which share no visible "
                "relationship. Converted, they are [2-1-10], [-12-10] and [-1-120]: permutations "
                "of one another, and obviously one family. That is the whole reason the "
                "four-index notation exists, and why the hcp slip system is quoted as "
                "(0001)<11-20>. Reversed senses are listed here, so the six members are the "
                "permutations of the first three indices and their reverses. Note also that a "
                "direction converts by a change of basis, not by inserting an index: the "
                "plane (100) becomes (1 0 -1 0) while the direction [100] becomes [2 -1 -1 0]."
            ),
            operation="calc.hexagonal_indices",
            request={
                "phase": {"builtin": "ti_hcp"},
                "kind": "direction",
                "input_notation": "three",
                "three_index": [1, 0, 0],
                "four_index": [1, 1, -2, 0],
                "antipodal": False,
            },
        ),
        ExampleScenario(
            id="calc.example.nacl_family",
            title="Why {100} has three members, not forty-eight",
            panel="calculator",
            summary="The symmetry family of the cube plane in halite.",
            teaches=(
                "The point group m-3m has 48 operations but the family has 3 members, because "
                "16 of those operations map (100) onto itself or onto its opposite. That ratio "
                "— not the group order — is what sets the weight of the corresponding peak."
            ),
            operation="calc.symmetry_family",
            request={"phase": {"builtin": "nacl"}, "family": "plane", "indices": [1, 0, 0]},
        ),
        ExampleScenario(
            id="calc.example.ks_variants",
            title="Why one austenite grain gives 24 martensite orientations",
            panel="calculator",
            summary="The Kurdjumov-Sachs relationship between austenite and ferrite.",
            teaches=(
                "K-S asserts (111)γ ∥ (011)α and ⟨110⟩γ ∥ ⟨111⟩α, and the misorientation that "
                "satisfies both is 42.85° about ⟨0.968 0.178 0.178⟩. The 24 rows are the reason "
                "a prior-austenite grain shows a patchwork rather than one orientation in an "
                "EBSD map."
            ),
            operation="calc.orientation_relationship",
            request={
                "phase": {"builtin": "austenite_fcc"},
                "child_phase": {"builtin": "fe_bcc"},
                "relationship": "kurdjumov_sachs",
            },
        ),
        ExampleScenario(
            id="calc.example.burgers",
            title="The Burgers path into hexagonal zirconium",
            panel="calculator",
            summary="The bcc-to-hcp relationship that governs zirconium and titanium.",
            teaches=(
                "{110}β ∥ {0001}α with ⟨111⟩β ∥ ⟨11-20⟩α gives 12 variants rather than 24, "
                "because the hexagonal child has lower symmetry to absorb. This is the same "
                "machinery as the steel example, applied across a change of crystal system."
            ),
            operation="calc.orientation_relationship",
            request={
                "phase": {"builtin": "zr_bcc_beta"},
                "child_phase": {"builtin": "zr_hcp"},
                "relationship": "burgers",
            },
        ),
    )
)
