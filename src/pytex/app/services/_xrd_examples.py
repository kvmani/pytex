# ruff: noqa: RUF001
"""The powder XRD panel's runnable examples, in the order the panel offers them.

Private part of :mod:`pytex.app.services.xrd`, which imports it.
"""

from __future__ import annotations

from pytex.app.registry import (
    REGISTRY,
    ExampleScenario,
)

REGISTRY.add_examples(
    (
        ExampleScenario(
            id="xrd.example.nickel_doublet",
            title="Nickel standard with a resolved Cu doublet",
            panel="xrd",
            summary="fcc nickel from 40–145° 2θ with narrow pseudo-Voigt peaks.",
            teaches=(
                "The fcc 111/200/220/311 sequence is the indexing anchor; at high angle the "
                "weaker Kα2 partner separates visibly to the right of Kα1."
            ),
            operation="xrd.powder_pattern",
            request={
                "phase": {"builtin": "ni_fcc"},
                "radiation": "cu_ka_doublet",
                "two_theta_min_deg": 40.0,
                "two_theta_max_deg": 145.0,
                "profile": "pseudo_voigt",
                "fwhm_deg": 0.08,
                "pseudo_voigt_eta": 0.35,
                "resolution_deg": 0.01,
            },
        ),
        ExampleScenario(
            id="xrd.example.silicon",
            title="Silicon phase-identification fingerprint",
            panel="xrd",
            summary="Diamond-cubic silicon with Cu Kα and tabulated form factors.",
            teaches=(
                "Diamond glide extinctions remove many geometrically possible lines. The remaining "
                "peak positions and intensity pattern form the familiar silicon fingerprint."
            ),
            operation="xrd.powder_pattern",
            request={
                "phase": {"builtin": "si_diamond"},
                "radiation": "cu_ka",
                "two_theta_min_deg": 20.0,
                "two_theta_max_deg": 120.0,
                "profile": "gaussian",
                "fwhm_deg": 0.12,
            },
        ),
        ExampleScenario(
            id="xrd.example.molybdenum_nickel",
            title="What a shorter wavelength changes",
            panel="xrd",
            summary="The nickel standard under Mo Kα1/Kα2 radiation.",
            teaches=(
                "The crystal is unchanged, but the shorter Mo wavelength moves every family to "
                "lower 2θ and places more reciprocal-lattice points inside a fixed scan window."
            ),
            operation="xrd.powder_pattern",
            request={
                "phase": {"builtin": "ni_fcc"},
                "radiation": "mo_ka_doublet",
                "two_theta_min_deg": 15.0,
                "two_theta_max_deg": 80.0,
                "fwhm_deg": 0.1,
            },
        ),
        ExampleScenario(
            id="xrd.example.background_snip",
            title="What the background is doing",
            panel="xrd",
            summary="A generated nickel scan with a curved low-angle background, clipped by SNIP.",
            teaches=(
                "The background here is not flat — it carries a broad low-angle hump of the "
                "kind an amorphous holder or a fluorescing specimen produces. SNIP follows it "
                "because it assumes only that the background varies more slowly than the peaks; "
                "drop the clipping window towards a peak width and watch it start eating the "
                "peaks instead."
            ),
            operation="xrd.background",
            request={
                "phase": {"builtin": "ni_fcc"},
                "data_source": "demonstration",
                "method": "snip",
                "half_window_deg": 2.0,
                "radiation": "cu_ka",
            },
        ),
        ExampleScenario(
            id="xrd.example.lattice_average_fails",
            title="Averaging a lattice parameter, and why it fails",
            panel="xrd",
            summary=(
                "The naive per-reflection mean on a scan with a known detector zero error."
            ),
            teaches=(
                "The demonstration scan carries a cell dilated by 1.003 and a 0.05\u00b0 "
                "detector zero error, so the answer is known before the calculation starts. "
                "Averaging a lattice parameter over the reflections lands about 3000 "
                "microangstrom low \u2014 8 parts in 10\u2074, when elastic strains of "
                "engineering interest are 1 part in 10\u2074. Nothing about the arithmetic is "
                "wrong: \u0394d/d = \u2212cot\u03b8\u00b7\u0394\u03b8 makes a fixed "
                "angular error a \u03b8-dependent spacing error, and averaging a bias does not "
                "remove it. Now run the companion example."
            ),
            operation="xrd.lattice_parameters",
            request={
                "phase": {"builtin": "ni_fcc"},
                "radiation": "cu_ka_doublet",
                "method": "average",
                "extrapolation": "none",
                "specimen_displacement_mm": 0.0,
            },
        ),
        ExampleScenario(
            id="xrd.example.lattice_cohen_extrapolation",
            title="The same scan, extrapolated to \u03b8 = 90\u00b0",
            panel="xrd",
            summary=(
                "Cohen least squares with the extrapolation function that matches the "
                "aberration."
            ),
            teaches=(
                "Identical data, one changed assumption. A detector zero error is a constant "
                "\u0394(2\u03b8), and since \u0394(sin\u00b2\u03b8) = "
                "sin\u03b8\u00b7cos\u03b8\u00b7\u0394(2\u03b8) = "
                "sin\u00b2\u03b8\u00b7cot\u03b8\u00b7\u0394(2\u03b8), the matching "
                "extrapolation function is cot\u03b8 \u2014 which vanishes at \u03b8 = "
                "90\u00b0, so the fitted cell is the extrapolated one. The determined a now "
                "lands within about 10 microangstrom of the truth, 3 parts in 10\u2076: better "
                "than the average by more than two orders of magnitude.\n\n"
                "In the plot, the scatter of the points about the line is the random error and "
                "the *slope* is the systematic one. Averaging the points would land on their "
                "mean; the answer is the intercept. Try Nelson\u2013Riley and "
                "cos\u00b2\u03b8/sin\u03b8 as well: they are the wrong shape for a zero "
                "error and leave most of it behind, which is the point of choosing the "
                "function to match the aberration."
            ),
            operation="xrd.lattice_parameters",
            request={
                "phase": {"builtin": "ni_fcc"},
                "radiation": "cu_ka_doublet",
                "method": "cohen",
                "extrapolation": "cot_theta",
                "specimen_displacement_mm": 0.0,
            },
        ),
        ExampleScenario(
            id="xrd.example.lattice_hexagonal_le_bail",
            title="A hexagonal cell from the whole pattern",
            panel="xrd",
            summary="Titanium a and c together, by Le Bail decomposition.",
            teaches=(
                "Outside the cubic system a lattice parameter *per reflection* does not exist: "
                "one reflection cannot determine both a and c, so the average method refuses "
                "the phase rather than returning a number. The joint solution is the only kind "
                "available, and hexagonal patterns overlap badly enough that fitting individual "
                "peaks runs out of resolvable lines before the reflection list runs out of "
                "reflections.\n\n"
                "Le Bail decomposition uses every measured point and extracts the reflection "
                "intensities rather than modelling them, so neither texture nor a wrong atomic "
                "basis can bias the cell. Watch c/a, which is the quantity hexagonal work turns "
                "on, and switch the systematic term to 'Neither' to see the goodness of fit "
                "fail loudly rather than quietly."
            ),
            operation="xrd.lattice_parameters",
            request={
                "phase": {"builtin": "ti_hcp"},
                "radiation": "cu_ka_doublet",
                "method": "le_bail",
                "systematic": "zero",
                "specimen_displacement_mm": 0.0,
            },
        ),
        ExampleScenario(
            id="xrd.example.rietveld_zero_and_cell",
            title="A cell and a zero error, told apart",
            panel="xrd",
            summary="Refining a generated scan whose cell and detector zero are both wrong.",
            teaches=(
                "The scan was built with the cell dilated by 1.003 and the detector zero out "
                "by 0.05 degrees, and the refinement recovers both. Turn off 'Refine the "
                "detector zero' and run again: the cell takes a visibly wrong value, because it "
                "is now the only parameter left that can move the peaks.\n\n"
                "Notice that the fit degrades too, rather than the error being absorbed "
                "silently. A zero error displaces every peak by the same angle while a cell "
                "dilation displaces them in proportion to tan(theta), so over a wide scan the "
                "two cannot fully trade places. That is exactly why refining both works — "
                "and why the same experiment over a narrow angular range would be far less "
                "forgiving, with the two parameters nearly indistinguishable and the "
                "uncertainties saying so."
            ),
            operation="xrd.rietveld",
            request={
                "phase": {"builtin": "ni_fcc"},
                "data_source": "demonstration",
                "radiation": "cu_ka",
                "refine_cell": True,
                "refine_zero_shift": True,
                "refine_width": True,
                "background_degree": 8,
            },
        ),
        ExampleScenario(
            id="xrd.example.rietveld_width_wrong",
            title="A good R factor hiding a bad model",
            panel="xrd",
            summary="The same scan with the peak width held at the wrong value.",
            teaches=(
                "Every index degrades, but not equally. What moves furthest are the two that "
                "are sensitive to the *shape* of the misfit rather than its size — R_Bragg "
                "and the Durbin–Watson statistic, which collapses. The difference curve "
                "acquires the derivative shape of the peak, at every reflection, which is why a "
                "refinement is read from that curve and not from one number."
            ),
            operation="xrd.rietveld",
            request={
                "phase": {"builtin": "ni_fcc"},
                "data_source": "demonstration",
                "radiation": "cu_ka",
                "refine_cell": True,
                "refine_zero_shift": True,
                "refine_width": False,
                "starting_fwhm_deg": 0.1,
                "background_degree": 8,
            },
        ),
        ExampleScenario(
            id="xrd.example.size_strain",
            title="Twenty-five nanometres and two parts per thousand",
            panel="xrd",
            summary="LaB6 standard widths calibrate the instrument; the specimen gives up its "
            "size and strain.",
            teaches=(
                "The specimen widths were built from a 25 nm crystallite size and a 0.2% "
                "microstrain, and the analysis returns exactly that — so the method can be "
                "checked rather than trusted. Note the Scherrer column falling steadily with "
                "angle: that fall *is* the strain, expressed as the disagreement between "
                "estimates that assume it away."
            ),
            operation="xrd.size_strain",
            request={"mode": "gaussian", "wavelength_angstrom": 1.5406, "shape_factor": 0.9},
        ),
        ExampleScenario(
            id="xrd.example.zirconium",
            title="Alpha-zirconium hexagonal powder pattern",
            panel="xrd",
            summary="hcp zirconium with Cu Kα over a conventional laboratory range.",
            teaches=(
                "The basal and prismatic families separate because a and c are independent in "
                "the hexagonal metric; labels use canonical four-index Miller–Bravais notation."
            ),
            operation="xrd.powder_pattern",
            request={
                "phase": {"builtin": "zr_hcp"},
                "radiation": "cu_ka_doublet",
                "two_theta_min_deg": 25.0,
                "two_theta_max_deg": 120.0,
                "fwhm_deg": 0.16,
            },
        ),
    )
)
