"""The HRTEM panel's runnable examples, in the order the panel offers them.

Private part of :mod:`pytex.app.services.tem_hrem`, which imports it.
"""

from __future__ import annotations

from pytex.app.registry import (
    REGISTRY,
    ExampleScenario,
)

REGISTRY.add_examples(
    (
        ExampleScenario(
            id="hrem.example.si_dumbbell",
            title="Silicon [110] atomic dumbbells",
            panel="tem_hrem",
            summary=(
                "Diamond-cubic silicon oriented along the [110] zone axis under "
                "double-corrected electron optics."
            ),
            teaches=(
                "Notice the resolved silicon atomic column dumbbells separated by 1.36 Å "
                "along the [110] projection. Spherical and chromatic aberration correction "
                "extends the passband well beyond the Scherzer boundary, transferring high "
                "spatial frequencies without contrast reversals."
            ),
            operation="tem.simulate_hrem",
            request={
                "phase": {"builtin": "si_diamond"},
                "sample_type": "crystalline",
                "zone_axis": [1, 1, 0],
                "supercell_xy": 2,
                "beam_energy_kev": 200.0,
                "mode": "double_corrected",
                "defocus_angstrom": -30.0,
                "cs_um": 0.0,
                "sampling_angstrom": 0.2,
            },
        ),
        ExampleScenario(
            id="hrem.example.graphene_vacancy",
            title="Carbon vacancy in negative Cs imaging mode",
            panel="tem_hrem",
            summary=(
                "Diamond cubic carbon lattice containing an atomic vacancy imaged under "
                "Negative Cs Imaging (NCSI) optics."
            ),
            teaches=(
                "Notice that negative spherical aberration combined with a small overfocus "
                "produces bright atom contrast on a dark background. The missing atom column "
                "produces a sharp intensity drop with minimal Fresnel fringing around the "
                "defect core."
            ),
            operation="tem.simulate_hrem",
            request={
                "phase": {"builtin": "diamond"},
                "sample_type": "vacancy",
                "zone_axis": [0, 0, 1],
                "supercell_xy": 2,
                "beam_energy_kev": 200.0,
                "mode": "ncsi",
                "defocus_angstrom": 50.0,
                "cs_um": -15.0,
                "sampling_angstrom": 0.2,
            },
        ),
        ExampleScenario(
            id="hrem.example.amorphous_thon_rings",
            title="Amorphous carbon foil and Thon rings",
            panel="tem_hrem",
            summary=(
                "Amorphous carbon thin foil demonstrating Thon-ring formation in the "
                "fast Fourier transform power spectrum."
            ),
            teaches=(
                "Notice the concentric dark rings of zero contrast in the 2D power spectrum. "
                "These Thon rings correspond directly to the zero crossings of the objective lens "
                "contrast transfer function, providing a direct experimental method to calibrate "
                "defocus, astigmatism, and coherence damping."
            ),
            operation="tem.simulate_hrem",
            request={
                "phase": {"builtin": "diamond"},
                "sample_type": "amorphous",
                "zone_axis": [0, 0, 1],
                "supercell_xy": 2,
                "beam_energy_kev": 300.0,
                "mode": "uncorrected",
                "defocus_angstrom": -600.0,
                "cs_um": 1000.0,
                "sampling_angstrom": 0.25,
            },
        ),
        ExampleScenario(
            id="hrem.example.si_focal_series",
            title="Through-focus series of silicon [110]",
            panel="tem_hrem",
            summary=(
                "A Cs-corrected 300 kV focal series of a 40 Å silicon [110] slab, nine images "
                "from one multislice run."
            ),
            teaches=(
                "Notice that the dumbbells change from dark to bright and back as the defocus "
                "passes through zero, and that the contrast curve has its minimum close to "
                "Gaussian focus. Every image comes from the same exit wave: defocusing the lens "
                "is the same as letting the exit wave propagate through vacuum, which is why a "
                "focal series costs one multislice run and why an experimental focal series can "
                "be inverted to recover the exit wave."
            ),
            operation="tem.hrtem_series",
            request={
                "phase": {"builtin": "si_diamond"},
                "sample_type": "crystalline",
                "zone_axis": [1, 1, 0],
                "supercell_xy": 2,
                "thickness_angstrom": 40.0,
                "beam_energy_kev": 300.0,
                "mode": "cs_corrected",
                "cs_um": 5.0,
                "sampling_angstrom": 0.1,
                "defocus_start_angstrom": -200.0,
                "defocus_stop_angstrom": 200.0,
                "defocus_step_angstrom": 50.0,
                "thickness_steps": 1,
            },
        ),
        ExampleScenario(
            id="hrem.example.si_defocus_thickness_map",
            title="Defocus-thickness tableau of silicon [110]",
            panel="tem_hrem",
            summary=(
                "Four thicknesses up to 160 Å by five defoci, with the beam intensities against "
                "thickness, for a Cs-corrected 200 kV lens."
            ),
            teaches=(
                "Notice that image contrast depends on thickness as strongly as on focus: down a "
                "column of the tableau the dumbbells fade and reverse as the transmitted beam "
                "hands its intensity to the diffracted beams and takes it back (the beam plot). "
                "This dynamical exchange is why a single HRTEM image cannot be read as a "
                "projection of the atoms, and why experimental images are matched against a "
                "tableau like this one."
            ),
            operation="tem.hrtem_series",
            request={
                "phase": {"builtin": "si_diamond"},
                "sample_type": "crystalline",
                "zone_axis": [1, 1, 0],
                "supercell_xy": 1,
                "thickness_angstrom": 160.0,
                "beam_energy_kev": 200.0,
                "mode": "cs_corrected",
                "cs_um": 10.0,
                "sampling_angstrom": 0.1,
                "slice_thickness_angstrom": 1.92,
                "defocus_start_angstrom": -100.0,
                "defocus_stop_angstrom": 100.0,
                "defocus_step_angstrom": 50.0,
                "thickness_steps": 4,
            },
        ),
        ExampleScenario(
            id="hrem.example.si_mistilt",
            title="A crystal tilted 10 mrad off its zone axis",
            panel="tem_hrem",
            summary=(
                "Silicon [110], 80 Å thick, with the beam tilted 10 mrad from the zone axis "
                "towards the dumbbell axis."
            ),
            teaches=(
                "Notice that the dumbbells smear and lose their symmetry although the lens is "
                "unchanged. The tilted beam runs along the columns only near the entrance "
                "surface and drifts off them with depth, so the exit wave records each column "
                "sheared by a distance proportional to the thickness. A few mrad of mistilt is "
                "the most common reason a thick-specimen image refuses to match a simulation "
                "made exactly on the zone axis."
            ),
            operation="tem.simulate_hrem",
            request={
                "phase": {"builtin": "si_diamond"},
                "sample_type": "crystalline",
                "zone_axis": [1, 1, 0],
                "supercell_xy": 2,
                "thickness_angstrom": 80.0,
                "beam_energy_kev": 300.0,
                "mode": "cs_corrected",
                "defocus_angstrom": -40.0,
                "cs_um": 5.0,
                "sampling_angstrom": 0.1,
                "tilt_x_mrad": 10.0,
            },
        ),
        ExampleScenario(
            id="hrem.example.ctf_double_corrected",
            title="Double-corrected 300 kV objective lens transfer",
            panel="tem_hrem",
            summary=(
                "Contrast Transfer Function and partial coherence damping envelopes for a "
                "double-corrected 300 kV microscope."
            ),
            teaches=(
                "Notice that reducing both spherical aberration Cs and focal spread extends "
                "the transfer function envelope past 1.5 reciprocal angstroms. The information "
                "limit surpasses the classical Scherzer point resolution, enabling true "
                "sub-angstrom phase-contrast imaging."
            ),
            operation="tem.ctf_calculator",
            request={
                "beam_energy_kev": 300.0,
                "mode": "double_corrected",
                "defocus_angstrom": -20.0,
                "cs_um": 0.0,
                "focal_spread_angstrom": 5.0,
                "convergence_semiangle_mrad": 0.1,
                "aperture_cutoff_mrad": 35.0,
            },
        ),
        ExampleScenario(
            id="hrem.example.ctf_residual_astigmatism",
            title="Residual two-fold astigmatism after correction",
            panel="tem_hrem",
            summary=(
                "A corrected 300 kV lens carrying 20 Å of residual two-fold astigmatism, "
                "showing how phase transfer then depends on direction."
            ),
            teaches=(
                "Notice that the transfer curve is now one cut through a lens that transfers "
                "differently in different directions, and that the shaded band spans every "
                "azimuth. Two-fold astigmatism enters the wave aberration as a cosine of twice "
                "the azimuth, so along its own axis it acts as a defocus offset of +C₁₂ and "
                "across it as −C₁₂: the point resolution splits between two orthogonal "
                "directions 90° apart. This is why correcting Cs alone does not settle the "
                "resolution of a corrected instrument — once the round terms are tuned out, the "
                "residual non-round terms are what remains, and the anisotropy is the quantity "
                "worth minimising."
            ),
            operation="tem.ctf_calculator",
            request={
                "beam_energy_kev": 300.0,
                "mode": "double_corrected",
                "defocus_angstrom": -50.0,
                "cs_um": 1.0,
                "astigmatism_angstrom": 20.0,
                "astigmatism_angle_deg": 30.0,
                "focal_spread_angstrom": 8.0,
                "convergence_semiangle_mrad": 0.1,
                "aperture_cutoff_mrad": 0.0,
                "max_q_inv_angstrom": 2.5,
                "azimuth_deg": 30.0,
            },
        ),
    )
)
