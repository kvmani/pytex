"""Practice patterns and the SAED simulator.

Registers ``tem.gallery_pattern`` and ``tem.simulate_saed``. Private part of
:mod:`pytex.app.services.tem`, which imports it.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from pytex.app.errors import InvalidInputError
from pytex.app.phases import phase_from_request
from pytex.app.registry import (
    REGISTRY,
    BooleanParameter,
    ChoiceParameter,
    DocumentationLink,
    IndicesParameter,
    IntegerParameter,
    NumberParameter,
)
from pytex.app.results import AppResult, Column, ResultTable
from pytex.app.services._tem_geometry import _primitive_directions
from pytex.app.services._tem_inputs import _CITATION_EDINGTON, _CITATION_HIRSCH, _CITATION_WILLIAMS
from pytex.app.services.calculator import (
    direction_label,
    phase_parameter,
    plane_label,
)
from pytex.app.tem_gallery import GALLERY, gallery_entry, gallery_options
from pytex.core.notation import format_direction_indices


@REGISTRY.operation(
    "tem.gallery_pattern",
    title="Open a practice pattern",
    summary="A simulated SAED plate with a known answer, ready to pick and index.",
    help_text=(
        "Loads one of three simulated diffraction patterns onto the picking canvas, so the whole "
        "indexing workflow can be run without a micrograph — and, because the pattern was built "
        "from a known zone axis, checked afterwards against the answer.\n\n"
        "**These are calculations, not pictures.** Every spot sits exactly where the lattice, the "
        "zone axis and the camera constant put it: radial position is the camera constant divided "
        "by the d-spacing, which is the one identity a real pattern is calibrated by. Relative "
        "brightness is kinematic and therefore indicative; double diffraction is not modelled, so "
        "a reflection that a real plate shows through double diffraction is absent here.\n\n"
        "**The realism is deliberate.** The beam is not always at the centre of the frame, the "
        "pattern is rolled about the beam so it does not line up with the detector axes, and each "
        "spot carries a small centroiding scatter. A workflow that only works on an idealised "
        "pattern has not been tested.\n\n"
        "**The calibration is computed, not typed.** The camera constant is the camera length "
        "times the relativistic electron wavelength at the stated accelerating voltage — change "
        "either and the pattern rescales, which is exactly what happens at the microscope."
    ),
    parameters=(
        ChoiceParameter(
            name="pattern",
            label="Practice pattern",
            help_text="Which of the gallery plates to open.",
            options=gallery_options(),
            default=GALLERY[0].identifier,
        ),
        NumberParameter(
            name="camera_length_mm",
            label="Camera length",
            help_text=(
                "The projected camera length L. With the accelerating voltage it fixes the camera "
                "constant L·λ, and therefore how much of reciprocal space fits on the plate: a "
                "longer camera spreads the pattern out and loses the outer reflections."
            ),
            units="mm",
            default=400.0,
            minimum=50.0,
            maximum=4000.0,
            group="Instrument",
            symbol="camera_length",
        ),
        NumberParameter(
            name="beam_energy_kev",
            label="Accelerating voltage",
            help_text=(
                "Sets the relativistic electron wavelength. A higher voltage shortens λ and so "
                "shrinks the pattern at fixed camera length."
            ),
            units="kV",
            default=200.0,
            minimum=20.0,
            maximum=1000.0,
            group="Instrument",
        ),
        NumberParameter(
            name="extra_rotation_deg",
            label="Extra roll about the beam",
            help_text=(
                "Added to the entry's own roll. Turn it to get a fresh exercise from the same "
                "pattern: the indexed answer must not change, because one pattern cannot fix the "
                "rotation about the beam in the first place."
            ),
            units="°",
            default=0.0,
            group="Instrument",
            field_width="short",
        ),
        BooleanParameter(
            name="realistic_scatter",
            label="Include centroiding scatter",
            help_text=(
                "Displace each spot by a fraction of a pixel, as a measurement of a real plate "
                "would be. Switch it off for an exactly constructed pattern, where indexing "
                "residuals fall to machine precision and stop being informative."
            ),
            default=True,
            advanced=True,
        ),
    ),
    returns="One row per simulated spot; the pattern, the answer and the calibration under `data`.",
    panel="tem",
    citations=(_CITATION_WILLIAMS, _CITATION_HIRSCH),
    tags=("TEM", "SAED", "gallery", "practice", "simulation", "pattern", "teaching"),
)
def _gallery_pattern(request: dict[str, Any]) -> dict[str, Any]:
    from pytex.core.lattice import ZoneAxis
    from pytex.diffraction.kinematic import electron_wavelength_angstrom
    from pytex.tem.synthetic import DetectorRaster, synthesize_saed_image

    entry = gallery_entry(str(request["pattern"]))
    spec = entry.phase_spec()
    phase = spec.to_phase()
    camera_length = float(request["camera_length_mm"])
    beam_energy = float(request["beam_energy_kev"])
    camera_constant = float(camera_length * electron_wavelength_angstrom(beam_energy))
    roll = float(entry.in_plane_rotation_deg) + float(request["extra_rotation_deg"])
    image = synthesize_saed_image(
        phase,
        ZoneAxis(indices=np.asarray(entry.zone_axis, dtype=int), phase=phase),
        camera_constant_mm_angstrom=camera_constant,
        raster=DetectorRaster(
            width_px=entry.width_px,
            height_px=entry.height_px,
            pixel_size_mm=entry.pixel_size_mm,
            centre_px=entry.centre_px,
        ),
        in_plane_rotation_deg=roll,
        position_jitter_px=entry.jitter_px if request["realistic_scatter"] else 0.0,
        rng_seed=entry.rng_seed,
    )
    if not image.spots:
        raise InvalidInputError(
            "No reflection of this zone falls on the detector at that camera length.",
            field="camera_length_mm",
            hint=(
                f"At {camera_length:g} mm the innermost reflection is already off the plate. "
                "Shorten the camera length until the pattern fits."
            ),
        )

    zone_text = direction_label(tuple(entry.zone_axis), spec=spec)
    rows = [
        {
            "spot": index + 1,
            "hkl": plane_label(tuple(int(value) for value in spot.miller_indices), spec=spec),
            "d": float(spot.d_spacing_angstrom),
            "g": float(spot.g_inv_angstrom),
            "intensity": float(spot.relative_intensity),
            "x": float(spot.position_px[0]),
            "y": float(spot.position_px[1]),
        }
        for index, spot in enumerate(image.spots)
    ]

    payload = image.to_json()
    # The browser draws from the same numbers the table shows, and labels a
    # hexagonal reflection in four indices as the literature does; the library
    # deals only in the three-index basis it computes with.
    for spot_payload, row in zip(payload["spots"], rows, strict=True):
        spot_payload["label"] = row["hkl"]

    suggested = image.independent_seed_spots(6)
    targets = [
        {
            **target.to_json(),
            "label": direction_label(tuple(target.indices), spec=spec),
        }
        for target in entry.targets
    ]

    result = AppResult(
        title=f"{entry.title}",
        summary=(
            f"A simulated {spec.name} pattern with the beam along {zone_text}, recorded at "
            f"{beam_energy:g} kV with a {camera_length:g} mm camera length — a camera constant of "
            f"{camera_constant:.4f} mm·Å. {len(rows)} reflections fall on the "
            f"{entry.width_px}×{entry.height_px} detector. Click the transmitted beam, then the "
            "spots, and index it; the answer is known, so the panel can tell you whether you got "
            "it right."
        ),
        table=ResultTable(
            columns=(
                Column("spot", "Spot", numeric=True),
                Column("hkl", "Index"),
                Column("d", "d", units="Å", numeric=True, digits=4),
                Column("g", "|g|", units="Å⁻¹", numeric=True, digits=4),
                Column(
                    "intensity",
                    "Relative intensity",
                    numeric=True,
                    digits=3,
                    help_text=(
                        "Kinematic, normalized to the strongest spot. Indicative rather than "
                        "quantitative — a real plate redistributes intensity dynamically."
                    ),
                ),
                Column("x", "x", units="px", numeric=True, digits=1),
                Column("y", "y", units="px", numeric=True, digits=1),
            ),
            rows=tuple(rows),
            caption=f"Simulated reflections of {spec.name} down {zone_text}.",
        ),
        data={
            "entry": {
                "id": entry.identifier,
                "title": entry.title,
                "summary": entry.summary,
                "teaches": entry.teaches,
                "phase_key": entry.phase_key,
            },
            "pattern": payload,
            "zone_axis_label": zone_text,
            "phase_name": spec.name,
            # Everything the solver needs, so a user never has to transcribe a
            # calibration from this panel into the one beside it.
            "calibration": {
                "units": "px",
                "camera_constant_mm_angstrom": camera_constant,
                "pixel_size_mm": float(entry.pixel_size_mm),
                # A catalogue *reference*, not an expanded description. The phase
                # picker treats a full description as a user-edited phase and
                # renames it "(edited)", which is both untrue and alarming on a
                # pattern the user has not touched.
                "phase": {"builtin": entry.phase_key},
            },
            "suggested_picks": {
                "centre": [float(value) for value in image.centre_px],
                "spots": [
                    {"x": float(spot.position_px[0]), "y": float(spot.position_px[1])}
                    for spot in suggested
                ],
            },
            "targets": targets,
            "describe": image.describe(),
        },
        inputs={
            "pattern": entry.identifier,
            "camera_length_mm": camera_length,
            "beam_energy_kev": beam_energy,
            "extra_rotation_deg": float(request["extra_rotation_deg"]),
            "realistic_scatter": bool(request["realistic_scatter"]),
        },
        notes=(
            "Spot positions are exact for this lattice, zone axis and camera constant. Relative "
            "intensities are kinematic, and double diffraction is not modelled — so a forbidden "
            "reflection that a real plate shows will be missing here.",
        ),
        citations=(_CITATION_WILLIAMS, _CITATION_HIRSCH),
    )
    return result.to_json()


_SIMULATION_LIMITS = (
    "Spot positions are exact for this lattice, zone axis and camera constant; relative "
    "intensities are kinematic and therefore indicative.",
    "Double diffraction is not modelled, so a forbidden reflection that a real plate shows "
    "through multiple scattering is absent here.",
    "The pattern is the exact zone-axis section: excitation error is not weighted, so a "
    "reflection is either in the zone or not drawn, where a real plate tilted off axis shows "
    "the near-zone reflections fading rather than vanishing.",
)


#: The second limit above, restated for a pattern that *does* include double
#: diffraction. Stating "double diffraction is not modelled" on such a pattern
#: would be false, and a stale limit is worse than no limit: a reader who checks
#: one claim and finds it wrong stops trusting the others.
_DOUBLE_DIFFRACTION_INCLUDED_LIMIT = (
    "Double diffraction is included. Which forbidden reflections appear follows from the "
    "geometric rule that two excited reflections put a spot at their sum, and is reliable; how "
    "bright they are depends on beam coupling and foil thickness, which kinematic theory cannot "
    "supply, so their intensity is an observability estimate scaled by a chosen coupling "
    "constant."
)


def _simulation_limits(*, include_double_diffraction: bool) -> tuple[str, ...]:
    """The standing limits of a simulated pattern, told truthfully for this one."""

    if not include_double_diffraction:
        return _SIMULATION_LIMITS
    return tuple(
        _DOUBLE_DIFFRACTION_INCLUDED_LIMIT if "not modelled" in limit else limit
        for limit in _SIMULATION_LIMITS
    )


def _nearest_zone_axis(
    beam_crystal: np.ndarray, direct: np.ndarray, *, max_index: int
) -> tuple[tuple[int, ...], float]:
    """The low-index zone axis closest to a beam direction, and how far off it is.

    A pattern of spots exists only when a rational zone axis is on the beam, so
    an orientation given as three Euler angles has to be resolved to one before
    a pattern can be drawn. Returning the deviation with it is what keeps that
    honest: the caller states the angle rather than silently presenting the
    nearest zone as the orientation that was asked for.
    """

    candidates = _primitive_directions(max_index)
    cartesian = np.asarray(candidates, dtype=float) @ direct.T
    norms = np.linalg.norm(cartesian, axis=1)
    keep = norms > 0.0
    cartesian = cartesian[keep] / norms[keep, None]
    candidates = candidates[keep]
    beam = np.asarray(beam_crystal, dtype=float)
    beam = beam / float(np.linalg.norm(beam))
    # Both senses of an axis give the same pattern, so the comparison folds them.
    cosines = np.abs(cartesian @ beam)
    best = int(np.argmax(cosines))
    deviation = float(math.degrees(math.acos(float(np.clip(cosines[best], -1.0, 1.0)))))
    indices = tuple(int(value) for value in candidates[best])
    # Keep the sense that is being looked down, rather than its opposite.
    if float(cartesian[best] @ beam) < 0.0:
        indices = tuple(-value for value in indices)
    return indices, deviation


def _origin_label(spot: Any, *, spec: Any) -> str:
    """Where a simulated reflection came from, in the phase's own notation.

    ``"Kinematic"`` for an ordinary lattice reflection, and otherwise the pair of
    reflections whose sum puts the spot on the plate. The parent indices are
    formatted through the same ``plane_label`` the Index column uses, so a
    hexagonal row does not name its reflection in four-index Miller-Bravais and
    its parents in three.
    """

    if not spot.is_double_diffraction or spot.double_diffraction_parents is None:
        return "Kinematic"
    first, second = spot.double_diffraction_parents
    return (
        f"{plane_label(tuple(int(value) for value in first), spec=spec)} + "
        f"{plane_label(tuple(int(value) for value in second), spec=spec)}"
    )


@REGISTRY.operation(
    "tem.simulate_saed",
    title="Simulate a SAED pattern",
    summary="The zone-axis pattern this phase would give, with its Kikuchi bands if wanted.",
    help_text=(
        "The forward problem, where the solver beside it does the inverse one: given a crystal "
        "and a direction to look down it, what lands on the plate.\n\n"
        "**Two ways to say where the crystal is pointing.** By *zone axis* - the direction "
        "[uvw] on the beam, plus the roll about it - which is how a microscopist thinks at the "
        "column. Or by *orientation*, as Bunge Euler angles, which is how a measured "
        "orientation arrives from EBSD or from an indexed pattern. The two are the same "
        "statement: an orientation puts some crystal direction on the beam and fixes the roll, "
        "and this operation reports which zone axis that is and how far the orientation sits "
        "from it. If that deviation is large, the pattern drawn is the nearest exact zone "
        "rather than the orientation asked for, and the summary says so.\n\n"
        "**Why a simulated pattern is worth having.** It is the reference a real plate is read "
        "against - spacings, ratios and angles for a phase under consideration, at your own "
        "camera length - and it is the only pattern whose answer is known, which makes it the "
        "way to check that a workflow, a calibration or a person is indexing correctly.\n\n"
        "**The Kikuchi overlay** is drawn from the same orientation as the spots, so the two "
        "agree by construction: the band for (hkl) is perpendicular to its own spot and exactly "
        "as wide as that spot is far from the beam. That relation is the one to check by eye on "
        "a real plate, and seeing it on a pattern whose answer is known is how one learns to."
    ),
    parameters=(
        phase_parameter(help_text="The phase to simulate."),
        ChoiceParameter(
            name="orientation_source",
            label="Point the crystal by",
            help_text=(
                "Whether the beam direction is stated as a zone axis with a roll about it, or "
                "as a full orientation in Bunge Euler angles."
            ),
            options=(
                (
                    "uvw",
                    "Zone axis [uvw] (three-index)",
                    "The three-index direction on the beam, plus the roll about it. For a "
                    "hexagonal phase the result also gives the equivalent four-index "
                    "Miller-Bravais [uvtw] direction.",
                ),
                (
                    "bunge",
                    "Bunge Euler angles",
                    "A measured orientation. The nearest zone axis to it is reported with the "
                    "pattern.",
                ),
            ),
            default="uvw",
        ),
        IndicesParameter(
            name="zone_axis",
            label="Zone axis [uvw] (three-index)",
            help_text=(
                "The crystal direction along the beam, entered in the three-index [uvw] "
                "basis. For hexagonal and trigonal phases PyTex reports the same direction "
                "in the conventional four-index Miller-Bravais [uvtw] notation as well."
            ),
            default=(0, 0, 1),
        ),
        NumberParameter(
            name="in_plane_rotation_deg",
            label="Roll about the beam",
            help_text=(
                "How far the pattern is turned on the plate. It changes nothing "
                "crystallographic - one pattern cannot fix the roll - but a workflow tested "
                "only at zero has not been tested."
            ),
            units="deg",
            default=0.0,
            field_width="short",
        ),
        NumberParameter(
            name="phi1_deg",
            label="First Bunge angle",
            symbol="phi_1",
            help_text="First Bunge angle, about the specimen Z axis. Used in orientation mode.",
            units="deg",
            default=0.0,
            group="Orientation (Bunge)",
            row="Orientation (Bunge)",
            field_width="short",
        ),
        NumberParameter(
            name="Phi_deg",
            label="Second Bunge angle",
            symbol="Phi",
            help_text="Second Bunge angle, about the new X axis.",
            units="deg",
            default=0.0,
            group="Orientation (Bunge)",
            row="Orientation (Bunge)",
            field_width="short",
        ),
        NumberParameter(
            name="phi2_deg",
            label="Third Bunge angle",
            symbol="phi_2",
            help_text="Third Bunge angle, about the new Z axis.",
            units="deg",
            default=0.0,
            group="Orientation (Bunge)",
            row="Orientation (Bunge)",
            field_width="short",
        ),
        NumberParameter(
            name="camera_length_mm",
            label="Camera length",
            help_text=(
                "Sets the scale of the pattern: with the wavelength it makes the camera "
                "constant, and a long camera length spreads a few reflections across the plate "
                "while a short one brings many onto it."
            ),
            units="mm",
            default=400.0,
            minimum=20.0,
            maximum=4000.0,
            group="Instrument",
            symbol="camera_length",
        ),
        NumberParameter(
            name="beam_energy_kev",
            label="Accelerating voltage",
            help_text="Sets the electron wavelength, and with it the camera constant.",
            units="kV",
            default=200.0,
            minimum=20.0,
            maximum=1000.0,
            group="Instrument",
        ),
        IntegerParameter(
            name="detector_px",
            label="Detector size",
            help_text="Square raster side, in pixels. The field of view, in effect.",
            units="px",
            default=1024,
            minimum=128,
            maximum=4096,
            group="Instrument",
        ),
        NumberParameter(
            name="pixel_size_mm",
            label="Pixel size",
            help_text="Detector pixel pitch. With the camera constant it fixes the pixel scale.",
            units="mm",
            default=0.024,
            minimum=0.0001,
            maximum=1.0,
            group="Instrument",
            field_width="short",
        ),
        BooleanParameter(
            name="show_kikuchi",
            label="Include Kikuchi bands",
            help_text=(
                "Return the band geometry as well as the spots, so the overlay is drawn from "
                "the same orientation the spots came from."
            ),
            default=False,
        ),
        BooleanParameter(
            name="include_double_diffraction",
            label="Include double diffraction",
            help_text=(
                "Show the reflections a real plate has that a kinematic simulation does not.\n\n"
                "A beam diffracted by one set of planes is itself an incident beam inside the "
                "crystal, so it can diffract again: two reflections *g1* and *g2* put a spot at "
                "*g1 + g2*. When that sum lands on a reflection whose structure factor is zero, "
                "a spot appears where the kinematic theory says there is none. This is why the "
                "(0001) spot is on a real hcp pattern down [11-20], and why {200} is on a real "
                "silicon pattern down [011], even though both are forbidden.\n\n"
                "Turning it on adds exactly those reflections and marks them. It moves no spot "
                "and changes no allowed reflection, so switching it on and off is a direct way "
                "to see which spots on a plate are not lattice reflections at all - which "
                "matters, because indexing one of them as if it were gives the wrong answer.\n\n"
                "**What it cannot do.** A centring absence is never revived: a centred "
                "reciprocal lattice is a sublattice, a sublattice is closed under addition, and "
                "so no sum of two reflections can land on one. A bcc or fcc pattern therefore "
                "gains nothing here, correctly. Only a basis absence - from a glide plane, a "
                "screw axis, or the motif - can be revived.\n\n"
                "**Read the brightness as observability, not intensity.** The strength of a "
                "doubly diffracted spot depends on beam coupling and foil thickness, which are "
                "dynamical quantities outside kinematic theory. What is trustworthy is *which* "
                "reflections appear; how bright they are is an estimate."
            ),
            default=False,
        ),
        NumberParameter(
            name="double_diffraction_coupling",
            label="Double-diffraction coupling",
            help_text=(
                "How strongly a doubly diffracted spot is drawn, relative to the product of "
                "its two parent intensities. It stands in for the beam coupling and foil "
                "thickness that kinematic theory cannot supply, so it sets how prominent these "
                "reflections look, not whether they are there. Ignored unless double "
                "diffraction is on."
            ),
            default=0.05,
            minimum=0.001,
            maximum=1.0,
            advanced=True,
        ),
        IntegerParameter(
            name="max_index",
            label="Index limit",
            help_text="Largest |h|, |k| or |l| enumerated when generating reflections.",
            default=6,
            minimum=1,
            maximum=12,
            advanced=True,
        ),
        IntegerParameter(
            name="max_zone_index",
            label="Zone-axis search limit",
            help_text=(
                "Largest |u|, |v| or |w| considered when resolving an orientation to the "
                "nearest zone axis. Raising it admits nearer but sparser zones."
            ),
            default=3,
            minimum=1,
            maximum=6,
            advanced=True,
        ),
    ),
    returns=(
        "One row per simulated reflection; the pattern, its orientation and its calibration "
        "under `data`."
    ),
    panel="tem_simulator",
    documentation=DocumentationLink("SAED pattern generation", "workflows/saed_generation"),
    citations=(_CITATION_WILLIAMS, _CITATION_HIRSCH, _CITATION_EDINGTON),
    tags=("TEM", "SAED", "simulation", "zone axis", "Kikuchi", "orientation", "teaching"),
)
def _simulate_saed(request: dict[str, Any]) -> dict[str, Any]:
    from pytex.core.lattice import ZoneAxis
    from pytex.core.orientation import Rotation
    from pytex.diffraction.kinematic import electron_wavelength_angstrom, zone_basis_from_axis
    from pytex.tem.synthetic import DetectorRaster, synthesize_saed_image

    spec, phase = phase_from_request(request["phase"])
    camera_length = float(request["camera_length_mm"])
    beam_energy = float(request["beam_energy_kev"])
    wavelength = float(electron_wavelength_angstrom(beam_energy))
    camera_constant = float(camera_length * wavelength)
    detector_px = int(request["detector_px"])
    pixel_size = float(request["pixel_size_mm"])
    include_double_diffraction = bool(request["include_double_diffraction"])

    source = str(request["orientation_source"])
    direct = np.asarray(phase.lattice.direct_basis().matrix, dtype=float)
    deviation_deg: float | None = None
    if source == "bunge":
        requested_euler = (
            float(request["phi1_deg"]),
            float(request["Phi_deg"]),
            float(request["phi2_deg"]),
        )
        rotation = Rotation.from_bunge_euler(*requested_euler, degrees=True)
        # The repository convention: an orientation matrix maps crystal to
        # specimen, and the specimen frame of a recorded pattern *is* the
        # pattern frame, so this is already the crystal-to-pattern rotation.
        matrix = np.asarray(rotation.as_matrix(), dtype=float).reshape(3, 3)
        # The beam is pattern +z, and the orientation maps crystal to specimen,
        # so the crystal direction being looked down is read back from it.
        beam_crystal = matrix.T @ np.array([0.0, 0.0, 1.0])
        indices, deviation_deg = _nearest_zone_axis(
            beam_crystal, direct, max_index=int(request["max_zone_index"])
        )
        axis = ZoneAxis(indices=np.asarray(indices, dtype=int), phase=phase)
        # The roll the orientation implies about that axis: the residual
        # rotation about the beam between the orientation and the zone-axis
        # frame the simulation projects onto.
        basis = np.asarray(zone_basis_from_axis(axis.unit_vector), dtype=float)
        residual = matrix @ basis
        roll_deg = float(math.degrees(math.atan2(float(residual[1, 0]), float(residual[0, 0]))))
    else:
        indices = tuple(int(value) for value in request["zone_axis"])
        axis = ZoneAxis(indices=np.asarray(indices, dtype=int), phase=phase)
        roll_deg = float(request["in_plane_rotation_deg"])

    image = synthesize_saed_image(
        phase,
        axis,
        camera_constant_mm_angstrom=camera_constant,
        raster=DetectorRaster(
            width_px=detector_px,
            height_px=detector_px,
            pixel_size_mm=pixel_size,
        ),
        in_plane_rotation_deg=roll_deg,
        max_index=int(request["max_index"]),
        include_double_diffraction=include_double_diffraction,
        double_diffraction_coupling=float(request["double_diffraction_coupling"]),
    )
    if not image.spots:
        raise InvalidInputError(
            "No reflection of this zone lands on the detector at that camera length.",
            field="camera_length_mm",
            hint=(
                f"At {camera_length:g} mm the innermost reflection of "
                f"{direction_label(indices, spec=spec)} is already off the plate. Shorten the "
                "camera length, or enlarge the detector, until the pattern fits."
            ),
        )

    matrix_out = image.crystal_to_pattern()
    euler_deg = tuple(
        float(value) for value in Rotation.from_matrix(matrix_out).to_bunge_euler(degrees=True)
    )

    zone_text = direction_label(indices, spec=spec)
    zone_three_index_text = format_direction_indices(indices, style="plain")
    uses_miller_bravais = spec.uses_miller_bravais
    zone_notation_label = (
        "Zone axis [uvtw] (Miller-Bravais)" if uses_miller_bravais else "Zone axis [uvw]"
    )
    zone_conversion_note = (
        (
            f"{zone_three_index_text} in the three-index hexagonal basis and {zone_text} in "
            "four-index Miller-Bravais notation are the same crystal direction."
        )
        if uses_miller_bravais and source == "uvw"
        else None
    )
    rows = [
        {
            "spot": index + 1,
            "hkl": plane_label(tuple(int(value) for value in spot.miller_indices), spec=spec),
            "d": float(spot.d_spacing_angstrom),
            "g": float(spot.g_inv_angstrom),
            "intensity": float(spot.relative_intensity),
            "origin": _origin_label(spot, spec=spec),
            "x": float(spot.position_px[0]),
            "y": float(spot.position_px[1]),
        }
        for index, spot in enumerate(image.spots)
    ]
    double_diffraction_count = sum(1 for spot in image.spots if spot.is_double_diffraction)

    payload = image.to_json()
    # The browser draws from the same numbers the table shows, and labels a
    # hexagonal reflection in four indices as the literature does.
    for spot_payload, row in zip(payload["spots"], rows, strict=True):
        spot_payload["label"] = row["hkl"]

    scale_px = camera_constant / pixel_size
    deviation_note = (
        None
        if deviation_deg is None
        else (
            f"The orientation given looks {deviation_deg:.2f} degrees away from {zone_text}, "
            "which is the nearest zone axis inside the search limit; the pattern drawn is that "
            "exact zone. A spot pattern exists only on a zone axis, so an orientation between "
            "two of them has no pattern of its own to draw."
        )
    )

    summary = (
        f"A simulated {spec.name} pattern with the beam along {zone_text}, at {beam_energy:g} kV "
        f"and a {camera_length:g} mm camera length - a camera constant of "
        f"{camera_constant:.4f} mm.A, or {scale_px:.2f} px per inverse angstrom. {len(rows)} "
        f"reflections fall on the {detector_px}x{detector_px} detector, rolled "
        f"{roll_deg:.1f} degrees about the beam."
    )
    double_diffraction_note = (
        None
        if not include_double_diffraction
        else (
            (
                f"Double diffraction is on: {double_diffraction_count} of these reflections are "
                "kinematically forbidden and appear only because two excited reflections sum to "
                "them. The Origin column names the pair for each. Their brightness is an "
                "observability estimate, not an intensity."
            )
            if double_diffraction_count
            else (
                "Double diffraction is on but adds nothing to this pattern, which is the "
                "correct result when every absence here is a centring absence: a centred "
                "reciprocal lattice is closed under addition, so no sum of two reflections can "
                "land on one."
            )
        )
    )
    if zone_conversion_note:
        summary = f"{summary} {zone_conversion_note}"
    if double_diffraction_note:
        summary = f"{summary} {double_diffraction_note}"
    if deviation_note:
        summary = f"{summary} {deviation_note}"

    result = AppResult(
        title=f"Simulated SAED of {spec.name} down {zone_text}",
        summary=summary,
        table=ResultTable(
            columns=(
                Column("spot", "Spot", numeric=True),
                Column("hkl", "Index"),
                Column("d", "d", units="A", numeric=True, digits=4),
                Column("g", "|g|", units="1/A", numeric=True, digits=4),
                Column(
                    "intensity",
                    "Relative intensity",
                    numeric=True,
                    digits=3,
                    help_text=(
                        "Kinematic, normalized to the strongest spot. Indicative rather than "
                        "quantitative - a real plate redistributes intensity dynamically. For a "
                        "double-diffraction row it is an observability estimate instead."
                    ),
                ),
                Column(
                    "origin",
                    "Origin",
                    help_text=(
                        "'Kinematic' for an ordinary lattice reflection. Otherwise the two "
                        "reflections whose sum puts this spot on the plate: the reflection is "
                        "forbidden and appears only through double diffraction, so indexing it "
                        "as a lattice reflection gives the wrong answer."
                    ),
                ),
                Column("x", "x", units="px", numeric=True, digits=1),
                Column("y", "y", units="px", numeric=True, digits=1),
            ),
            rows=tuple(rows),
            caption=f"Simulated reflections of {spec.name} down {zone_text}.",
        ),
        data={
            "pattern": payload,
            "zone_axis": [int(value) for value in indices],
            "zone_axis_label": zone_text,
            "zone_axis_notation_label": zone_notation_label,
            "zone_axis_three_index_label": zone_three_index_text,
            "zone_axis_conversion_note": zone_conversion_note,
            "phase_name": spec.name,
            "orientation": {
                "crystal_to_pattern": [float(value) for value in matrix_out.reshape(-1)],
                "euler_bunge_deg": [float(value) for value in euler_deg],
                "in_plane_rotation_deg": roll_deg,
                "deviation_deg": deviation_deg,
                "source": source,
            },
            # Everything the solver and the Kikuchi overlay need, so a simulated
            # plate can be carried to either without a number being retyped.
            "calibration": {
                "units": "px",
                "camera_constant_mm_angstrom": camera_constant,
                "pixel_size_mm": pixel_size,
                "reciprocal_per_px_angstrom": 1.0 / scale_px,
                "scale_px_per_inv_angstrom": scale_px,
                "phase": request["phase"],
            },
            "show_kikuchi": bool(request["show_kikuchi"]),
            "include_double_diffraction": include_double_diffraction,
            "double_diffraction_count": int(double_diffraction_count),
            "describe": image.describe(),
        },
        inputs={
            "phase": spec.to_json(),
            "orientation_source": source,
            "zone_axis": [int(value) for value in indices],
            "in_plane_rotation_deg": roll_deg,
            "camera_length_mm": camera_length,
            "beam_energy_kev": beam_energy,
            "detector_px": detector_px,
            "pixel_size_mm": pixel_size,
            "max_index": int(request["max_index"]),
            "include_double_diffraction": include_double_diffraction,
            "double_diffraction_coupling": float(request["double_diffraction_coupling"]),
        },
        notes=(
            *_simulation_limits(include_double_diffraction=include_double_diffraction),
            *([deviation_note] if deviation_note else ()),
        ),
        citations=(_CITATION_WILLIAMS, _CITATION_HIRSCH),
    )
    return result.to_json()
