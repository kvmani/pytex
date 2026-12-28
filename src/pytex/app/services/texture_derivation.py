# ruff: noqa: RUF001
"""Step-by-step derivation of a pole figure from a set of orientations.

What it does
    Follows one grain from its Euler angles to the point its pole makes on the
    figure, then writes the kernel density estimate that turns all the grains
    into a smooth density, the normalization to multiples of a random
    distribution (m.r.d.), and the projection onto the disc -- with this
    figure's numbers substituted.

Every number shown is recomputed here from the orientations, kernel and grid
the figure used; the tests hold it to the figure.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from pytex.app import mathml as mm
from pytex.app.derivation import Equations, degrees, sig, stage
from pytex.app.results import ResultMetric, ResultStage

__all__ = ["odf_derivation", "pole_figure_derivation"]


def _fn(name: str, argument: mm.Node) -> mm.Node:
    return mm.row(mm.space(0.17), mm.function(name, argument))


def _hat(letter: str) -> mm.Node:
    return {
        "tag": "mover",
        "attrs": {"accent": "true"},
        "children": [mm.mi(letter, font="bold"), mm.mo("ˆ", stretchy="false")],
    }


def _sum(body: mm.Node, index: str) -> mm.Node:
    return mm.row(mm.under(mm.mo("∑", largeop="true"), mm.mi(index)), body)


def pole_figure_derivation(
    *,
    orientations: Any,
    weights: np.ndarray,
    family: np.ndarray,
    kernel: Any,
    reference: float,
    grid_vectors: np.ndarray,
    grid_weights: np.ndarray,
    mrd: np.ndarray,
    method: str,
    pole_text: str,
) -> tuple[ResultStage, ...]:
    """Four steps from orientations to a normalized, projected pole figure."""

    eq = Equations()
    stages: list[ResultStage] = []
    matrices = np.asarray(orientations.as_matrices(), dtype=float)
    euler = np.asarray(orientations.as_bunge_euler(degrees=True), dtype=float)
    unit_family = family / np.linalg.norm(family, axis=1, keepdims=True)
    count, members = matrices.shape[0], unit_family.shape[0]

    # -- Step 1: one grain, one pole ---------------------------------------------------
    g0 = matrices[0]
    h0 = unit_family[0]
    y0 = g0 @ h0
    chi0 = math.degrees(math.acos(max(-1.0, min(1.0, float(y0[2])))))
    alpha0 = math.degrees(math.atan2(float(y0[1]), float(y0[0]))) % 360.0
    eq.add(
        mm.mi("G", font="bold"),
        "=",
        mm.from_mathtext(r"\mathbf{R}_z(\varphi_1)\mathbf{R}_x(\Phi)\mathbf{R}_z(\varphi_2)"),
        "=",
        mm.matrix(g0, digits=4),
        lead=(
            f"Grain 1 has Bunge angles (φ₁, Φ, φ₂) = ({euler[0, 0]:.2f}°, {euler[0, 1]:.2f}°, "
            f"{euler[0, 2]:.2f}°); its orientation matrix carries crystal directions into "
            "specimen axes (RD, TD, ND):"
        ),
    )
    eq.add(
        mm.sub(mm.mi("y", font="bold"), mm.row(mm.mn("1"), mm.mo(","), mm.mn("1"))),
        "=",
        mm.mi("G", font="bold"),
        mm.sub(_hat("h"), mm.mn("1")),
        "=",
        mm.matrix(g0, digits=4),
        mm.vector(h0, digits=4),
        "=",
        mm.vector(y0, digits=4),
        lead=(
            f"The {pole_text} family has M = {members} unit normals ĥⱼ (both senses). The first, "
            "carried into the specimen frame, is"
        ),
        note=(
            f"It lies χ = {chi0:.2f}° from ND at azimuth α = {alpha0:.2f}° from RD"
            + (
                " — on the lower hemisphere, so its antipode is the one drawn."
                if y0[2] < 0
                else "."
            )
        ),
    )
    stages.append(
        stage(
            "derivation-poles",
            "Step 1. From a grain to its poles",
            f"{count} grains × {members} family members = {count * members} pole positions.",
            eq,
            explanation=(
                "A pole figure keeps only where each family member points, not which grain it "
                "came from: two different textures can share one pole figure, which is why an "
                "ODF needs several."
            ),
        )
    )

    # -- Step 2: kernel density -----------------------------------------------------------
    halfwidth = float(kernel.halfwidth_deg)
    half_cos = math.cos(math.radians(halfwidth) / 2.0)
    exponent = max(1.0, math.log(0.5) / math.log(half_cos)) if half_cos < 1.0 else 1.0
    y_bold = mm.mi("y", font="bold")
    omega_ij = mm.sub(mm.mi("ω"), mm.row(mm.mi("i"), mm.mi("j")))
    p_tilde = {
        "tag": "mover",
        "attrs": {"accent": "true"},
        "children": [mm.mi("P"), mm.mo("˜", stretchy="false")],
    }
    eq.add(
        mm.row(p_tilde, mm.fenced(y_bold)),
        "=",
        _sum(
            mm.row(
                mm.sub(mm.mi("w"), mm.mi("i")),
                mm.frac(mm.mn("1"), mm.mi("M")),
                _sum(mm.row(mm.mi("k"), mm.fenced(omega_ij)), "j"),
            ),
            "i",
        ),
        mm.mo(","),
        mm.space(0.8),
        omega_ij,
        "=",
        mm.function(
            "arccos",
            mm.fenced(
                mm.row(
                    y_bold,
                    mm.mo("⋅"),
                    mm.sub(mm.mi("G", font="bold"), mm.mi("i")),
                    mm.sub(_hat("h"), mm.mi("j")),
                )
            ),
        ),
        lead=(
            "A finite set of grains gives a set of points, not a density. Each pole is spread "
            "by a bell-shaped kernel k of the angle ω to it, and the density at a specimen "
            "direction y sums over grains i (weights wᵢ) and family members j:"
        ),
    )
    eq.add(
        mm.row(mm.mi("k"), mm.fenced(mm.mi("ω"))),
        "=",
        mm.sup(
            _fn("cos", mm.frac(mm.mi("ω"), mm.mn("2"))),
            mm.mi("p"),
        ),
        mm.mo(","),
        mm.space(0.8),
        mm.mi("p"),
        "=",
        mm.frac(
            mm.function("ln", mm.frac(mm.mn("1"), mm.mn("2"))),
            mm.function("ln", _fn("cos", mm.frac(mm.mi("ψ"), mm.mn("2")))),
        ),
        "=",
        mm.frac(
            sig(math.log(0.5), 5),
            mm.function("ln", _fn("cos", degrees(halfwidth / 2.0, 3))),
        ),
        "=",
        sig(exponent, 5),
        lead=(
            f"The kernel is de la Vallée Poussin's, with its exponent p chosen so that k falls "
            f"to one half at the halfwidth ψ = {halfwidth:g}°:"
        ),
        note="A wider kernel gives a smoother figure and lower peaks; too narrow a kernel "
        "turns sampling noise into apparent texture.",
    )
    stages.append(
        stage(
            "derivation-kernel",
            "Step 2. Smoothing the poles into a density",
            f"ψ = {halfwidth:g}°, p = {exponent:.3f}; every grain weighs "
            f"{float(np.asarray(weights)[0]):.4g}.",
            eq,
            explanation=(
                "The kernel is a choice, not a measurement: report it with the figure. A peak "
                "intensity quoted without its halfwidth cannot be compared with another."
            ),
        )
    )

    # -- Step 3: normalization -----------------------------------------------------------
    mean = float(np.sum(grid_weights * mrd) / np.sum(grid_weights))
    peak = int(np.argmax(mrd))
    eq.add(
        mm.mi("c"),
        "=",
        mm.frac(mm.mn("1"), mm.mn("2")),
        mm.subsup(mm.mo("∫", largeop="true"), mm.row(mm.mo(mm.MINUS), mm.mn("1")), mm.mn("1")),
        mm.mi("k"),
        mm.fenced(mm.function("arccos", mm.mi("u"))),
        mm.space(0.17),
        mm.mi("d"),
        mm.mi("u"),
        "=",
        sig(reference, 5),
        lead=(
            "A random texture puts poles uniformly on the sphere, so the density it would give "
            "is the kernel's spherical mean c (u = cos ω):"
        ),
    )
    eq.add(
        mm.row(mm.mi("P"), mm.fenced(y_bold)),
        "=",
        mm.frac(mm.row(p_tilde, mm.fenced(y_bold)), mm.mi("c")),
        mm.space(0.8),
        mm.mtext("m.r.d."),
        lead="Dividing by it expresses the figure in multiples of a random distribution:",
    )
    eq.add(
        mm.frac(
            _sum(
                mm.row(
                    mm.sub(mm.mi("a"), mm.mi("k")),
                    mm.mi("P"),
                    mm.fenced(mm.sub(y_bold, mm.mi("k"))),
                ),
                "k",
            ),
            _sum(mm.sub(mm.mi("a"), mm.mi("k")), "k"),
        ),
        "=",
        sig(mean, 4),
        lead=(
            "Averaged over the hemisphere with each grid point weighted by its area aₖ, a "
            "correctly normalized figure gives exactly one:"
        ),
        note=f"The figure peaks at {float(mrd[peak]):.2f} m.r.d. and falls to "
        f"{float(np.min(mrd)):.2f} m.r.d.",
    )
    stages.append(
        stage(
            "derivation-normalization",
            "Step 3. Multiples of a random distribution",
            f"c = {reference:.4g}; area-weighted mean {mean:.4f} m.r.d.",
            eq,
            metrics=(
                ResultMetric("Random-texture response c", float(reference)),
                ResultMetric("Area-weighted mean", mean, "m.r.d."),
                ResultMetric("Maximum", float(mrd[peak]), "m.r.d."),
            ),
            explanation=(
                "An unweighted mean over the grid is not one: grid points crowd near the "
                "centre of a polar raster. A mean far from one means the figure is not on the "
                "m.r.d. scale and cannot be compared with another."
            ),
        )
    )

    # -- Step 4: projection ----------------------------------------------------------------
    chi = mm.mi("χ")
    if method == "equal_area":
        radius_formula = mm.row(_sqrt(mm.mn("2")), _fn("sin", mm.frac(chi, mm.mn("2"))))
        radius = math.sqrt(2.0) * math.sin(math.radians(chi0) / 2.0)
        name = "equal-area (Schmidt)"
    else:
        radius_formula = mm.function("tan", mm.frac(chi, mm.mn("2")))
        radius = math.tan(math.radians(chi0) / 2.0)
        name = "stereographic (Wulff)"
    eq.add(
        mm.mi("r"),
        "=",
        radius_formula,
        mm.mo(","),
        mm.space(0.8),
        mm.row(mm.mi("x"), mm.mo(","), mm.mi("y")),
        "=",
        mm.row(
            mm.mi("r"),
            _fn("cos", mm.mi("α")),
            mm.mo(","),
            mm.space(0.2),
            mm.mi("r"),
            _fn("sin", mm.mi("α")),
        ),
        lead=(
            f"The upper hemisphere is drawn on a disc by the {name} projection, a direction χ "
            "from ND at azimuth α landing at"
        ),
        note="The rim (χ = 90°) is at r = 1. Equal-area keeps the area of every patch, so "
        "intensity reads correctly; stereographic keeps angles.",
    )
    if y0[2] >= 0:
        eq.add(
            mm.mi("r"),
            "=",
            sig(radius, 5),
            mm.mo(","),
            mm.space(0.8),
            mm.row(mm.mi("x"), mm.mo(","), mm.mi("y")),
            "=",
            mm.fenced(
                mm.row(
                    sig(radius * math.cos(math.radians(alpha0)), 4),
                    mm.mo(","),
                    sig(radius * math.sin(math.radians(alpha0)), 4),
                )
            ),
            lead=f"For the pole of Step 1 (χ = {chi0:.2f}°, α = {alpha0:.2f}°):",
        )
    stages.append(
        stage(
            "derivation-projection",
            "Step 4. Onto the page",
            f"{name[0].upper()}{name[1:]} projection, rim at r = 1.",
            eq,
            explanation=(
                "Here x runs along RD and y along TD. Programs differ in which specimen axis "
                "they put at the top of a pole figure; check the axes before comparing two."
            ),
        )
    )
    return tuple(stages)


def _sqrt(content: mm.Node) -> mm.Node:
    return {"tag": "msqrt", "children": [content]}


def odf_derivation(
    *,
    odf: Any,
    phase: Any,
    peak: tuple[float, float, float],
    peak_mrd: float,
) -> tuple[ResultStage, ...]:
    """Four steps evaluating the ODF at its strongest point, from the grains."""

    from pytex.core.orientation import OrientationSet, Rotation

    support = odf.orientations
    phi1, big_phi, phi2 = (float(value) for value in peak)
    matrix = np.asarray(Rotation.from_bunge_euler(phi1, big_phi, phi2).as_matrix(), dtype=float)
    query = OrientationSet.from_matrices(
        matrix[None, :, :],
        crystal_frame=support.crystal_frame,
        specimen_frame=support.specimen_frame,
        symmetry=support.symmetry,
        phase=support.phase,
    )
    angles = np.asarray(query.misorientation_angles_to(support, symmetry_aware=True))[0]
    weights = np.asarray(odf.normalized_weights, dtype=float)
    order_g = float(len(np.asarray(phase.symmetry.operators)))
    # Each grain's term sums the kernel over every symmetry copy of the grain,
    # exactly as the ODF does: (copies, grains) angles from |q_g . q_copy| =
    # cos(omega / 2). With specimen symmetry the copies are |G_s| |G| and the
    # sum is averaged over the specimen operators, so f / |G| is the density.
    copies = np.asarray(odf._symmetry_copies(), dtype=float)
    query_quaternion = np.asarray(query.quaternions, dtype=float)[0]
    cosines = np.clip(np.abs(copies @ query_quaternion), 0.0, 1.0)
    copy_values = np.asarray(
        odf.kernel.evaluate((2.0 * np.arccos(cosines)).ravel(), normalized=True), dtype=float
    ).reshape(cosines.shape)
    values = copy_values.sum(axis=0) * order_g / copies.shape[0]
    density = float(values @ weights)
    so3 = odf.kernel.as_so3_kernel()
    constant = float(so3.normalization)
    power = 2.0 * float(so3.kappa)
    nearest = int(np.argmin(angles))
    share = values * weights
    ranked = np.sort(share)[::-1]
    covering = int(np.searchsorted(np.cumsum(ranked), 0.9 * density) + 1)

    eq = Equations()
    stages: list[ResultStage] = []
    g_bold = mm.mi("g", font="bold")
    eq.add(
        mm.mi("G", font="bold"),
        "=",
        mm.from_mathtext(r"\mathbf{R}_z(\varphi_1)\mathbf{R}_x(\Phi)\mathbf{R}_z(\varphi_2)"),
        "=",
        mm.matrix(matrix, digits=4),
        lead=(
            f"The strongest point of the sections is (φ₁, Φ, φ₂) = ({phi1:g}°, {big_phi:g}°, "
            f"{phi2:g}°). As an orientation matrix:"
        ),
    )
    stages.append(
        stage(
            "derivation-point",
            "Step 1. A point of Euler space is an orientation",
            "Every pixel of an ODF section is one orientation; the derivation follows the "
            "brightest one.",
            eq,
            explanation=(
                "Bunge angles are not uniformly spaced in orientation: near Φ = 0 a whole row "
                "of φ₁ + φ₂ is one orientation, which is why intensity looks smeared along "
                "that edge of a section."
            ),
        )
    )

    omega_i = mm.sub(mm.mi("ω"), mm.mi("i"))
    eq.add(
        omega_i,
        "=",
        mm.under(mm.mo("min"), mm.row(mm.mi("S", font="bold"), mm.mo("∈"), mm.mi("G"))),
        mm.function(
            "arccos",
            mm.frac(
                mm.row(
                    mm.function(
                        "tr",
                        mm.row(
                            mm.sup(
                                mm.sub(mm.mi("G", font="bold"), mm.mi("i")), mm.mi("T", font="sans")
                            ),
                            mm.mi("G", font="bold"),
                            mm.mi("S", font="bold"),
                        ),
                    ),
                    mm.mo(mm.MINUS),
                    mm.mn("1"),
                ),
                mm.mn("2"),
            ),
        ),
        lead=(
            f"Its distance to grain i is the smallest rotation angle between them over the "
            f"{int(order_g)} proper rotations S of the crystal's point group:"
        ),
        note=f"The nearest of the {angles.size} grains is grain {nearest + 1}, "
        f"{math.degrees(float(angles[nearest])):.2f}° away.",
    )
    stages.append(
        stage(
            "derivation-distance",
            "Step 2. Distance to every grain, up to crystal symmetry",
            f"Nearest grain {math.degrees(float(angles[nearest])):.2f}° away; "
            f"{covering} grains supply 90% of the density here.",
            eq,
            explanation=(
                "Symmetry is what makes a cube-texture grain at (0°, 0°, 0°) and one at "
                "(90°, 0°, 0°) the same orientation; without the minimum they would be 90° "
                "apart."
            ),
        )
    )

    eq.add(
        mm.row(mm.mi("f"), mm.fenced(g_bold)),
        "=",
        _sum(mm.row(mm.sub(mm.mi("w"), mm.mi("i")), mm.mi("K"), mm.fenced(omega_i)), "i"),
        mm.mo(","),
        mm.space(0.8),
        mm.row(mm.mi("K"), mm.fenced(mm.mi("ω"))),
        "=",
        mm.mi("C"),
        mm.space(0.17),
        mm.sup(_fn("cos", mm.frac(mm.mi("ω"), mm.mn("2"))), mm.mi("p")),
        lead=(
            "The ODF is the weighted sum of a kernel centred on every grain. The de la Vallée "
            "Poussin kernel is normalized so that it integrates to one over all orientations:"
        ),
        note=f"Halfwidth ψ = {float(odf.kernel.halfwidth_deg):g}° gives p = {power:.4g} and "
        f"C = {constant:.6g}.",
    )
    top = np.argsort(share)[::-1][:3]
    terms: list[mm.Node | str] = []
    for index in top:
        if terms:
            terms.append("+")
        terms += [sig(float(weights[index]), 3), mm.mo("×"), sig(float(values[index]), 4)]
    eq.add(
        mm.row(mm.mi("f"), mm.fenced(g_bold)),
        "=",
        *terms,
        "+",
        mm.mo("⋯"),
        "=",
        sig(density, 5),
        lead="The three largest terms, and the total over every grain:",
    )
    stages.append(
        stage(
            "derivation-sum",
            "Step 3. The kernel sum",
            f"f(g) = {density:.5g} on the scale where the kernel integrates to one over SO(3).",
            eq,
            explanation=(
                "Each term sums the kernel over all |G| symmetry equivalents of the grain, as "
                "the ODF does, so the total is the ODF's own value. For a kernel much narrower "
                "than the angular distance between equivalents the nearest one of Step 2 "
                "carries almost the whole term; with very wide kernels the others add to it."
            ),
        )
    )

    eq.add(
        mm.row(mm.mi("f"), mm.fenced(g_bold)),
        mm.mo("/"),
        mm.row(mm.mo("|"), mm.mi("G"), mm.mo("|")),
        "=",
        mm.frac(sig(density, 5), mm.mn(str(int(order_g)))),
        "=",
        sig(density / order_g, 4),
        mm.space(0.3),
        mm.mtext("m.r.d."),
        lead=(
            "Every orientation is reached through all |G| symmetry equivalents, so a random "
            "texture reads |G| on this scale; dividing by it gives multiples of random:"
        ),
        note=f"The section reports {peak_mrd:.4g} m.r.d. at this point.",
    )
    stages.append(
        stage(
            "derivation-mrd",
            "Step 4. Multiples of a random distribution",
            f"{density / order_g:.4g} m.r.d., the peak of the sections.",
            eq,
            metrics=(
                ResultMetric("f(g)", density),
                ResultMetric("|G|", order_g),
                ResultMetric("Peak", density / order_g, "m.r.d."),
            ),
            explanation=(
                "A value of 1 everywhere is a random texture. ODF peaks are much higher than "
                "pole-figure peaks of the same texture because the ODF does not average over "
                "the rotation about each pole."
            ),
        )
    )
    return tuple(stages)
