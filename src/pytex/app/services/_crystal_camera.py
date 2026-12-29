"""Pole families, Euler conventions, the orientation overlay and the camera matrix.

Private part of :mod:`pytex.app.services.crystal`, which imports it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from pytex.app.errors import InvalidInputError
from pytex.app.phases import PhaseSpec
from pytex.app.services._crystal_appearance import (
    _direction_overlay,
    _overlay_label,
    _plane_overlay,
)
from pytex.app.services.calculator import (
    direction_label,
    family_label,
    plane_label,
)
from pytex.core.sphere import project_directions

# ---------------------------------------------------------------- orientation

#: The pole families a viewer offers, by crystal system.
#:
#: Three-index ``(hkl)`` throughout, because that is what
#: :class:`~pytex.core.lattice.CrystalPlane` takes; the labels the user sees are
#: produced by :func:`~pytex.app.services.calculator.family_label`, which writes
#: four-index Miller-Bravais for hexagonal and trigonal phases. The lists are
#: the families a stereographic projection of that system is conventionally read
#: against, not an exhaustive catalogue: a pole figure of six families is
#: unreadable, and any plane the user actually cares about can be added as a
#: scene overlay, which appears in the figure in its own right.
_POLE_FAMILIES: dict[str, tuple[tuple[int, int, int], ...]] = {
    "cubic": ((1, 0, 0), (1, 1, 0), (1, 1, 1)),
    "hexagonal": ((0, 0, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0)),
    "trigonal": ((0, 0, 1), (1, 0, 0), (1, 0, 1)),
    "tetragonal": ((0, 0, 1), (1, 0, 0), (1, 1, 0)),
    "orthorhombic": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "monoclinic": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "triclinic": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
}


_DEFAULT_POLE_FAMILIES: tuple[tuple[int, int, int], ...] = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


#: The specimen frame the viewer works in: the screen itself.
#:
#: ``RD`` is screen right, ``TD`` is screen up, ``ND`` points out of the screen
#: towards the viewer. That is a right-handed triad, and it is
#: :data:`~pytex.core.frame_catalog.SAMPLE_RD_TD_ND_FRAME` with its default
#: identity axis vectors, so no new frame is invented here. It also matches how
#: the texture panel already draws a pole figure -- RD to the right, TD up --
#: which is what lets a reader move between the two panels without relearning
#: the picture.
_VIEWER_SPECIMEN_AXES: tuple[tuple[str, str, tuple[float, float, float], str], ...] = (
    ("rd", "RD", (1.0, 0.0, 0.0), "Screen right."),
    ("td", "TD", (0.0, 1.0, 0.0), "Screen up."),
    ("nd", "ND", (0.0, 0.0, 1.0), "Out of the screen, towards you."),
)


#: Points per sector edge in the projected standard-triangle outline. Enough
#: that the arc stays smooth at any size the dock reaches, and small enough that
#: the whole boundary is a few hundred numbers on the wire.
_SECTOR_ARC_SAMPLES = 48


#: Index bound for the direction *labels* in the orientation readout.
#:
#: Three, not the eight :func:`~pytex.core.miller.nearest_low_index_direction`
#: defaults to. A general orientation puts no specimen axis on a low-index
#: direction, so the search's job here is to name the nearest signpost, not to
#: match the direction: on a hexagonal phase a bound of eight buys three degrees
#: of accuracy and pays for it with ``[11 -1 -10 12]``, which nobody can read
#: and nobody wanted. The label comes with its angular residual attached, so the
#: approximation is stated rather than implied.
_READOUT_INDEX_BOUND = 3


#: Named ideal orientations offered as one-press presets, by crystal system.
#:
#: Only cubic, because the catalogue in :mod:`pytex.texture.components` is the
#: rolling-texture catalogue of cubic metals: "Goss" names a specific
#: relationship between ``{011}``, ``<100>`` and the rolling geometry, and
#: pressing it on a hexagonal phase would set an orientation the name does not
#: describe. Systems without a catalogue get none, rather than a plausible-
#: looking wrong one.
_PRESET_SYSTEMS = frozenset({"cubic"})


def _preset_components(crystal_system: str) -> list[dict[str, Any]]:
    """Named ideal orientations for one crystal system, as Bunge angle triples."""

    if crystal_system.lower() not in _PRESET_SYSTEMS:
        return []
    from pytex.texture.components import (
        BRASS,
        COPPER,
        CUBE,
        GOSS,
        ROTATED_CUBE,
        ROTATED_GOSS,
        S_COMPONENT,
    )

    return [
        {
            "name": component.name.replace("_", " "),
            "label": component.miller_label,
            "angles_deg": [float(value) for value in component.bunge_euler_deg],
        }
        for component in (CUBE, ROTATED_CUBE, GOSS, ROTATED_GOSS, BRASS, COPPER, S_COMPONENT)
    ]


_EULER_CONVENTIONS = (
    (
        "bunge",
        "Bunge (phi1, Phi, phi2)",
        "The ZXZ convention of Bunge, used by essentially all texture software and EBSD "
        "vendors. Choose this unless you have a specific reason not to.",
    ),
    (
        "matthies",
        "Matthies (alpha, beta, gamma)",
        "The ZYZ convention of Matthies. The same rotation, a different angle triple.",
    ),
)


_CITATION_BUNGE = (
    "Bunge, Texture Analysis in Materials Science, Butterworths (1982) "
    "(Euler-angle convention and pole-figure definitions)."
)


_CITATION_RANDLE = (
    "Randle & Engler, Introduction to Texture Analysis, 2nd ed., CRC Press (2009) "
    "(stereographic projection and the standard triangle)."
)


def _symmetry_orbit(operators: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Every symmetry image of one crystal direction, with its antipodes.

    Both signs are kept because a pole figure is antipodal: the browser draws
    whichever member of each pair currently points out of the screen, so no
    hemisphere folding has to happen while the mouse is down.
    """

    orbit = np.einsum("nij,j->ni", np.asarray(operators, dtype=float), vector)
    orbit = np.vstack([orbit, -orbit])
    norms = np.linalg.norm(orbit, axis=1)
    keep = norms > 1e-12
    orbit = orbit[keep] / norms[keep][:, None]
    _, unique = np.unique(np.round(orbit, 6), axis=0, return_index=True)
    return np.ascontiguousarray(orbit[np.sort(unique)])


def _sector_outline(vertices: np.ndarray, *, method: str) -> list[list[float]]:
    """The standard triangle's boundary, projected, as one closed polyline.

    Each edge of the fundamental sector is a great-circle arc between adjacent
    corner directions, so the boundary is walked on the sphere and the samples
    projected -- not drawn by joining the projected corners with straight lines,
    which cuts visibly inside the true boundary of a cubic triangle.
    """

    corners = np.asarray(vertices, dtype=float)
    if corners.shape[0] < 3:
        return []
    fractions = np.linspace(0.0, 1.0, _SECTOR_ARC_SAMPLES, endpoint=False)
    samples: list[np.ndarray] = []
    for index in range(corners.shape[0]):
        start = corners[index]
        end = corners[(index + 1) % corners.shape[0]]
        angle = float(np.arccos(np.clip(float(np.dot(start, end)), -1.0, 1.0)))
        if angle < 1e-9:
            continue
        arc = (
            np.sin((1.0 - fractions)[:, None] * angle) * start
            + np.sin(fractions[:, None] * angle) * end
        ) / np.sin(angle)
        samples.append(arc)
    if not samples:
        return []
    points = np.vstack(samples)
    points = points / np.linalg.norm(points, axis=1)[:, None]
    projected = np.asarray(project_directions(points, method=method), dtype=float)
    return [[float(x), float(y)] for x, y in projected]


def orientation_overlay(
    spec: PhaseSpec,
    *,
    plane_rows: Sequence[Sequence[int]] = (),
    direction_rows: Sequence[Sequence[int]] = (),
    method: str = "stereographic",
) -> dict[str, Any]:
    """Everything the browser needs to draw orientation figures while dragging.

    Purpose
    -------
    A pole figure that only updates when the mouse is released is not a pole
    figure of the view; it is a pole figure of the last view. To keep it live,
    the browser must be able to redraw without asking Python anything -- and
    without deciding any crystallography either. This function is that split
    made concrete: it sends the *crystallographic content* of the figures once,
    in the Cartesian crystal frame, and the browser thereafter only multiplies
    by the camera and projects, exactly as it already does for atoms.

    When and where to use it
    ------------------------
    Called by the ``crystal.scene`` operation, whose payload it joins under
    ``orientation``. It is not itself a user-facing calculation: every number a
    user reads comes from the ``crystal.orientation`` operation, which computes
    it in Python for the camera the browser reports.

    Parameters
    ----------
    spec : PhaseSpec
        The phase being viewed; supplies the lattice and the point group.
    plane_rows, direction_rows : sequence of index sequences
        The overlays already drawn in the 3-D scene. Their poles and directions
        are carried through so the figures show the same features as the
        structure, labelled the same way.
    method : str
        ``"stereographic"`` (the default, and what the dock draws) or
        ``"equal_area"``; passed to
        :func:`~pytex.core.sphere.project_directions` for the sector outline.

    Returns
    -------
    dict
        ``point_group``, ``crystal_system``, the proper-rotation ``operators``
        as flat row-major triples, the ``pole_families`` with their full
        symmetry orbits, the ``overlay_poles`` and ``overlay_directions``, the
        fundamental ``sector`` (corner directions, inward edge normals, labelled
        corners, and the projected outline), the ``specimen_axes``, the offered
        ``euler_conventions``, and the named ``components`` that can be set with
        one press.

    See Also
    --------
    camera_matrix_from_euler, euler_from_camera_matrix :
        The conversions between the browser's camera and an orientation.
    """

    from pytex.core.miller import nearest_low_index_direction

    phase = spec.to_phase()
    operators = np.asarray(phase.symmetry.operators, dtype=float)
    families = _POLE_FAMILIES.get(spec.crystal_system.lower(), _DEFAULT_POLE_FAMILIES)

    pole_families: list[dict[str, Any]] = []
    for indices in families:
        normal = np.asarray(_plane_overlay(tuple(indices), phase).normal, dtype=float)
        orbit = _symmetry_orbit(operators, normal)
        pole_families.append(
            {
                "key": ",".join(str(value) for value in indices),
                "label": family_label(indices, spec=spec, family="plane"),
                "indices": [int(value) for value in indices],
                "vectors": [[float(value) for value in row] for row in orbit],
            }
        )

    overlay_poles = [
        {
            "label": plane_label(row, spec=spec),
            "vector": [float(value) for value in _plane_overlay(tuple(row), phase).normal],
        }
        for row in plane_rows
    ]
    overlay_directions = [
        {
            "label": direction_label(row, spec=spec),
            "vector": [
                float(value) for value in _direction_overlay(tuple(row), phase).unit_vector
            ],
        }
        for row in direction_rows
    ]

    sector = phase.symmetry.fundamental_sector(antipodal=True)
    sector_vertices = np.asarray(sector.vertices, dtype=float)
    corners = []
    for vertex in sector_vertices:
        corner_indices, residual_deg = nearest_low_index_direction(vertex, phase=phase)
        corners.append(
            {
                "label": direction_label(
                    tuple(int(value) for value in corner_indices), spec=spec
                ),
                "vector": [float(value) for value in vertex],
                "residual_deg": float(residual_deg),
            }
        )

    return {
        "point_group": spec.point_group,
        "crystal_system": spec.crystal_system,
        "projection": method,
        "operators": [[float(value) for value in row.reshape(-1)] for row in operators],
        "pole_families": pole_families,
        "overlay_poles": overlay_poles,
        "overlay_directions": overlay_directions,
        "sector": {
            "vertices": [[float(value) for value in row] for row in sector_vertices],
            "edge_normals": [
                [float(value) for value in row]
                for row in np.asarray(sector.edge_normals, dtype=float)
            ],
            "corners": corners,
            "outline": _sector_outline(sector_vertices, method=method),
        },
        "specimen_axes": [
            {"key": key, "label": label, "vector": list(vector), "help_text": help_text}
            for key, label, vector, help_text in _VIEWER_SPECIMEN_AXES
        ],
        "euler_conventions": [
            {"key": key, "label": label, "help_text": help_text}
            for key, label, help_text in _EULER_CONVENTIONS
        ],
        "components": _preset_components(spec.crystal_system),
    }


def _euler_convention(value: Any) -> str:
    """Validate a convention name against the two the viewer offers."""

    name = str(value).strip().lower()
    known = {key for key, _label, _help in _EULER_CONVENTIONS}
    if name not in known:
        raise InvalidInputError(
            f"Unknown Euler-angle convention {value!r}.",
            field="euler_convention",
            hint="Available: " + ", ".join(sorted(known)) + ".",
        )
    return name


def camera_matrix_from_euler(
    angle1: float,
    angle2: float,
    angle3: float,
    *,
    convention: str = "bunge",
) -> list[float]:
    """Build the viewer's camera matrix from a triple of Euler angles.

    Purpose
    -------
    "Set the view to the cube component" is an orientation statement, and the
    viewer's camera *is* an orientation: with the screen taken as the specimen
    frame -- RD right, TD up, ND out of the screen -- the camera matrix ``C``
    satisfies ``v_specimen = C v_crystal``, which is exactly PyTex's
    crystal-to-specimen convention for
    :meth:`~pytex.core.orientation.Orientation.as_matrix`. So this is not a new
    derivation; it is :class:`~pytex.core.orientation.Rotation` written out in
    the nine numbers the browser holds.

    When and where to use it
    ------------------------
    Behind the crystal viewer's Euler-angle entry. Use
    :func:`euler_from_camera_matrix` for the return trip, and derive neither in
    JavaScript: one convention, defined once, is what keeps the on-screen view,
    the reported angles, and the exported figure describing the same
    orientation.

    Parameters
    ----------
    angle1, angle2, angle3 : float
        The angle triple in degrees, in the order the convention names them --
        ``(phi1, Phi, phi2)`` for Bunge.
    convention : str
        ``"bunge"`` (ZXZ, the default) or ``"matthies"`` (ZYZ).

    Returns
    -------
    list of float
        Nine numbers in row-major order, ready to be assigned to the camera.

    Raises
    ------
    InvalidInputError
        If an angle is not finite, or the convention is not one of the two
        offered.
    """

    from pytex.core.orientation import Rotation

    angles = np.asarray([angle1, angle2, angle3], dtype=float)
    if not np.all(np.isfinite(angles)):
        raise InvalidInputError(
            "Euler angles must be finite numbers in degrees.",
            field="phi1",
            hint="Enter three angles in degrees.",
        )
    rotation = Rotation.from_euler(
        float(angles[0]),
        float(angles[1]),
        float(angles[2]),
        convention=_euler_convention(convention),
        degrees=True,
    )
    return [float(value) for value in np.asarray(rotation.as_matrix(), dtype=float).reshape(-1)]


def euler_from_camera_matrix(
    matrix: Any,
    *,
    convention: str = "bunge",
) -> tuple[float, float, float]:
    """Read the Euler angles of the viewer's camera.

    Purpose
    -------
    The inverse of :func:`camera_matrix_from_euler`, and the only place the
    viewer's rotation becomes an angle triple.

    Method
    ------
    The matrix is orthonormalized before it is read. A camera accumulated from
    thousands of drag increments drifts from orthogonality by a part in
    ``1e-12`` or so -- harmless on screen, and enough to put a spurious final
    digit on a reported angle. The nearest rotation in the Frobenius sense is
    the polar factor, obtained here from the singular-value decomposition.

    Parameters
    ----------
    matrix : array-like
        Nine finite numbers in row-major order, or a ``(3, 3)`` array.
    convention : str
        ``"bunge"`` (ZXZ, the default) or ``"matthies"`` (ZYZ).

    Returns
    -------
    tuple of (float, float, float)
        The angle triple in degrees, each wrapped into ``[0, 360)``.

    Raises
    ------
    InvalidInputError
        If the matrix is not nine finite numbers, or is too far from a rotation
        to be a drifted camera.
    """

    from pytex.core.orientation import Rotation

    values = np.asarray(matrix, dtype=float).reshape(-1)
    if values.size != 9 or not np.all(np.isfinite(values)):
        raise InvalidInputError(
            "The camera matrix must be nine finite numbers in row-major order.",
            field="camera_matrix",
            hint="Reset the view and try again.",
        )
    name = _euler_convention(convention)
    square = values.reshape(3, 3)
    left, _singular_values, right = np.linalg.svd(square)
    nearest = left @ right
    if float(np.linalg.det(nearest)) < 0.0 or float(np.max(np.abs(nearest - square))) > 1e-3:
        raise InvalidInputError(
            "The camera matrix is not a rotation.",
            field="camera_matrix",
            hint="Reset the view and try again.",
        )
    angles = Rotation.from_matrix(nearest).to_euler(convention=name, degrees=True)
    # A wrap into [0, 360) turns a decomposition that lands a hair below zero
    # into 359.999999999, which the viewer then shows as "360.00 deg" -- an angle
    # that is not in the half-open range it claims to be in, next to two angles
    # that are exact. Round to a picodegree first, so a tiny negative becomes a
    # clean zero rather than a full turn.
    return tuple(float(np.round(value, 9) % 360.0) for value in angles)  # type: ignore[return-value]


def scene_payload(
    scene: Any,
    *,
    spec: PhaseSpec,
    plane_labels: Sequence[str] | None = None,
    direction_labels: Sequence[str] | None = None,
    plane_rows: Sequence[Sequence[int]] = (),
    direction_rows: Sequence[Sequence[int]] = (),
) -> dict[str, Any]:
    """Convert a :class:`CrystalScene` into the JSON the browser draws.

    Only what a renderer needs crosses the wire: positions, radii, colours,
    labels, and the polygons already clipped to the cell. Everything is in
    Cartesian angstrom in the crystal frame, so the browser's camera is a pure
    rotation with no crystallography hidden inside it.

    Each atom and each bond carries enough of its own description to answer a
    hover — species, occupancy, bond length — because a scene the user cannot
    interrogate is a picture rather than an instrument.

    Overlay labels are replaced by ``plane_labels`` and ``direction_labels``
    when given, in scene order. The scene builder labels for matplotlib, whose
    mathtext ``$(1\\bar{1}0)$`` is markup rather than text; the browser draws
    the string literally, so it must be handed the plain form the rest of the
    application already uses in tables and prose.
    """

    bounds = np.asarray(scene.bounds(), dtype=float)
    centre = (bounds[0] + bounds[1]) / 2.0
    radius = float(np.linalg.norm(bounds[1] - bounds[0]) / 2.0) or 1.0

    atoms = [
        {
            "position": [float(value) for value in atom.position_angstrom],
            "radius": float(atom.radius_angstrom),
            "color": str(atom.color),
            "species": str(atom.species),
            "occupancy": float(atom.occupancy),
            "label": atom.label,
        }
        for atom in scene.atoms
    ]
    bonds = [
        {
            "start": [float(value) for value in bond.start_angstrom],
            "end": [float(value) for value in bond.end_angstrom],
            "color": str(bond.color),
            "start_color": bond.start_color,
            "end_color": bond.end_color,
            "length": float(bond.length_angstrom),
            "species": f"{bond.start_species or '?'}-{bond.end_species or '?'}",
        }
        for bond in scene.bonds
    ]
    cell_edges = [
        [[float(value) for value in point] for point in edge] for edge in scene.lattice_edges
    ]
    for cell in scene.cells:
        cell_edges.extend(
            [[float(value) for value in point] for point in edge] for edge in cell.edges_angstrom
        )
    planes = [
        {
            "vertices": [[float(value) for value in point] for point in plane.vertices_angstrom],
            "normal": [float(value) for value in plane.normal_angstrom],
            "color": str(plane.color),
            "alpha": float(plane.alpha),
            "label": _overlay_label(plane.label, plane_labels, index),
        }
        for index, plane in enumerate(scene.planes)
    ]
    directions = [
        {
            "start": [float(value) for value in direction.start_angstrom],
            "end": [float(value) for value in direction.end_angstrom],
            "color": str(direction.color),
            "label": _overlay_label(direction.label, direction_labels, index),
        }
        for index, direction in enumerate(scene.directions)
    ]
    return {
        "atoms": atoms,
        "bonds": bonds,
        "polyhedra": [
            {
                "species": hull.center_species,
                "center": hull.center_angstrom.tolist(),
                "triangles": hull.triangles_angstrom.tolist(),
                "color": hull.color,
                "alpha": hull.alpha,
                "edge_color": hull.edge_color,
                "edge_width": hull.edge_width,
            }
            for hull in scene.polyhedra
        ],
        "cell_edges": cell_edges,
        "planes": planes,
        "directions": directions,
        "centre": [float(value) for value in centre],
        "radius": radius,
        "bounds": [[float(value) for value in row] for row in bounds],
        "phase": spec.to_json(),
        "axes": _axis_arrows(spec),
        "orientation": orientation_overlay(
            spec, plane_rows=plane_rows, direction_rows=direction_rows
        ),
    }


def _axis_arrows(spec: PhaseSpec) -> list[dict[str, Any]]:
    """The a, b, c axes as arrows, so the view always says which way is which.

    Without them a rotated structure is unreadable: every cubic cell looks the
    same from every direction, and the whole point of turning it is to know
    where you now are.
    """

    phase = spec.to_phase()
    basis = np.asarray(phase.lattice.direct_basis().matrix, dtype=float)
    return [
        {
            "label": name,
            "vector": [float(value) for value in basis[:, index]],
        }
        for index, name in enumerate(("a", "b", "c"))
    ]
