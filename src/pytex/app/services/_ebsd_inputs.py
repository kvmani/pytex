"""Citations, table columns, the map a request names, and its colours and rasters.

Private part of :mod:`pytex.app.services.ebsd`, which imports it.
"""

from __future__ import annotations

import base64
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from pytex.adapters.scan_files import SCAN_FILE_SUFFIXES
from pytex.app.ebsd_gallery import (
    DEFAULT_ENTRY_ID,
    GALLERY,
    build_map,
    entry_ids,
    get_entry,
)
from pytex.app.errors import InvalidInputError
from pytex.app.logbook import APP_LOG
from pytex.app.registry import (
    ChoiceParameter,
    IntegerParameter,
    ObjectParameter,
    Parameter,
)
from pytex.app.results import Column

if TYPE_CHECKING:
    from pytex.ebsd import GrainBoundaryNetwork


_CITATION_RANDLE_ENGLER = (
    "Randle & Engler, Introduction to Texture Analysis, 2nd ed., CRC Press 2010, Chs. 6-7."
)


_CITATION_WRIGHT_KAM = (
    "Wright, Nowell & Field, Microsc. Microanal. 17 (2011) 316, doi:10.1017/S1431927611000055."
)


_CITATION_NOLZE_IPF = (
    "Nolze & Hielscher, J. Appl. Crystallogr. 49 (2016) 1786, doi:10.1107/S1600576716012942."
)


_GRAIN_COLUMNS = (
    Column("grain_id", "Grain", numeric=True),
    Column("size", "Points", numeric=True),
    Column(
        "equivalent_diameter_um",
        "Equivalent diameter",
        units="µm",
        numeric=True,
        digits=3,
        help_text="Diameter of the circle with the same area as the grain.",
    ),
    Column("area_um2", "Area", units="µm²", numeric=True, digits=3),
    Column(
        "grain_orientation_spread_deg",
        "GOS",
        units="°",
        numeric=True,
        digits=3,
        help_text=(
            "Grain orientation spread: the mean deviation of the grain's points from its own "
            "reference orientation. One number per grain, where GROD is one per pixel."
        ),
    ),
    Column(
        "mean_kam_deg",
        "Mean KAM",
        units="°",
        numeric=True,
        digits=4,
        help_text="Mean over grain members with at least one admissible neighbour.",
    ),
    Column("kam_defined_count", "KAM points", numeric=True),
    Column(
        "mean_phi1_deg",
        "phi1",
        units="°",
        numeric=True,
        digits=3,
        help_text=(
            "Bunge phi1 of the grain's symmetry-aware mean orientation — the average over its "
            "points, not the single reference point GROD is measured against. Together with Phi "
            "and phi2 this is what the measured-pair views of the Variants workspace take, so a "
            "relationship between two grains needs no retyping. Read the GOS column beside it: a "
            "mean has no scatter of its own, and a relationship computed from two means reports a "
            "zero residual however noisy the grains are."
        ),
    ),
    Column("mean_Phi_deg", "Phi", units="°", numeric=True, digits=3),
    Column("mean_phi2_deg", "phi2", units="°", numeric=True, digits=3),
    Column(
        "phase_name",
        "Phase",
        help_text="Which declared phase the grain's points carry; blank if the map declares none.",
    ),
)


_BOUNDARY_COLUMNS = (
    Column("character", "Character"),
    Column("count", "Segments", numeric=True),
    Column("length_um", "Total length", units="µm", numeric=True, digits=3),
    Column("fraction", "Fraction of length", numeric=True, digits=4),
    Column("mean_misorientation_deg", "Mean misorientation", units="°", numeric=True, digits=3),
)


def _colouring_parameter() -> ChoiceParameter:
    return ChoiceParameter(
        name="colouring",
        label="Colour by",
        help_text=(
            "What the colour of a pixel means. IPF colouring shows which crystal direction is "
            "along the chosen specimen axis, and is the standard orientation map. The scalar "
            "choices render a computed or measured field through a sequential colour map."
        ),
        options=(
            (
                "ipf",
                "IPF (inverse pole figure)",
                "Crystal direction along the specimen axis chosen below, in the standard "
                "fundamental-sector colours.",
            ),
            (
                "grain",
                "Grain identity",
                "One arbitrary colour per grain: the map to read a segmentation by.",
            ),
            (
                "grod",
                "GROD (grain reference orientation deviation)",
                "Per pixel, the misorientation from its own grain's reference orientation — "
                "intragranular gradients and stored plastic strain.",
            ),
            (
                "kam",
                "KAM (kernel average misorientation)",
                "Per pixel, the mean misorientation to its neighbours — local deformation, and "
                "the geometrically necessary dislocation content behind it.",
            ),
            (
                "confidence_index",
                "Confidence index",
                "The measured indexing confidence channel.",
            ),
            ("fit", "Fit", "The measured indexing fit, in degrees. Lower is better."),
            ("image_quality", "Image quality", "The measured pattern-quality channel."),
        ),
        default="ipf",
    )


def _imported_map(payload: Any) -> tuple[Any, Any]:
    """Read a user's own scan file into the same objects the gallery produces.

    The file goes through the library's own importer — `read_scan`, the same
    call a script would make, dispatching to `read_ang`, `read_ctf` or
    `read_oh5` on the extension — so phases, symmetry, grid topology and the
    quality channels all come from the file's header rather than from anything
    assumed here. What comes back is a `CrystalMap` and an entry describing it,
    which is exactly the pair a practice dataset produces, so every calculation
    below this point cannot tell the two apart.

    The "known answer" of an imported map is the honest one: there isn't one.
    Saying so is the point — the practice datasets are checkable because they
    were constructed, and a measurement is not, so a result built from a file
    must not be presented as if it carried a construction's guarantee.
    """

    from pytex.adapters.scan_files import scan_reader_for
    from pytex.app.ebsd_gallery import GalleryEntry
    from pytex.app.uploads import uploaded_file

    with uploaded_file(payload, field="scan_file", suffixes=SCAN_FILE_SUFFIXES) as (path, name):
        reader = scan_reader_for(path)
        APP_LOG.info(
            f"Reading the scan file {name}.",
            source="ebsd.map",
            detail={"file": name, "reader": reader.__name__},
        )
        try:
            scan = reader(path)
        except ImportError as error:
            raise InvalidInputError(
                f"{name} is an HDF5 scan, and this PyTex was installed without the library that "
                "reads HDF5.",
                details={"field": "scan_file"},
                hint=(
                    "Install PyTex with the 'hdf5' extra (`pip install pytex[hdf5]`), or open "
                    "the `.ang` export of the same scan instead."
                ),
            ) from error
        except (ValueError, KeyError, IndexError, OSError) as error:
            raise InvalidInputError(
                f"{name} could not be read as a {path.suffix.lower()} scan: {error}",
                details={"field": "scan_file"},
                hint=(
                    "The header is what fails first: a phase without a symmetry declaration, a "
                    "column layout the format does not describe, or — for an HDF5 scan — a file "
                    "holding patterns but no indexed orientations."
                ),
            ) from error

    crystal_map = scan.dataset.crystal_map
    if scan.manifest.source_system == "tsl_ang":
        # The temporary upload path is a transport detail. The browser
        # supplies the filename, but has no source filesystem path to share.
        provenance = replace(crystal_map.provenance, source_identifier=name, source_path=None)
        crystal_map = replace(
            crystal_map,
            provenance=provenance,
            orientations=replace(crystal_map.orientations, provenance=provenance),
            phase_entries=tuple(
                replace(entry, provenance=provenance) for entry in crystal_map.phase_entries
            ),
        )
    channels = ", ".join(sorted(crystal_map.property_names)) or "none"
    phases = ", ".join(sorted(crystal_map.phase_summary())) or "unnamed"
    entry = GalleryEntry(
        id=f"file:{name}",
        title=name,
        summary=(
            f"{len(crystal_map.orientations)} measurements read from {name}; "
            f"phases: {phases}; scalar channels: {channels}."
        ),
        teaches=(
            "This is your own measurement, so nothing here is guaranteed in advance. Read the "
            "confidence-index or fit channel alongside the orientation map before believing a "
            "feature in it: a low-confidence region is where the indexing, not the "
            "microstructure, is producing the pattern you are looking at."
        ),
        known_answer=(
            "None — this is a measurement, not a construction. The practice datasets carry an "
            "answer fixed before the calculation ran; a file cannot, and a number from one is "
            "only as good as the scan behind it."
        ),
    )
    APP_LOG.success(
        f"Read {len(crystal_map.orientations)} measurements from {name}.",
        source="ebsd.map",
        detail={"file": name, "points": len(crystal_map.orientations), "channels": channels},
    )
    return crystal_map, entry


def _request_map(request: dict[str, Any]) -> tuple[Any, Any]:
    """Return the crystal map named by the request, and its gallery entry.

    A user's own scan file, when one is open, in preference to the practice
    dataset: someone who has opened their data is looking at their data, and
    silently analysing the example beside it would be the worst possible answer.
    """

    scan_file = request.get("scan_file")
    if scan_file:
        return _imported_map(scan_file)

    entry_id = str(request["dataset"])
    try:
        entry = get_entry(entry_id)
    except KeyError as error:
        raise InvalidInputError(
            f"Unknown dataset {entry_id!r}.",
            details={"field": "dataset"},
            hint=f"Choose one of: {', '.join(entry_ids())}.",
        ) from error
    APP_LOG.info(
        f"Building the '{entry.title}' practice map.", source="ebsd.map", detail={"id": entry_id}
    )
    return build_map(entry_id, grid=int(request["grid_points"])), entry


def _colour_lookup(name: str) -> np.ndarray:
    """A 256-entry RGB lookup table, as a ``(256, 3)`` uint8 array.

    ``viridis`` is the default for scalar fields because it is perceptually
    uniform and survives greyscale printing and colour-vision deficiency; a
    rainbow map would invent boundaries in a smooth GROD field where none exist.
    """

    positions = np.linspace(0.0, 1.0, 256)
    if name == "viridis":
        # Four anchors of the viridis ramp, linearly interpolated. Enough to
        # reproduce its perceptual behaviour without depending on matplotlib,
        # which this application deliberately does not import at request time.
        anchors = np.array(
            [
                [0.267, 0.005, 0.329],
                [0.229, 0.322, 0.545],
                [0.127, 0.567, 0.551],
                [0.369, 0.789, 0.383],
                [0.993, 0.906, 0.144],
            ]
        )
    elif name == "magma":
        anchors = np.array(
            [
                [0.001, 0.000, 0.014],
                [0.316, 0.072, 0.485],
                [0.716, 0.215, 0.475],
                [0.983, 0.529, 0.380],
                [0.987, 0.991, 0.750],
            ]
        )
    else:
        anchors = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    anchor_positions = np.linspace(0.0, 1.0, len(anchors))
    table = np.stack(
        [np.interp(positions, anchor_positions, anchors[:, channel]) for channel in range(3)],
        axis=1,
    )
    return np.clip(np.rint(table * 255.0), 0, 255).astype(np.uint8)


def _scalar_to_rgb(values: np.ndarray, *, colour_map: str) -> tuple[np.ndarray, float, float]:
    """Map a scalar field onto RGB, returning the range the colours stand for.

    The range is returned rather than kept private because a colour bar without
    numbers on it is decoration: a GROD map is unreadable unless the reader
    knows whether its brightest pixel is 2 degrees or 20.
    """

    finite = values[np.isfinite(values)]
    low = float(finite.min()) if finite.size else 0.0
    high = float(finite.max()) if finite.size else 1.0
    span = high - low
    normalised = np.zeros_like(values) if span <= 0.0 else (values - low) / span
    index = np.clip(np.rint(np.nan_to_num(normalised) * 255.0), 0, 255).astype(np.int64)
    return _colour_lookup(colour_map)[index], low, high


def _grain_colours(labels: np.ndarray) -> np.ndarray:
    """A distinct, stable colour per grain label.

    The hue is taken from the label through a golden-ratio step, which spreads
    consecutive labels as far apart in hue as possible — neighbouring grains
    usually carry consecutive labels, and a sequential palette would give them
    near-identical colours and hide the very boundary the map exists to show.
    """

    unique = np.unique(labels)
    hues = (np.arange(unique.size) * 0.61803398875) % 1.0
    # HSV to RGB at full saturation and value, written out because this is the
    # only place the application needs it.
    sector = np.floor(hues * 6.0).astype(np.int64) % 6
    fraction = hues * 6.0 - np.floor(hues * 6.0)
    rising = fraction
    falling = 1.0 - fraction
    zeros = np.zeros_like(hues)
    ones = np.ones_like(hues)
    table = np.stack(
        [
            np.choose(sector, [ones, falling, zeros, zeros, rising, ones]),
            np.choose(sector, [rising, ones, ones, falling, zeros, zeros]),
            np.choose(sector, [zeros, zeros, rising, ones, ones, falling]),
        ],
        axis=1,
    )
    palette = np.clip(np.rint(table * 235.0 + 10.0), 0, 255).astype(np.uint8)
    remap = np.zeros(int(unique.max()) + 1, dtype=np.int64)
    remap[unique] = np.arange(unique.size)
    coloured: np.ndarray = palette[remap[labels]]
    return coloured


def _boundary_lines(network: GrainBoundaryNetwork, crystal_map: Any) -> list[dict[str, Any]]:
    """Turn boundary segments into drawable line segments in map coordinates.

    A segment is a *cell face*: the shared edge of two neighbouring points. Its
    end points come from :meth:`GrainBoundaryNetwork.face_endpoints`, the one
    construction every renderer uses, so the drawn boundary lies exactly on the
    face rather than on a smoothed contour through the midpoints, which would
    round off the corners where three grains meet. A diagonal (corner-only)
    contact has no face and is not drawn.
    """

    lines: list[dict[str, Any]] = []
    for segment, (start, end) in zip(network.segments, network.face_endpoints(), strict=True):
        if segment.length <= 0.0:
            continue
        lines.append(
            {
                "x1": float(start[0]),
                "y1": float(start[1]),
                "x2": float(end[0]),
                "y2": float(end[1]),
                "misorientation_deg": float(segment.misorientation_deg),
                "high_angle": (
                    segment.classify(high_angle_threshold_deg=network.high_angle_threshold_deg)
                    == "high_angle"
                ),
            }
        )
    return lines


#: Colour of a raster cell no measurement lands in. Only a staggered scan
#: produces any: the raster is on a square pitch and a hexagonal scan does not
#: fill it. Mid grey rather than black or white, so it is legible as "no
#: measurement here" against both a dark IPF colour and a pale one.
_EMPTY_CELL = np.array([44, 48, 56], dtype=np.uint8)


_UNDEFINED_KAM_COLOUR = "#9aa6b2"


_UNDEFINED_KAM_RGB = tuple(bytes.fromhex(_UNDEFINED_KAM_COLOUR[1:]))


class _Raster:
    """Where each measurement point lands in the image the panel draws.

    A square scan is already a raster: the points are in row-major order and the
    grid shape says so. A **hexagonal** scan — the EDAX default, and therefore
    most of the ``.ang`` files anyone opens — is not. Its rows are offset by half
    a step and hold alternating counts, so it has no rectangular shape at all and
    the reader reports none.

    Rather than refuse those files, the points are placed into a square raster of
    half-step pitch, which is the pitch the stagger actually lives on: every
    measurement lands on its own cell, alternate cells between them stay empty,
    and the drawn map has the offset rows a hexagonal scan really has. Nothing is
    interpolated and no measurement moves — the empty cells are drawn as empty,
    because inventing a value there would be inventing data.

    Attributes
    ----------
    rows, cols : int
        Raster size.
    placement : np.ndarray or None
        For each measurement point, its flat index in the raster. ``None`` when
        the points already fill the raster in row-major order.
    step_x, step_y : float
        Physical size of one raster cell, which is the scan step for a square
        grid and half of it across a staggered one.
    """

    def __init__(self, crystal_map: Any) -> None:
        steps = crystal_map.step_sizes or (1.0, 1.0)
        coordinates = np.asarray(crystal_map.coordinates, dtype=float)[:, :2]
        self.origin = coordinates.min(axis=0)
        shape = crystal_map.grid_shape
        if shape:
            self.rows, self.cols = (int(shape[0]), int(shape[1]))
            self.placement: np.ndarray | None = None
            self.step_x = float(steps[0])
            self.step_y = float(steps[-1])
            return

        self.step_x = float(steps[0]) / 2.0
        self.step_y = float(steps[-1])
        columns = np.rint((coordinates[:, 0] - self.origin[0]) / self.step_x).astype(np.int64)
        row_index = np.rint((coordinates[:, 1] - self.origin[1]) / self.step_y).astype(np.int64)
        self.cols = int(columns.max()) + 1
        self.rows = int(row_index.max()) + 1
        self.placement = row_index * self.cols + columns

    @property
    def size(self) -> int:
        return self.rows * self.cols

    def extent_um(self) -> list[float]:
        """The map's physical extent, as ``[x0, y0, x1, y1]``."""

        x0, y0 = (float(value) for value in self.origin)
        return [x0, y0, x0 + (self.cols - 1) * self.step_x, y0 + (self.rows - 1) * self.step_y]


def _encode_rgb(rgb: np.ndarray, raster: _Raster) -> dict[str, Any]:
    """Base64 the RGB raster, row-major from the top."""

    values = rgb.astype(np.uint8)
    if raster.placement is None:
        grid = values.reshape(raster.rows, raster.cols, 3)
    else:
        grid = np.repeat(_EMPTY_CELL[None, :], raster.size, axis=0)
        grid[raster.placement] = values
        grid = grid.reshape(raster.rows, raster.cols, 3)
    return {
        "width": raster.cols,
        "height": raster.rows,
        "encoding": "base64-rgb8",
        "data": base64.b64encode(np.ascontiguousarray(grid).tobytes()).decode("ascii"),
    }


def _encode_grain_ids(labels: np.ndarray, raster: _Raster) -> dict[str, Any]:
    """Base64 the per-pixel grain labels onto the same raster as the image.

    Purpose
    -------
    A click on the map has to answer *which grain is that*, and the only
    honest answer is the label the segmentation gave that measurement point.
    Sending the labels beside the pixels lets the browser answer it by lookup
    rather than by guessing from colour — two grains of one orientation share a
    colour exactly, and a colour-matching pick would join them silently.

    The array is row-major from the top, one ``int32`` per raster cell, aligned
    cell for cell with :func:`_encode_rgb`. Cells with no measurement — the gaps
    a hexagonal scan leaves in a square raster — carry ``-1``, the same value
    :attr:`GrainSegmentation.label_grid` uses for them, so an empty cell is
    picked as nothing rather than as grain zero.
    """

    values = np.asarray(labels, dtype=np.int32).reshape(-1)
    if raster.placement is None:
        grid = values.copy()
    else:
        grid = np.full(raster.size, -1, dtype=np.int32)
        grid[raster.placement] = values
    return {
        "width": raster.cols,
        "height": raster.rows,
        "encoding": "base64-int32",
        "data": base64.b64encode(
            np.ascontiguousarray(grid.reshape(raster.rows, raster.cols)).tobytes()
        ).decode("ascii"),
    }


def _builtin_phase_ids(grain_rows: list[dict[str, Any]]) -> dict[str, str | None]:
    """Which built-in phase, if any, each phase the scan names corresponds to.

    Purpose
    -------
    A grain handed to a relationship calculation needs a *phase* — a lattice and
    a point group — and a scan carries only a name. Where that name is one this
    application already knows, the correspondence can be made once here and
    checked by a test; where it is not, the answer is ``None`` and the surface
    that uses it must ask the user rather than choose.

    The names are taken from the grain rows rather than from the map header,
    so what is offered is exactly what the pickable grains are labelled with.

    Matching is by name, case- and punctuation-insensitively, against
    :data:`~pytex.app.phases.BUILTIN_PHASES`. Deliberately nothing cleverer: a
    lattice-parameter match would name a phase the scan never claimed, and a
    fuzzy name match would confuse alpha and beta zirconium, which differ in
    symmetry and therefore in every number computed from them.
    """

    from pytex.app.phases import BUILTIN_PHASES

    def key(name: str) -> str:
        return "".join(character for character in name.lower() if character.isalnum())

    catalogue = {key(spec.name): identifier for identifier, spec in BUILTIN_PHASES.items()}
    names = {str(row["phase_name"]) for row in grain_rows if row.get("phase_name")}
    return {name: catalogue.get(key(name)) for name in sorted(names)}


def _source_parameters() -> tuple[Parameter, ...]:
    """Which scan an operation works on: a practice dataset, or the user's file.

    Declared once and shared by every EBSD operation. They are the same question
    for all of them — *which map* — and a second copy of the wording would let
    the map and the summary beside it describe their inputs differently while
    analysing the same scan.
    """

    return (
        ChoiceParameter(
            name="dataset",
            label="Dataset",
            help_text=(
                "Which practice map to analyse. Each is a construction with a known answer, so "
                "the numbers on screen can be checked rather than trusted. Ignored when a scan "
                "file of your own is open."
            ),
            options=tuple((entry.id, entry.title, entry.summary) for entry in GALLERY),
            default=DEFAULT_ENTRY_ID,
        ),
        ObjectParameter(
            name="scan_file",
            label="Your own scan",
            help_text=(
                "An EDAX/TSL `.ang`, Oxford/HKL `.ctf`, or EDAX OIM HDF5 `.oh5`/`.h5` file, "
                "opened with **Open a scan** above. When one is open it replaces the practice "
                "dataset, and every choice "
                "below — the colouring, the modulation, the boundaries, the grain threshold — "
                "means exactly what it means for a practice map.\n\n"
                "The file is read by the same library importer a script would call, so the "
                "phases, the symmetry and the scalar channels come from the file's own header "
                "rather than from anything assumed here."
            ),
            required=False,
        ),
        IntegerParameter(
            name="grid_points",
            label="Map size",
            help_text=(
                "Side of the square practice map, in measurement points. Most derived "
                "quantities cost linearly in the point count; the grain reference orientations "
                "cost the square of each grain's size, so a map of a few large grains is the "
                "slow case rather than a map of many small ones. 200 points a side draws in "
                "well under a second on the practice datasets. The known answers hold at every "
                "size — only the GROD magnitude scales with the map, since it is a deviation "
                "accumulated across it."
            ),
            units="points",
            default=56,
            minimum=16,
            maximum=200,
            advanced=True,
        ),
    )
