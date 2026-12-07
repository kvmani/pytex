from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pytex import (
    CrystalDirection,
    CrystalMap,
    EBSDImportManifest,
    FrameDomain,
    Handedness,
    IPFColorKey,
    KikuchiPyWorkflowResult,
    Lattice,
    NormalizedEBSDDataset,
    Orientation,
    OrientationSet,
    Phase,
    ReferenceFrame,
    Rotation,
    RotationSet,
    SymmetrySpec,
    TextureReport,
    direction_from_orix_miller,
    from_orix_orientation,
    from_orix_rotation,
    from_orix_symmetry,
    index_hough,
    manifest_schema_path,
    normalize_ebsd,
    normalize_kikuchipy_dataset,
    normalize_kikuchipy_payload,
    normalize_pyebsdindex_payload,
    normalize_pyebsdindex_result,
    plane_from_orix_miller,
    plot_ipf_map,
    plot_ipf_xyz_maps,
    plot_kam_map,
    plot_phase_map,
    plot_property_map,
    read_ebsd_import_manifest,
    refine_orientations,
    to_orix_direction,
    to_orix_orientation,
    to_orix_plane,
    to_orix_rotation,
    to_orix_symmetry,
    validate_ebsd_import_manifest,
)
from pytex.adapters import read_ang


def make_foundation() -> tuple[ReferenceFrame, ReferenceFrame, SymmetrySpec]:
    crystal = ReferenceFrame(
        name="crystal",
        domain=FrameDomain.CRYSTAL,
        axes=("a", "b", "c"),
        handedness=Handedness.RIGHT,
    )
    specimen = ReferenceFrame(
        name="specimen",
        domain=FrameDomain.SPECIMEN,
        axes=("x", "y", "z"),
        handedness=Handedness.RIGHT,
    )
    symmetry = SymmetrySpec.from_point_group("432", reference_frame=crystal)
    return crystal, specimen, symmetry


def make_phase() -> tuple[ReferenceFrame, ReferenceFrame, Phase]:
    crystal, specimen, symmetry = make_foundation()
    lattice = Lattice(3.0, 3.0, 3.0, 90.0, 90.0, 90.0, crystal_frame=crystal)
    phase = Phase("fcc_demo", lattice=lattice, symmetry=symmetry, crystal_frame=crystal)
    return crystal, specimen, phase


def make_crystal_map() -> tuple[CrystalMap, Phase]:
    crystal, specimen, phase = make_phase()
    orientations = OrientationSet.from_euler_angles(
        np.array(
            [
                [0.0, 0.0, 0.0],
                [45.0, 0.0, 0.0],
                [0.0, 45.0, 0.0],
                [45.0, 45.0, 0.0],
            ]
        ),
        crystal_frame=crystal,
        specimen_frame=specimen,
        phase=phase,
    )
    crystal_map = CrystalMap(
        coordinates=np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
            ]
        ),
        orientations=orientations,
        map_frame=specimen,
        grid_shape=(2, 2),
        step_sizes=(1.0, 1.0),
    )
    return crystal_map, phase


def test_ipf_color_key_maps_sector_vertices_to_rgb_primaries() -> None:
    _, _, symmetry = make_foundation()
    key = IPFColorKey(
        crystal_symmetry=symmetry,
        specimen_direction=np.array([0.0, 0.0, 1.0]),
    )
    colors = key.colors_from_crystal_directions(key.sector_vertices)
    assert np.allclose(colors, np.eye(3), atol=1e-8)


def test_ipf_color_key_generates_finite_colors_from_orientations() -> None:
    crystal, specimen, symmetry = make_foundation()
    orientations = OrientationSet.from_orientations(
        [
            Orientation(
                rotation=Rotation.identity(),
                crystal_frame=crystal,
                specimen_frame=specimen,
                symmetry=symmetry,
            ),
            Orientation(
                rotation=Rotation.from_bunge_euler(35.0, 25.0, 10.0),
                crystal_frame=crystal,
                specimen_frame=specimen,
                symmetry=symmetry,
            ),
        ]
    )
    key = IPFColorKey(crystal_symmetry=symmetry, specimen_direction=np.array([0.0, 0.0, 1.0]))
    colors = key.colors_from_orientations(orientations)
    assert colors.shape == (2, 3)
    assert np.all(np.isfinite(colors))
    assert np.all((colors >= 0.0) & (colors <= 1.0))


def test_orix_orientation_adapter_round_trip_preserves_orientation_set_payload() -> None:
    crystal, specimen, phase = make_phase()
    orientations = OrientationSet.from_rodrigues(
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, np.tan(np.pi / 8.0)]], dtype=np.float64),
        crystal_frame=crystal,
        specimen_frame=specimen,
        phase=phase,
    )
    recovered = from_orix_orientation(
        to_orix_orientation(orientations),
        crystal_frame=crystal,
        specimen_frame=specimen,
        phase=phase,
    )
    assert isinstance(recovered, OrientationSet)
    assert recovered.phase == phase
    assert_allclose(recovered.as_matrices(), orientations.as_matrices(), atol=1e-8)


def test_ebsd_import_manifest_round_trip_and_validation() -> None:
    manifest = EBSDImportManifest(
        source_system="kikuchipy",
        source_file="demo.h5",
        phase_name="fcc_demo",
        point_group="m-3m",
        crystal_frame={"name": "crystal", "axis_1": "a", "axis_2": "b", "axis_3": "c"},
        specimen_frame={"name": "specimen", "axis_1": "x", "axis_2": "y", "axis_3": "z"},
        metadata={"vendor": "demo"},
    )
    payload = manifest.to_dict()
    validate_ebsd_import_manifest(payload)
    restored = EBSDImportManifest.from_dict(payload)
    assert restored.to_dict() == payload


def test_ebsd_import_manifest_requires_schema_fields() -> None:
    manifest = EBSDImportManifest(
        source_system="pyebsdindex",
        source_file="demo.h5",
        phase_name="fcc_demo",
        point_group="m-3m",
        crystal_frame={"name": "crystal", "axis_1": "a", "axis_2": "b", "axis_3": "c"},
        specimen_frame={"name": "specimen", "axis_1": "x", "axis_2": "y", "axis_3": "z"},
    ).to_dict()
    manifest.pop("phase_name")
    with pytest.raises(ValueError):
        validate_ebsd_import_manifest(manifest)


def test_normalized_ebsd_dataset_requires_phase_alignment() -> None:
    crystal, specimen, symmetry = make_foundation()
    lattice = Lattice(3.0, 3.0, 3.0, 90.0, 90.0, 90.0, crystal_frame=crystal)
    phase = Phase("fcc_demo", lattice=lattice, symmetry=symmetry, crystal_frame=crystal)
    orientations = OrientationSet.from_orientations(
        [
            Orientation(
                rotation=Rotation.identity(),
                crystal_frame=crystal,
                specimen_frame=specimen,
                symmetry=symmetry,
                phase=phase,
            )
        ]
    )
    crystal_map = CrystalMap(
        coordinates=np.array([[0.0, 0.0]]),
        orientations=orientations,
        map_frame=specimen,
    )
    manifest = EBSDImportManifest(
        source_system="kikuchipy",
        source_file="demo.h5",
        phase_name="fcc_demo",
        point_group="m-3m",
        crystal_frame={"name": "crystal", "axis_1": "a", "axis_2": "b", "axis_3": "c"},
        specimen_frame={"name": "specimen", "axis_1": "x", "axis_2": "y", "axis_3": "z"},
    )
    dataset = NormalizedEBSDDataset(crystal_map=crystal_map, manifest=manifest)
    assert dataset.manifest.phase_name == "fcc_demo"


def test_manifest_schema_file_matches_stable_identifiers() -> None:
    schema_path = manifest_schema_path()
    assert schema_path == Path("schemas/ebsd_import_manifest.schema.json").resolve()
    payload = json.loads(schema_path.read_text(encoding="utf-8"))
    assert payload["$id"] == "pytex.ebsd_import_manifest"
    assert payload["properties"]["schema_version"]["const"] == "1.0.0"


def test_ebsd_import_manifest_can_round_trip_through_json_file(tmp_path: Path) -> None:
    manifest = EBSDImportManifest(
        source_system="kikuchipy",
        source_file="demo.h5",
        phase_name="fcc_demo",
        point_group="m-3m",
        crystal_frame={"name": "crystal", "axis_1": "a", "axis_2": "b", "axis_3": "c"},
        specimen_frame={"name": "specimen", "axis_1": "x", "axis_2": "y", "axis_3": "z"},
    )
    manifest_path = tmp_path / "manifest.json"
    manifest.write_json(manifest_path)
    restored = read_ebsd_import_manifest(manifest_path)
    assert restored.to_dict() == manifest.to_dict()


def test_normalize_kikuchipy_payload_builds_normalized_dataset() -> None:
    crystal, specimen, symmetry = make_foundation()
    payload = {
        "coordinates": np.array([[0.0, 0.0], [1.0, 0.0]]),
        "euler_angles_deg": np.array([[0.0, 0.0, 0.0], [10.0, 20.0, 30.0]]),
        "point_group": symmetry.point_group,
        "phase_name": "fcc_demo",
        "grid_shape": (1, 2),
        "step_sizes": (1.0, 1.0),
    }
    dataset = normalize_kikuchipy_payload(
        payload,
        crystal_frame=crystal,
        specimen_frame=specimen,
        map_frame=specimen,
    )
    assert isinstance(dataset, NormalizedEBSDDataset)
    assert dataset.manifest.source_system == "kikuchipy"
    assert len(dataset.crystal_map.orientations) == 2


def test_normalize_kikuchipy_payload_preserves_multiphase_assignments() -> None:
    crystal, specimen, _ = make_foundation()
    lattice_a = Lattice(3.0, 3.0, 3.0, 90.0, 90.0, 90.0, crystal_frame=crystal)
    lattice_b = Lattice(2.9, 2.9, 2.9, 90.0, 90.0, 90.0, crystal_frame=crystal)
    phase_a = Phase(
        "fcc_demo",
        lattice=lattice_a,
        symmetry=SymmetrySpec.from_point_group("m-3m", reference_frame=crystal),
        crystal_frame=crystal,
    )
    phase_b = Phase(
        "bcc_demo",
        lattice=lattice_b,
        symmetry=SymmetrySpec.from_point_group("m-3m", reference_frame=crystal),
        crystal_frame=crystal,
    )
    payload = {
        "coordinates": np.array([[0.0, 0.0], [1.0, 0.0]]),
        "euler_angles_deg": np.array([[0.0, 0.0, 0.0], [10.0, 20.0, 30.0]]),
        "phases": (
            {"phase_id": "0", "name": phase_a.name, "point_group": phase_a.symmetry.point_group},
            {"phase_id": "1", "name": phase_b.name, "point_group": phase_b.symmetry.point_group},
        ),
        "phase_ids": np.array([0, 1], dtype=np.int64),
        "grid_shape": (1, 2),
        "step_sizes": (1.0, 1.0),
    }
    dataset = normalize_kikuchipy_payload(
        payload,
        crystal_frame=crystal,
        specimen_frame=specimen,
        map_frame=specimen,
        phases={0: phase_a, 1: phase_b},
    )
    assert dataset.crystal_map.is_multiphase
    assert dataset.crystal_map.phase_summary() == {"fcc_demo": 1, "bcc_demo": 1}
    assert {phase["name"] for phase in dataset.manifest.phases} == {"fcc_demo", "bcc_demo"}


def test_normalize_pyebsdindex_payload_accepts_vendor_angle_key() -> None:
    crystal, specimen, symmetry = make_foundation()
    payload = {
        "coordinates": np.array([[0.0, 0.0]]),
        "phi1_Phi_phi2_deg": np.array([[5.0, 10.0, 15.0]]),
        "point_group": symmetry.point_group,
        "phase_name": "fcc_demo",
    }
    dataset = normalize_pyebsdindex_payload(
        payload,
        crystal_frame=crystal,
        specimen_frame=specimen,
        map_frame=specimen,
    )
    assert dataset.manifest.source_system == "pyebsdindex"
    assert len(dataset.crystal_map.orientations) == 1


def test_normalize_kikuchipy_dataset_extracts_from_object_bridge() -> None:
    crystal, specimen, symmetry = make_foundation()

    class Rotations:
        def __init__(self) -> None:
            self.euler_angles_deg = np.array([[0.0, 0.0, 0.0], [5.0, 10.0, 15.0]])

    class PhaseStub:
        def __init__(self) -> None:
            self.name = "fcc_demo"
            self.point_group = symmetry.point_group

    class XMapStub:
        def __init__(self) -> None:
            self.coordinates = np.array([[0.0, 0.0], [1.0, 0.0]])
            self.rotations = Rotations()
            self.phase = PhaseStub()
            self.grid_shape = (1, 2)
            self.step_sizes = (1.0, 1.0)
            self.source_file = "demo.h5"
            self.metadata = {"vendor": "stub"}

    class KikuchiPyDatasetStub:
        def __init__(self) -> None:
            self.xmap = XMapStub()

    dataset = normalize_kikuchipy_dataset(
        KikuchiPyDatasetStub(),
        crystal_frame=crystal,
        specimen_frame=specimen,
        map_frame=specimen,
    )
    assert dataset.manifest.source_system == "kikuchipy"
    assert dataset.manifest.source_file == "demo.h5"
    assert len(dataset.crystal_map.orientations) == 2


def test_normalize_pyebsdindex_result_extracts_from_object_bridge() -> None:
    crystal, specimen, symmetry = make_foundation()

    class PhaseStub:
        def __init__(self) -> None:
            self.name = "fcc_demo"
            self.point_group = symmetry.point_group

    class ScanStub:
        def __init__(self) -> None:
            self.coordinates = np.array([[0.0, 0.0]])
            self.phi1_Phi_phi2_deg = np.array([[10.0, 20.0, 30.0]])
            self.phase = PhaseStub()
            self.source_file = "scan.ang"

    class PyEBSDIndexResultStub:
        def __init__(self) -> None:
            self.scan = ScanStub()

    dataset = normalize_pyebsdindex_result(
        PyEBSDIndexResultStub(),
        crystal_frame=crystal,
        specimen_frame=specimen,
        map_frame=specimen,
    )
    assert dataset.manifest.source_system == "pyebsdindex"
    assert dataset.manifest.source_file == "scan.ang"
    assert len(dataset.crystal_map.orientations) == 1


def test_crystal_map_texture_methods_build_odf_pf_and_ipf() -> None:
    crystal_map, phase = make_crystal_map()
    odf = crystal_map.to_odf(weights=[4.0, 3.0, 2.0, 1.0])
    pole_figure = crystal_map.pole_figure(np.array([1, 0, 0]))
    inverse_pole_figure = crystal_map.inverse_pole_figure("z")
    report = crystal_map.texture_report(
        poles=[np.array([1, 0, 0])],
        sample_directions=("x", "z"),
        plot=True,
    )
    assert odf.orientations.phase == phase
    assert pole_figure.pole.phase == phase
    assert inverse_pole_figure.crystal_frame == phase.crystal_frame
    assert isinstance(report, TextureReport)
    assert len(report.pole_figures) == 1
    assert len(report.inverse_pole_figures) == 2
    assert report.odf_figure is not None
    for figure in (*report.pole_figure_figures, *report.inverse_pole_figure_figures):
        assert figure is not None


def test_plot_ipf_map_and_kam_map_return_matplotlib_figures() -> None:
    crystal_map, _ = make_crystal_map()
    ipf_figure = plot_ipf_map(crystal_map, direction="z")
    kam_figure = plot_kam_map(crystal_map)
    assert ipf_figure.axes[0].get_title() == "IPF Map (z)"
    assert kam_figure.axes[0].get_title() == "Kernel Average Misorientation"


def test_plot_property_map_returns_figure_with_colorbar() -> None:
    crystal_map, _ = make_crystal_map()
    crystal_map = crystal_map.with_properties(
        {"image_quality": np.array([60.0, 55.0, 50.0, 45.0])}
    )
    figure = plot_property_map(crystal_map, "image_quality")
    assert figure.axes[0].get_title() == "Property Map (image_quality)"
    # a colorbar axis is added alongside the map axis
    assert len(figure.axes) == 2


def test_plot_phase_map_returns_figure_with_legend() -> None:
    crystal_map, _ = make_crystal_map()
    figure = plot_phase_map(crystal_map)
    assert figure.axes[0].get_title() == "Phase Map"
    legend = figure.axes[0].get_legend()
    assert legend is not None


def test_plot_phase_map_uses_okabe_ito_identity_palette() -> None:
    from matplotlib.colors import to_hex

    from pytex.plotting.colormaps import OKABE_ITO_COLORS

    crystal_map, _ = make_crystal_map()
    figure = plot_phase_map(crystal_map)
    legend = figure.axes[0].get_legend()
    patch_colors = [to_hex(patch.get_facecolor()) for patch in legend.get_patches()]
    assert patch_colors == [color.lower() for color in OKABE_ITO_COLORS[: len(patch_colors)]]


def test_plot_kam_map_defaults_to_pytex_misorientation_ramp() -> None:
    crystal_map, _ = make_crystal_map()
    figure = plot_kam_map(crystal_map)
    assert figure.axes[0].images[0].get_cmap().name == "pytex.misorientation"


@pytest.mark.parametrize(
    ("regular", "threshold", "expected"),
    [
        (True, None, [0, 0, 1, 2, 1, 10, 20]),
        (True, 5.0, [0, 0, 1, 2, 1, 0, np.nan]),
        (True, 5.0, [np.nan, np.nan]),
        (False, 5.0, [0, 0, 2, 2, np.nan, np.nan, np.nan]),
        (False, 5.0, [np.nan, np.nan, np.nan]),
    ],
    ids=["dense-defined", "dense-partial", "dense-undefined", "sparse-partial", "sparse-undefined"],
)
def test_plot_kam_map_masks_undefined_values_in_saved_figures(
    tmp_path: Path, regular: bool, threshold: float | None, expected: list[float]
) -> None:
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from PIL import Image

    fixture = Path(__file__).parents[2] / "fixtures" / "ebsd" / "synthetic_masked_kam.ang"
    crystal_map = read_ang(fixture).crystal_map
    valid = np.isfinite(expected)
    if not np.any(valid):
        keep = [8, 9] if regular else [6, 8, 9]
        crystal_map = crystal_map.select_points(np.isin(crystal_map.coordinates[:, 0], keep))
    if regular:
        x = np.arange(len(expected), dtype=float)
        crystal_map = replace(
            crystal_map,
            coordinates=np.column_stack((x, np.zeros_like(x))),
            grid_shape=(1, len(expected)),
        )

    figure = plot_kam_map(
        crystal_map,
        threshold_deg=threshold,
        style_overrides={"common": {"figure": {"grid_alpha": 0.0}}},
    )
    try:
        axes = figure.axes[0]
        artist = axes.images[0] if regular else axes.collections[0]
        values = artist.get_array().ravel()
        np.testing.assert_array_equal(np.ma.getmaskarray(values), ~valid)
        assert_allclose(values[valid], np.asarray(expected)[valid], atol=1e-6)
        if not regular:
            assert_allclose(artist.get_offsets(), crystal_map.coordinates)
            assert axes.get_ylim() == pytest.approx((-0.5, 0.5))
        assert len(figure.axes) == 1 + int(np.any(valid))

        png = tmp_path / "kam.png"
        figure.savefig(png, dpi=figure.dpi)
        with Image.open(png) as loaded:
            rgb = np.asarray(loaded.convert("RGB"))
        locations = axes.transData.transform(crystal_map.coordinates).astype(int)
        pixels = rgb[rgb.shape[0] - 1 - locations[:, 1], locations[:, 0]]
        # The saved image retains the bad-data swatch at every undefined point.
        if not np.all(valid):
            missing = np.rint(np.asarray(artist.cmap.get_bad()[:3]) * 255).astype(int)
            assert_allclose(pixels[~valid], np.broadcast_to(missing, pixels[~valid].shape), atol=1)
            assert not np.any(np.all(pixels[valid] == missing, axis=1))
        if np.any(valid):
            zero_index = expected.index(0)
            assert not np.array_equal(pixels[zero_index], pixels[np.nanargmax(expected)])
            if not regular:
                x, y = locations[zero_index]
                y = rgb.shape[0] - 1 - y
                marker = rgb[y - 12 : y + 13, x - 12 : x + 13]
                assert np.any(marker < 80)  # The outline keeps white zero visible on paper.

        svg = tmp_path / "kam.svg"
        with mpl.rc_context({"svg.fonttype": "none"}):
            figure.savefig(svg)
        saved = svg.read_text(encoding="utf-8")
        assert ("KAM (deg)" in saved) == np.any(valid)
        assert ("No admissible neighbours" in saved) == (not np.all(valid))
    finally:
        plt.close(figure)


def test_map_plots_accept_scale_bar() -> None:
    crystal_map, _ = make_crystal_map()
    figure = plot_kam_map(crystal_map, scale_bar=1.0)
    assert len(figure.axes[0].artists) == 1
    figure = plot_phase_map(crystal_map, scale_bar=1.0)
    assert len(figure.axes[0].artists) == 1


def test_plot_ipf_xyz_maps_returns_three_panels() -> None:
    crystal_map, _ = make_crystal_map()
    figure = plot_ipf_xyz_maps(crystal_map)
    titles = [axis.get_title() for axis in figure.axes]
    assert "IPF Map (x)" in titles
    assert "IPF Map (y)" in titles
    assert "IPF Map (z)" in titles


def test_orix_rotation_and_orientation_adapters_round_trip() -> None:
    crystal_map, phase = make_crystal_map()
    orix_rotation = to_orix_rotation(crystal_map.orientations.as_rotation_set())
    recovered_rotation = from_orix_rotation(orix_rotation)
    assert isinstance(recovered_rotation, RotationSet)
    assert np.allclose(recovered_rotation.as_matrices(), crystal_map.orientations.as_matrices())
    orix_orientation = to_orix_orientation(crystal_map.orientations)
    recovered_orientation = from_orix_orientation(
        orix_orientation,
        crystal_frame=phase.crystal_frame,
        specimen_frame=crystal_map.orientations.specimen_frame,
        phase=phase,
    )
    assert isinstance(recovered_orientation, OrientationSet)
    assert np.allclose(recovered_orientation.as_matrices(), crystal_map.orientations.as_matrices())
    recovered_symmetry = from_orix_symmetry(
        to_orix_symmetry(phase.symmetry),
        reference_frame=phase.crystal_frame,
    )
    assert recovered_symmetry.proper_point_group == phase.symmetry.proper_point_group
    plane = crystal_map.pole_figure(np.array([1, 0, 0])).pole
    orix_plane = to_orix_plane(plane)
    recovered_plane = plane_from_orix_miller(orix_plane, phase=phase)
    direction = CrystalDirection([1.0, 0.0, 0.0], phase=phase)
    orix_direction = to_orix_direction(direction)
    recovered_direction = direction_from_orix_miller(orix_direction, phase=phase)
    assert np.array_equal(recovered_plane.miller.indices, plane.miller.indices)
    assert np.allclose(recovered_direction.coordinates, direction.coordinates)


def test_orix_orientation_adapters_preserve_physical_axes() -> None:
    from orix.quaternion import Orientation as OrixOrientation

    crystal, specimen, _ = make_foundation()
    crystal_to_specimen = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    basis_x = [1., 0., 0.]
    orix_default = OrixOrientation.from_euler([90., 0., 0.], degrees=True)
    recovered = from_orix_orientation(
        orix_default, crystal_frame=crystal, specimen_frame=specimen,
    )
    assert isinstance(recovered, Orientation)
    assert_allclose(recovered.as_matrix() @ basis_x, [0., 1., 0.], atol=1e-12)

    pytex_orientation = Orientation.from_matrix(
        crystal_to_specimen, crystal_frame=crystal, specimen_frame=specimen,
    )
    assert_allclose(
        to_orix_orientation(pytex_orientation).to_matrix()[0] @ basis_x,
        [0., -1., 0.],
        atol=1e-12,
    )

    alternate = OrixOrientation.from_euler(
        [[90., 0., 0.], [270., 0., 0.]], direction="crystal2lab", degrees=True,
    )
    recovered_batch = from_orix_orientation(
        alternate, crystal_frame=crystal, specimen_frame=specimen, direction="crystal2lab",
    )
    assert isinstance(recovered_batch, OrientationSet)
    assert_allclose(
        recovered_batch.as_matrices() @ basis_x, [[0., 1., 0.], [0., -1., 0.]], atol=1e-12,
    )
    assert_allclose(
        to_orix_orientation(recovered_batch, direction="crystal2lab").to_matrix() @ basis_x,
        [[0., 1., 0.], [0., -1., 0.]],
        atol=1e-12,
    )


@pytest.mark.parametrize("with_unindexed", [False, True])
def test_normalize_ebsd_reads_real_orix_map(with_unindexed: bool) -> None:
    from orix.crystal_map import CrystalMap as OrixCrystalMap
    from orix.crystal_map import Phase as OrixPhase
    from orix.crystal_map import PhaseList
    from orix.quaternion import Rotation as OrixRotation

    crystal, specimen, phase = make_phase()
    xmap = OrixCrystalMap(
        rotations=OrixRotation.from_euler(
            [[90, 0, 0], [270, 0, 0], [0, 0, 0], [0, 0, 0]], degrees=True,
        ),
        phase_id=np.array([3, 7, -1 if with_unindexed else 3, 7]),
        x=np.array([0., 2., 0., 2.]),
        y=np.array([0., 0., 3., 3.]),
        phase_list=PhaseList(
            phases=[
                OrixPhase(name=phase.name, point_group="432"),
                OrixPhase(name="titanium", point_group="6/mmm"),
            ],
            ids=[3, 7],
        ),
        scan_unit="um",
    )

    dataset = normalize_ebsd(xmap, frames=(crystal, specimen, specimen), phases={3: phase})
    crystal_map = dataset.crystal_map
    expected_ids = [3, 7, 7] if with_unindexed else [3, 7, 3, 7]
    assert crystal_map.phase_ids.tolist() == expected_ids
    assert [entry.phase_id for entry in crystal_map.phase_entries] == [3, 7]
    assert crystal_map.phase_entry_for_index(0).phase == phase
    assert crystal_map.phase_entry_for_index(1).symmetry.point_group == "6/mmm"
    assert_allclose(
        crystal_map.orientations.as_matrices()[:2] @ [1, 0, 0],
        [[0, 1, 0], [0, -1, 0]],
        atol=1e-12,
    )
    assert crystal_map.grid_shape == (None if with_unindexed else (2, 2))
    assert crystal_map.step_sizes == (2., 3.)
    assert_allclose(crystal_map.select_phase(7).coordinates, [[2, 0], [2, 3]])
    assert dataset.manifest.metadata["scan_unit"] == "um"
    assert dataset.manifest.metadata["dropped_unindexed_points"] == str(int(with_unindexed))



def _cubic_phase(name: str, a: float, crystal: ReferenceFrame, point_group: str = "m-3m") -> Phase:
    return Phase(
        name,
        lattice=Lattice(a, a, a, 90.0, 90.0, 90.0, crystal_frame=crystal),
        symmetry=SymmetrySpec.from_point_group(point_group, reference_frame=crystal),
        crystal_frame=crystal,
    )


def _two_phase_orix_map(ids: tuple[int, int], names: tuple[str, str]) -> object:
    from orix.crystal_map import CrystalMap as OrixCrystalMap
    from orix.crystal_map import Phase as OrixPhase
    from orix.crystal_map import PhaseList
    from orix.quaternion import Rotation as OrixRotation

    return OrixCrystalMap(
        rotations=OrixRotation.identity(4),
        phase_id=np.array([ids[0], ids[0], ids[1], ids[1]]),
        x=np.array([0.0, 1.0, 2.0, 3.0]),
        phase_list=PhaseList(
            phases=[OrixPhase(name=name, point_group="m-3m") for name in names],
            ids=list(ids),
        ),
    )


def test_phase_list_binds_orix_phases_by_name_not_position() -> None:
    # orix numbers Fe 0 and Ni 1; the caller lists Ni first. List positions are
    # not phase IDs, so each lattice must reach the points of its own name.
    crystal, specimen, _ = make_foundation()
    nickel, iron = _cubic_phase("Ni", 3.52, crystal), _cubic_phase("Fe", 2.87, crystal)
    xmap = _two_phase_orix_map((0, 1), ("Fe", "Ni"))
    crystal_map = normalize_ebsd(
        xmap, frames=(crystal, specimen, specimen), phases=[nickel, iron]
    ).crystal_map
    assert crystal_map.phase_entry_for_index(0).phase is iron
    assert crystal_map.phase_entry_for_index(2).phase is nickel


def test_explicit_phase_id_binding_keeps_the_file_name_as_an_alias() -> None:
    crystal, specimen, _ = make_foundation()
    nickel = _cubic_phase("nickel", 3.52, crystal)
    xmap = _two_phase_orix_map((3, 7), ("Ni", "Fe"))
    dataset = normalize_ebsd(xmap, frames=(crystal, specimen, specimen), phases={3: nickel})
    entry = dataset.crystal_map.phase_entry_for_index(0)
    assert entry.phase is nickel and entry.name == "nickel" and entry.aliases == ("Ni",)
    assert len(dataset.crystal_map.select_phase("Ni").coordinates) == 2
    assert dataset.crystal_map.phase_entry_for_index(2).phase is None
    assert [phase["name"] for phase in dataset.manifest.phases] == ["nickel", "Fe"]
    assert dataset.source_phase_aliases == ("Ni",)


def test_a_supplied_phase_that_matches_no_orix_phase_is_rejected() -> None:
    crystal, specimen, _ = make_foundation()
    xmap = _two_phase_orix_map((3, 7), ("Ni", "Fe"))
    with pytest.raises(ValueError, match=r"match no kikuchipy phase entry.*3: 'Ni'"):
        normalize_ebsd(
            xmap,
            frames=(crystal, specimen, specimen),
            phases=[_cubic_phase("nickel", 3.52, crystal)],
        )
    with pytest.raises(ValueError, match="match no kikuchipy phase entry"):
        normalize_ebsd(
            xmap, frames=(crystal, specimen, specimen), phase=_cubic_phase("Cu", 3.61, crystal)
        )


def test_a_sole_supplied_phase_binds_a_single_phase_orix_map_under_another_name() -> None:
    from orix.crystal_map import CrystalMap as OrixCrystalMap
    from orix.crystal_map import Phase as OrixPhase
    from orix.crystal_map import PhaseList
    from orix.quaternion import Rotation as OrixRotation

    crystal, specimen, _ = make_foundation()
    nickel = _cubic_phase("nickel", 3.52, crystal)
    xmap = OrixCrystalMap(
        rotations=OrixRotation.identity(2),
        phase_id=np.array([3, 3]),
        x=np.array([0.0, 1.0]),
        phase_list=PhaseList(phases=[OrixPhase(name="Ni", point_group="432")], ids=[3]),
    )
    dataset = normalize_ebsd(xmap, frames=(crystal, specimen, specimen), phase=nickel)
    crystal_map = dataset.crystal_map
    assert crystal_map.phase_entry_for_index(1).phase is nickel
    assert crystal_map.phase_ids.tolist() == [3, 3]


def test_a_supplied_phase_with_another_laue_class_is_rejected() -> None:
    crystal, specimen, _ = make_foundation()
    titanium = Phase(
        "Ni",
        lattice=Lattice(2.95, 2.95, 4.68, 90.0, 90.0, 120.0, crystal_frame=crystal),
        symmetry=SymmetrySpec.from_point_group("6/mmm", reference_frame=crystal),
        crystal_frame=crystal,
    )
    xmap = _two_phase_orix_map((3, 7), ("Ni", "Fe"))
    with pytest.raises(ValueError, match=r"Laue class 6/mmm.*Laue class m-3m"):
        normalize_ebsd(xmap, frames=(crystal, specimen, specimen), phases=[titanium])


def test_vendor_payload_phase_list_binds_by_name_not_position() -> None:
    crystal, specimen, _ = make_foundation()
    nickel, iron = _cubic_phase("Ni", 3.52, crystal), _cubic_phase("Fe", 2.87, crystal)
    payload = {
        "coordinates": [[0.0, 0.0], [1.0, 0.0]],
        "euler_angles_deg": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
        "phase_ids": [0, 1],
        "phases": [
            {"phase_id": 0, "name": "Fe", "point_group": "m-3m"},
            {"phase_id": 1, "name": "Ni", "point_group": "m-3m"},
        ],
    }
    crystal_map = normalize_kikuchipy_payload(
        payload,
        crystal_frame=crystal,
        specimen_frame=specimen,
        map_frame=specimen,
        phases=[nickel, iron],
    ).crystal_map
    assert crystal_map.phase_entry_for_index(0).phase is iron
    assert crystal_map.phase_entry_for_index(1).phase is nickel


def test_normalize_ebsd_keeps_the_best_of_several_rotations_per_point() -> None:
    # Dictionary indexing stores the best matches per point, best first.
    from orix.crystal_map import CrystalMap as OrixCrystalMap
    from orix.crystal_map import Phase as OrixPhase
    from orix.crystal_map import PhaseList
    from orix.quaternion import Rotation as OrixRotation

    crystal, specimen, phase = make_phase()
    best_and_runner_up = OrixRotation.from_euler(
        [[[90, 0, 0], [0, 0, 0]], [[270, 0, 0], [45, 0, 0]]], degrees=True
    )
    xmap = OrixCrystalMap(
        rotations=best_and_runner_up,
        phase_id=np.array([0, 0]),
        x=np.array([0.0, 1.0]),
        phase_list=PhaseList(phases=[OrixPhase(name=phase.name, point_group="432")], ids=[0]),
    )
    assert xmap.rotations_per_point == 2
    dataset = normalize_ebsd(xmap, frames=(crystal, specimen, specimen), phase=phase)
    assert_allclose(
        dataset.crystal_map.orientations.as_matrices() @ [1.0, 0.0, 0.0],
        [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]],
        atol=1e-12,
    )
    assert dataset.manifest.metadata["rotations_per_point"] == "2"
    assert dataset.manifest.metadata["retained_rotation"] == "first (best-ranked) per point"

def test_kikuchipy_workflow_wrappers_normalize_hough_and_refinement_results() -> None:
    crystal, specimen, phase = make_phase()

    class XMapStub:
        def __init__(self, quaternions: np.ndarray, *, source_file: str) -> None:
            self.rotations = quaternions
            self.x = np.array([0.0, 1.0], dtype=np.float64)
            self.y = np.array([0.0, 0.0], dtype=np.float64)
            self.shape = (1, 2)
            self.dx = 1.0
            self.dy = 1.0
            self.source_file = source_file

    indexed_xmap = XMapStub(
        np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.92387953, 0.0, 0.0, 0.38268343],
            ]
        ),
        source_file="indexed.h5",
    )
    refined_xmap = XMapStub(
        np.array(
            [
                [0.98078528, 0.0, 0.0, 0.19509032],
                [0.92387953, 0.0, 0.0, 0.38268343],
            ]
        ),
        source_file="refined.h5",
    )

    class SignalStub:
        def __init__(self) -> None:
            self.xmap = indexed_xmap

        def hough_indexing(
            self,
            phase_list: object,
            indexer: object,
            **kwargs: object,
        ) -> tuple[object, np.ndarray, np.ndarray]:
            del phase_list, indexer, kwargs
            return indexed_xmap, np.array([1.0]), np.array([2.0])

        def refine_orientation(self, xmap: object, **kwargs: object) -> object:
            del xmap, kwargs
            return refined_xmap

    signal = SignalStub()
    dataset = normalize_ebsd(
        signal,
        frames=(crystal, specimen, specimen),
        phase=phase,
    )
    assert dataset.manifest.phase_name == phase.name
    assert_allclose(
        dataset.crystal_map.orientations.as_matrices()[1] @ [1, 0, 0],
        [np.sqrt(0.5), np.sqrt(0.5), 0],
        atol=1e-8,
    )
    result = index_hough(
        signal,
        phase_list=object(),
        indexer=object(),
        frames=(crystal, specimen, specimen),
        phase=phase,
    )
    assert isinstance(result, KikuchiPyWorkflowResult)
    assert result.index_data is not None
    assert result.band_data is not None
    refined = refine_orientations(
        signal,
        result,
        frames=(crystal, specimen, specimen),
        phase=phase,
        detector=object(),
        master_pattern=object(),
        energy=20.0,
    )
    assert refined.dataset.manifest.metadata["workflow"] == "orientation_refinement"
    assert not np.allclose(
        refined.dataset.crystal_map.orientations.quaternions,
        result.dataset.crystal_map.orientations.quaternions,
    )
