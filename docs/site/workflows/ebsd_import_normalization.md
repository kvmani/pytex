# EBSD: Import Normalization And Manifests

PyTex now treats EBSD normalization as a stable semantic contract rather than an ad hoc adapter
step.

## Stable Surfaces

- `EBSDImportManifest`
- `NormalizedEBSDDataset`
- `CrystalMapPhase`
- `normalize_kikuchipy_payload(...)`
- `normalize_kikuchipy_dataset(...)`
- `normalize_pyebsdindex_payload(...)`
- `normalize_pyebsdindex_result(...)`
- `normalize_ebsd(...)`

## What The Normalized Surface Preserves

- source system and source file identity
- crystal, specimen, and map frame declarations
- orientation convention and angle unit
- phase declarations, including multiphase tables when present
- per-point phase identifiers for multiphase crystal maps
- reproducible manifest IO through stable JSON schemas

## Missing Observations In EDAX/TSL ANG

`read_ang` expects the EDAX/TSL column layout. When the confidence index (CI)
column is present, exactly `-1` marks an unindexed row and `-2` marks a
skipped row. Both are omitted from the orientation map. In a single-phase
scan, phase zero can identify a valid orientation, and a TSL-compatible
export can also use phase one. The confidence value supplies the missing-point
mask in either case. Zero confidence is retained as measured. If the CI
column is absent, the sole declared phase is assigned to the rows without
inferring an unindexed mask from phase codes or angles. The same confidence
sentinels apply on multiphase scans, which additionally require a declared
phase ID. See [Wright and De Graef, *International Tables for Crystallography*, §9.2.1](https://onlinelibrary.wiley.com/iucr/itc/Cc/wf5160/)
and the [orix 0.15.0 ANG writer](https://github.com/pyxem/orix/blob/v0.15.0/orix/io/plugins/ang.py#L510-L543).

The manifest and serialized map provenance report all omitted rows in
`dropped_unindexed_points` and the skipped subset in
`dropped_skipped_points`. Retained coordinates and property arrays describe
the observed points. Unrecognized ANG column layouts require their own
format interpretation.

### Workbench ANG map exports

Use **JSON** on the workbench map result to archive the observed crystal
map alongside its analysis. The export stores a canonical CrystalMap
under `data.crystal_map`. It contains the acquisition coordinates,
sampling steps, orientations, phase assignments, scalar properties and
provenance. The source identifier is the uploaded filename. You can reload
the object with `from_json_contract(result["data"]["crystal_map"])` and
rebuild the observed neighbour graph with `neighbor_graph()`.

The layout of a staggered preview includes empty raster cells between
measurements and where pixels were omitted. Its PNG is that display
raster. CSV carries the grain table. Use the JSON result for the observed
crystal map and keep the original ANG file for the source text.

## What Is Verified Today

The current validation surface checks three different things separately:

- manifest schema stability and JSON round-trips
- payload normalization into canonical PyTex frames, phases, and crystal-map semantics
- downstream EBSD-to-texture behavior such as phase-aware ODF, PF, and IPF extraction

The highest-signal executable coverage currently lives in:

- `tests/unit/test_plotting_and_adapters.py`
- `tests/integration/test_cli_and_optional_adapters.py`
- {doc}`../validation/index`

## Single-Phase Example

```python
from pytex import EBSDImportManifest

manifest = EBSDImportManifest(
    source_system="kikuchipy",
    source_file="indexed.h5",
    phase_name="fcc_demo",
    point_group="m-3m",
    crystal_frame={"name": "crystal", "axis_1": "a", "axis_2": "b", "axis_3": "c"},
    specimen_frame={"name": "specimen", "axis_1": "x", "axis_2": "y", "axis_3": "z"},
)
```

## Multiphase Example

When the incoming dataset carries an ORIX or KikuchiPy phase table plus per-point `phase_id`
values, PyTex preserves that structure explicitly.

```python
dataset = normalize_ebsd(
    ebsd_signal,
    frames=(crystal_frame, specimen_frame, map_frame),
    phases={
        1: ferrite_phase,
        2: austenite_phase,
    },
)

summary = dataset.crystal_map.phase_summary()
alpha_map = dataset.crystal_map.select_phase("ferrite")
```

The normalized crystal map remains one object, but texture extraction from a multiphase map
requires an explicit phase selector so PyTex never mixes phase populations silently.

## Experiment And Transformation Manifests

Normalized EBSD datasets can now feed the broader manifest family directly:

- `dataset.write_manifest_json(...)`
- `dataset.crystal_map.to_experiment_manifest(...)`
- phase-resolved acquisition context carried into `ExperimentManifest`

## Current Limits

- detector-pattern semantics are still outside the normalized EBSD dataset contract
- live dependency-pinned integration tests against specific KikuchiPy releases remain ahead
- per-point confidence weighting is not yet part of graph construction or segmentation
- ORIX and KikuchiPy bridge coverage is strongest at the canonicalization boundary, not yet as a
  broad package-version compatibility matrix

## Interpretation Rule

The scan readers attach provenance to the normalized map as well as returning
the import manifest. Use `write_json_contract(scan.crystal_map, path)` to
export the map geometry, phase assignments and source provenance together,
and `read_json_contract(path)` to restore them.

Treat `normalize_ebsd(...)` as the point where PyTex fixes scientific meaning, not as a guarantee
that every source-system nuance has been preserved or validated. If a workflow depends on
vendor-specific metadata, detector calibration state, or package-version-specific behavior, record
that dependency explicitly and add validation before treating it as stable.

## Euler Frame And Symmetry Policy

The scan readers (`read_ang`, `read_ctf`, `read_oh5`) take the Bunge angles exactly as the vendor
wrote them, in the vendor's own specimen frame, and record that in the manifest metadata
(`frame_policy: vendor specimen frame, no axis remapping applied`). They do not apply MTEX's
`convertEuler2SpatialReferenceFrame` or any other rotation between the Euler frame and the map
axes, because that rotation depends on how the instrument and the software were set up, which the
file does not state. Where it matters - an IPF map read against the map axes, a boundary trace, a
Schmid factor - declare the relationship with a `FrameTransform` (below); orix reads these files the
same way, without remapping.

Each phase's symmetry is the point group the file states, in its setting: EDAX code `2` is
monoclinic with `c` unique and code `20` with `b` unique (`12/m1`); an Oxford `.ctf` Laue code 2
takes its unique axis from the phase record's cell angles. A phase you supply in place of the file's
must have the same Laue class, and its own point group then governs orientation reduction. For a
non-centrosymmetric phase (`6mm`, `-43m`) that is the rotation group of the point group, as in
orix and MTEX, although a Kikuchi pattern, being nearly centrosymmetric, determines the orientation
only up to the rotations of the Laue class: two grains related by one of the extra rotations
(a two-fold normal to `c` in wurtzite) read as distinct orientations. Supply the Laue-class phase
when the scan should be treated at the resolution the patterns have.

## Declaring A Vendor Axis Convention

Vendors disagree about which specimen axis is called what, and hand-writing the permutation matrix
is where sign errors enter. State the convention in words instead:

```python
from pytex import FrameTransform, sample_frame, specimen_frame

transform = FrameTransform.from_axis_correspondence(
    specimen_frame(), sample_frame(), {"x": "TD", "y": "-RD", "z": "ND"}
)
print(transform.describe())
```

The declaration fixes component semantics — in its own coordinates a frame's axis `i` is the basis
vector `e_i`, so "source axis `i` is target axis `j`" gives a signed permutation matrix. An odd
permutation without a compensating sign flip would be a mirror rather than a rotation, and is
rejected instead of silently inverting your chirality.

When a workflow relates more than two frames, register the transforms in a `FrameGraph` and ask for
the pair you need; it composes the shortest declared chain. PyTex deliberately keeps the map frame
distinct from the specimen frame: they coincide only when a workflow declares that relationship.

See {doc}`../architecture/reference_frame_foundation`.

## Related Material

- {doc}`ebsd_kam`
- {doc}`ebsd_grains`
- {doc}`ebsd_to_texture_outputs`
- {doc}`orix_kikuchipy_interop`
- [../../../schemas/ebsd_import_manifest.schema.json](../../../schemas/ebsd_import_manifest.schema.json)
