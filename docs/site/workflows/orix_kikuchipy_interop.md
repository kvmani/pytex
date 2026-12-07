# orix And KikuchiPy Interoperability

PyTex keeps ORIX and KikuchiPy behind adapters so external-tool semantics do not leak into the
stable public model.

## What Is Executable Today

The current hardening phase treats this workflow as a narrow interoperability boundary, not as a
claim that PyTex is a drop-in replacement for either external package.

Today PyTex explicitly supports:

- Miller plane and direction transfer through dedicated ORIX adapter helpers
- scalar-first quaternion transfer for rotations and orientations
- point-group and phase preservation at the adapter boundary
- multiphase crystal-map normalization when the incoming payload exposes a phase table plus
  per-point `phase_id` values

These paths are covered by executable tests in:

- `tests/unit/test_orix_miller_adapter.py`
- `tests/unit/test_plotting_and_adapters.py`
- `tests/integration/test_cli_and_optional_adapters.py`

## What PyTex Preserves

- the owning `Phase`
- the phase symmetry and crystal frame
- scalar-first quaternion ordering `(w, x, y, z)`
- crystallographer reciprocal-space convention with no `2π`
- explicit phase tables and `phase_id` arrays for multiphase crystal maps

## Miller Bridges

Use the dedicated Miller adapter functions when you need `orix.vector.Miller` objects:

```python
from pytex import (
    MillerDirection,
    MillerPlane,
    from_orix_miller,
    to_orix_miller_direction,
    to_orix_miller_plane,
    to_orix_phase,
)
```

The scalar `to_orix_direction(...)` exports a `CrystalDirection` as `uvw` for
direct-basis components and `hkl` for reciprocal-basis components.
`direction_from_orix_miller(...)` retains that basis. For an orthorhombic
cell with lengths 2, 3 and 5 Å, the reciprocal components `[1.5, 1, 2]`
give Cartesian components `[0.75, 1/3, 0.4]` in Å⁻¹. A noncubic cell
makes it possible to check the physical direction as well as the stored
components.

## Rotation And Orientation Bridges

Use `to_orix_rotation(...)` and `from_orix_rotation(...)` to transfer
unframed rotations with the same action. For framed orientations,
`to_orix_orientation(...)` and `from_orix_orientation(...)` default to
orix's `lab2crystal` mapping on the orix side. They conjugate the
quaternion to translate between that mapping and PyTex's crystal-to-specimen
mapping. Pass `direction="crystal2lab"` if your orix data already uses the
PyTex mapping, including values exported by older versions of the bridge.

For example, `orix.quaternion.Orientation.from_euler([90, 0, 0], degrees=True)`
defaults to a mapping that sends specimen +X to crystal −Y. Its PyTex
orientation sends crystal +X to specimen +Y. Check a physical axis like
this when validating an interop pipeline.

## Multiphase `xmap` Flow

When a KikuchiPy or ORIX crystal map exposes `phases` plus `phase_id` values, PyTex now preserves
that phase-resolved structure directly:

```python
dataset = normalize_ebsd(
    xmap_or_signal,
    frames=(crystal_frame, specimen_frame, map_frame),
    phases={1: ferrite_phase, 2: austenite_phase},
)

phase_table = dataset.crystal_map.resolved_phase_entries
phase_ids = dataset.crystal_map.phase_id_array
```

For real orix maps, `normalize_ebsd` reads the quaternion data from the map's
rotation wrapper and translates specimen-to-crystal orientations to the
canonical PyTex mapping. Source phase IDs such as 3 and 7 stay attached to
their points. The adapter records the scan unit and removes pixels marked
`-1` (unindexed) before assigning phases, recording the removed count in
the manifest. Maps with missing raster cells use graph topology.
An array-backed map payload continues to supply PyTex-convention quaternions.

Supplied phases are bound to the file's phase table by rule, never by guess:

1. an integer key in a `phases` dict names the source phase ID, so
   `phases={3: nickel}` binds phase 3 even when the file spells it `"Ni"`;
2. otherwise the file's phase name is matched against the supplied names,
   aliases and string keys;
3. a single supplied `Phase` binds a map whose table has one entry, whatever
   its name.

A `phases` list binds by name only, because list positions are not phase IDs:
orix numbers phases from 0, 1 or any other value. A supplied phase that binds
to no entry raises, naming the file's table, and so does a binding whose Laue
class contradicts the file's point group. When the bound `Phase` has another
name, the entry takes the PyTex name and keeps the file's name as an alias, so
`select_phase("Ni")` still works and `source_phase_aliases` records it.

Dictionary indexing can keep several ranked matches per point. The bridge keeps
the first, best-ranked rotation, as orix's own `CrystalMap.orientations` does,
and records `rotations_per_point` in the manifest metadata.

Texture extraction from such a map requires an explicit `phase=` selector:

```python
odf = dataset.crystal_map.to_odf(phase="ferrite")
```

## Why The Adapter Boundary Is Explicit

- PyTex keeps one canonical frame and symmetry model
- orix is loaded when a bridge needs it
- JSON contracts and manifests remain reconstructible without hidden ORIX state

## What Is Not Being Claimed

- PyTex does not claim broad live-package parity across all ORIX or KikuchiPy workflow surfaces.
- Support for an adapter function does not imply validation of every higher-level workflow that can
  be built on top of it.
- KikuchiPy detector-pattern semantics and package-version-specific behavior are still outside this
  page's validated scope.

## Current Limits

- The validated ORIX boundary is strongest on Miller, rotation, orientation, symmetry, and phase
  transfer, not on the full ORIX workflow stack.
- Normalization is tested with actual orix maps, including a missing raster
  cell and nonconsecutive phase IDs, alongside array-backed payload tests.
- The bridge keeps one rotation per point (the best-ranked match) and needs
  a name and point group for each indexed phase. Laboratory indexing and
  refinement remain separate validation tasks.
- If you need release-specific package interoperability guarantees, treat the tests above as the
  current controlling evidence and add environment-pinned integration coverage before making
  stronger claims.

## Related Pages

- {doc}`../concepts/miller_planes_directions`
- {doc}`ebsd_import_normalization`
- {doc}`ebsd_to_texture_outputs`
