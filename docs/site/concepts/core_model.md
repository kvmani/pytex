# Core Model

PyTex treats scientific meaning as part of the API surface. Stable operations should not require a user to remember hidden frame, basis, or symmetry assumptions.

## Design Goal

The core model exists to make incorrect combinations difficult and correct combinations obvious. A stable scientific object should answer three questions immediately:

- what coordinate frame does this live in?
- what symmetry assumptions are active?
- what provenance or conversion context should stay attached?

## Key Rules

- `ReferenceFrame` and `FrameTransform` make coordinate meaning explicit.
- `VectorSet`, `EulerSet`, `QuaternionSet`, and `RotationSet` keep batched scientific data semantically typed.
- `AcquisitionGeometry`, `CalibrationRecord`, `MeasurementQuality`, and `ScatteringSetup` keep experiment context explicit across modalities.
- `ExperimentManifest`, `BenchmarkManifest`, `ValidationManifest`, and `WorkflowResultManifest` keep workflow evidence and interchange explicit instead of leaving it in ad hoc side files.
- `SymmetrySpec` owns reusable symmetry operators and sector or reduction rules.
- `SpaceGroupSpec` keeps structure-facing space-group identity explicit and separate from orientation reduction semantics.
- `OrientationRelationship`, `TransformationVariant`, and `PhaseTransformationRecord` establish the stable transformation vocabulary before richer algorithms are added.
- `Lattice`, `Phase`, `CrystalPlane`, and related types prevent direct or reciprocal ambiguity.
- `Rotation`, `Orientation`, and `OrientationSet` carry mathematically precise orientation semantics instead of exposing anonymous arrays.
- `ProvenanceRecord` keeps import and conversion context attached to scientific objects.

## Why This Matters

Texture and diffraction workflows frequently fail at tool boundaries. The common failure mode is not linear algebra itself; it is semantic drift. The same numeric array can mean:

- crystal to specimen
- specimen to crystal
- active rotation
- passive coordinate change
- Bunge angles in degrees
- another Euler convention in radians
- a point group used for orientation reduction
- a space group used for phase definition

PyTex normalizes data once at the boundary and keeps later computations on PyTex-native domain objects.

![Reference Frames](../../figures/reference_frames_vectors.svg)

PyTex ships these frames as a catalog, so the same frame compares equal wherever it appears:

![PyTex Standard Reference Frames](../../figures/reference_frame_catalog.svg)

## Reading The Figure

The figure above fixes the repository-wide frame vocabulary.

- The crystal frame is phase-attached and uses lattice-linked crystal axes.
- The specimen frame is the target frame for orientations in texture and EBSD workflows.
- The map frame carries scan coordinates for regular or irregular measurement layouts.
- The detector frame carries image-plane or diffraction-geometry semantics rather than sample-position semantics.

That separation is deliberate. It prevents later algorithms from inventing private coordinate systems that silently disagree.

## Matching a phase to its lattice

When constructing a `Phase` directly, choose the setting that puts the symmetry
elements along the physical axes. For example, take a monoclinic cell with
$\beta=100^\circ$. The half-turn about **b** leaves **b** fixed and reverses
**a** and **c**. In the International Tables extended setting symbols used by
PyTex, this is `12/m1`. Bare `2/m` selects **c** in the Python constructor.
The workbench can infer the unique axis from the angles for a bare symbol.

```python
import numpy as np
from pytex import Lattice, Phase, SymmetrySpec
from pytex.core.frame_catalog import CRYSTAL_FRAME

cell = Lattice(5, 6, 7, 90, 100, 90, crystal_frame=CRYSTAL_FRAME)
group = SymmetrySpec.from_point_group("12/m1", reference_frame=CRYSTAL_FRAME)
phase = Phase("monoclinic", cell, group, CRYSTAL_FRAME)
basis = phase.lattice.direct_basis().matrix
expected = basis @ np.diag([-1, 1, -1])
assert any(np.allclose(op @ basis, expected) for op in phase.symmetry.operators)
```

Construction and JSON loading check every point operation, including mirrors.
With direct basis $A$ and Cartesian operation $S$, each entry of $A^{-1} S A$
must be within 0.0001 of an integer. This dimensionless rounding allowance
matches the workbench's operator check. It does not estimate experimental
uncertainty or replace the workbench's additional cell-parameter checks.
PyTex keeps the supplied lengths and angles. If a measured cell fails, verify
the setting and use a justified symmetry-constrained refinement or a compatible
lower symmetry. Record that choice separately from the measured parameters.

The check uses the supplied cell, including rotated and primitive bases.
It tests lattice compatibility only. It cannot establish the symmetry of an
atomic motif or infer extra translations missing from a supercell description.

## Practical Consequences For Users

- Construct `ReferenceFrame` objects early and reuse them.
- Construct `SymmetrySpec` once per phase or orientation family instead of repeating ad hoc symmetry logic in each workflow.
- Prefer `Orientation` or `OrientationSet` over bare matrices when a value crosses module boundaries.
- Prefer semantic batch types over naked `(n, 3)` or `(n, 4)` arrays when vectorized data carries shared frame or convention meaning.
- Prefer stable manifest types when workflow context, benchmark identity, or validation evidence must cross a boundary.
- Treat provenance as retained scientific metadata, not merely import bookkeeping.

```{note}
The core model is not “extra structure around NumPy arrays.” It is the mechanism that lets later EBSD, texture, and diffraction algorithms remain interpretable, testable, and interoperable.
```

## Related Material

- {doc}`../architecture/canonical_data_model`
- {doc}`/theory/canonical_data_model`
- {doc}`/theory/reference_frames`
- [../../figures/reference_frames_vectors.svg](../../figures/reference_frames_vectors.svg)
- [../../figures/reference_frame_catalog.svg](../../figures/reference_frame_catalog.svg)
- {doc}`../architecture/reference_frame_foundation`

## References

### Normative

- {doc}`../standards/notation_and_conventions`
- {doc}`../architecture/canonical_data_model`

### Informative

- [IUCr: Crystallography overview](https://www.iucr.org/publ/50yearsofxraydiffraction/full-text/crystallography)
- Bunge, *Texture Analysis in Materials Science* (1982)
