# Diffraction Foundation

This page drills into the diffraction layer as the detector, beam, and reciprocal-space specialization built on the canonical core.

## What The Diffraction Layer Owns

- diffraction geometry for specimen, detector, and laboratory frames
- scattering-vector and reciprocal-space semantics
- detector-space $2\theta$ and azimuth
- Bragg ring prediction
- kinematic spot simulation
- reflection-family grouping and indexing candidates

## Diffraction Flow

:::{figure} ../../figures/diffraction_foundation_flow.svg
:alt: Diffraction foundation flow showing canonical core objects, diffraction geometry, reciprocal-space semantics, XRD, SAED, indexing, and validation evidence.
:class: architecture-poster-figure
:::

## Geometric Rigor and Coordinate Invariance

Diffraction calculations require explicit frame distinctions:

- detector coordinates are distinct from specimen coordinates
- reciprocal-space wavevectors must not be conflated with detector-plane projections
- kinematic spot simulations must maintain explicit coordinate system provenance
- indexing solutions must provide transparent residuals rather than unverified heuristic matches

### Centring and the reflection basis

Integral reflection conditions apply in the basis of the stated cell. For example, the
conventional face-centred cubic rule requires the three indices to share parity. The same
crystal in primitive axes has no integral centring condition. A structure import records the
primitive setting when it detects only the identity translation. Diffraction then uses that
setting while retaining the conventional space-group symbol for identification. Reimport a
previously saved primitive structure if its phase record does not state that setting. Use the
conventional cell for manually supplied space-group symbols or workbench cell forms.

[IUCr integral reflection conditions](https://dictionary.iucr.org/Integral_reflection_conditions)

## Current State

- detector and beam geometry are implemented
- reciprocal-space primitives are implemented
- kinematic spot generation, family grouping, and local refinement scaffolding exist
- calibrated detector distortion, dynamical intensity, and fuller external-baseline validation remain ahead

## Related Material

- {doc}`../workflows/diffraction_geometry`
- {doc}`../workflows/diffraction_spots`
- {doc}`../architecture/diffraction_foundation`
- {doc}`../architecture/multimodal_characterization_foundation`

## References

### Normative

- {doc}`../architecture/diffraction_foundation`
- {doc}`../standards/reference_canon`

### Informative

- {doc}`../workflows/diffraction_geometry`
