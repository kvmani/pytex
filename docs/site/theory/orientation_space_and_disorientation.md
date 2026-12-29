# Orientation Space, Symmetry Reduction, and Disorientation in PyTex

## Purpose

PyTex represents orientations by unit quaternions and rotation matrices while keeping crystal and specimen reference frames explicit. The central Phase 2 question is how these rotations are reduced under symmetry.

## Orientation Equivalence

If $g$ is an orientation mapping crystal coordinates into specimen coordinates, then symmetry-equivalent orientations take the form

$$
g' = s g c
$$

where $s$ belongs to specimen symmetry and $c$ belongs to crystal symmetry.

## Disorientation

Given two orientations, PyTex computes a base misorientation and then searches the symmetry orbit for the minimum-angle representative. This minimum-angle representative is treated as the current disorientation used in kernel evaluation and neighborhood calculations.

## Exact Orientation Representative

For stable orientation-space comparison, PyTex now exposes an exact orbit-reduction rule in the quaternion hemisphere. For each symmetry-equivalent orientation candidate, it computes a canonical quaternion with non-negative scalar part and then selects the representative with maximal scalar part, equivalently minimal rotation angle to the identity.

This gives an exact minimum-angle representative even when no workflow-specific reference orientation is provided, with a deterministic tie-break for symmetry-boundary cases: among candidates with equal scalar part, the one whose canonical quaternion is lexicographically largest in $(x, y, z)$ is kept, with every component rounded to 12 decimals.

The canonical quaternion is the one of $\pm q$ whose first component that is not zero to 12 decimals is positive (`pytex.core.quaternions.canonical_quaternions`). Away from half turns that is simply the member with $w > 0$. A half turn has $w = 0$, so the computed sign of $w$ is rounding noise, and an exact $w \ge 0$ rule could give two descriptions of one half turn opposite signs and hence two representatives. The tie is therefore resolved on $x$, then $y$, then $z$, at the same 12-decimal resolution as the keys, so a sign is never decided by a difference the keys cannot see. The scalar projection, the batched projection of an `OrientationSet`, the fundamental-region keys and the misorientation reduction all use this one rule.

## Implementation Boundary

PyTex provides exact orbit reduction for the supported proper point groups and minimum-angle
disorientation determination. Symmetrically degenerate orientations lying on fundamental zone
boundaries are resolved using deterministic lexicographic tie-breaking on canonical quaternion
components.

## Normative References

- H.-J. Bunge, *Texture Analysis in Materials Science: Mathematical Methods*, Butterworths, 1969. DOI: <https://doi.org/10.1016/C2013-0-11769-2>.
- M. De Graef, *Introduction to Conventional Transmission Electron Microscopy*, Cambridge University Press, 2003. DOI: <https://doi.org/10.1017/CBO9780511615092>.
