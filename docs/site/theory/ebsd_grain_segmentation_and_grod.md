# EBSD Grain Segmentation And GROD Foundations

This note records the initial PyTex definition of thresholded grain segmentation and grain reference orientation deviation (GROD) on regular EBSD grids.

## Segmentation Rule

Two neighboring pixels of the same phase join a connected component when their misorientation angle is less than or equal to the user-specified threshold. Connected components are then promoted to grains.

## Representative Grain Orientation

PyTex uses a measured member as the grain reference. It selects the member with the lowest sum of angles to the other members, called the medoid. The default uses the grain's own phase symmetry for these angles. With `symmetry_aware=False`, both the selection and GROD use raw rotation angles.

When minimum sums tie within numerical tolerance, including for a uniform grain, the lowest member index wins. For example, cubic rotations of 0°, 90°, 89°, 91°, and 92° about [001] have equivalent angles of 0°, 0°, −1°, 1°, and 2° on a single branch. The 0° and 90° measurements tie, so the first measurement is the reference. In a phase with only the identity proper rotation, the same input has its medoid at 90°.

### Evaluating the medoid without searching the symmetry group

The disorientation is $\min_{S_l, S_r \in G} \omega(S_l M S_r)$, so a literal medoid costs the full operator search on every pair. It does not have to. The rotation angle is a bi-invariant metric on $SO(3)$, so for any $S_l, S_r$

$$
\omega(S_l M S_r) \ \ge\ \omega(S_l S_r) - \omega(M).
$$

The product $S_l S_r$ ranges over $G$. Where it is the identity the conjugate has exactly $\omega(M)$, so those branches never improve on the one in hand; where it is not, the angle is at least $\theta_\mathrm{min} - \omega(M)$, with $\theta_\mathrm{min}$ the smallest non-identity rotation angle in the group ($90^\circ$ for cubic, $60^\circ$ for hexagonal, $180^\circ$ for orthorhombic). Hence an angle measured on a single branch and found below $\theta_\mathrm{min}/2$ **is** the disorientation.

PyTex therefore brings every member of a grain onto the symmetry branch nearest the grain's mean, after which the pair angle is $2\arccos|q_i \cdot q_j|$ and the whole grain is one dense Gram matrix. The certificate is then an $O(n)$ test: if every member lies within $\theta_\mathrm{min}/4$ of the mean, the triangle inequality places every pair below the threshold. A grain too spread to certify falls back to the full group search, so the definition above is what is computed in every case.

## GROD Definition

For pixel $i$ in grain $G$, PyTex currently defines

$$
\mathrm{GROD}(i) = \omega(g_i, g_G^\mathrm{ref})
$$

where $g_G^\mathrm{ref}$ is the measured grain medoid. By default $\omega$ uses that grain's phase symmetry. In the cubic example the deviations are 0°, 0°, 1°, 1°, and 2°.

## Related Material

- {doc}`ebsd_boundaries_and_cleanup`
