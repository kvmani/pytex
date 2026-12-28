# Harmonic ODF Reconstruction

PyTex now provides a band-limited harmonic ODF reconstruction surface built on the same
explicit frame, phase, symmetry, and `PoleFigure` semantics used elsewhere in the repo.

Primary entry points:

- `HarmonicODF`
- `HarmonicODF.invert_pole_figures(...)`
- `HarmonicODF.evaluate(...)`
- `HarmonicODF.evaluate_pole_density(...)`
- `HarmonicODFReconstructionReport`
- `plot_odf(..., kind="sections")`

## Mathematical Model

Randle and Engler describe the classical series-expansion route as an ODF written in
symmetrized generalized spherical harmonics $T_{l}^{\mu\nu}(g)$ with pole figures expanded
in matching harmonics and linked by a linear coefficient relation
(`references/Introduction_to_Texture_Analysis__Macrotexture_Microtexture_and_Orientation_Mapping.pdf`,
pp. 105-107).

PyTex implements that idea as a real, truncated basis on $\mathrm{SO}(3)$:

$$
f(g) \approx \sum_{\alpha} c_{\alpha}\,\Psi_{\alpha}(g),
$$

where the unsymmetrized building blocks are real and imaginary parts of Wigner
$D$ functions in Bunge Euler angles:

$$
D^{l}_{mn}(\varphi_1, \Phi, \varphi_2)
=
e^{-i m \varphi_1}\, d^{l}_{mn}(\Phi)\, e^{-i n \varphi_2}.
$$

PyTex keeps the source-preferred Bunge ordering $(\varphi_1, \Phi, \varphi_2)$ and
evaluates the real basis through

$$
\operatorname{Re} D^{l}_{mn} = d^{l}_{mn}(\Phi) \cos(m\varphi_1 + n\varphi_2),
\qquad
\operatorname{Im} D^{l}_{mn} = d^{l}_{mn}(\Phi) \sin(m\varphi_1 + n\varphi_2).
$$

## How Symmetry Is Handled

The ODF must satisfy the invariance relations

$$
f(g h) = f(g) \quad \text{for every crystal symmetry } h \in C,
\qquad
f(s g) = f(g) \quad \text{for every specimen symmetry } s \in S.
$$

PyTex enforces those relations numerically by group averaging each raw basis function:

$$
\bar{\Psi}(g)
=
\frac{1}{|S|\,|C|} \sum_{s \in S} \sum_{h \in C} \Psi(s g h).
$$

This is the crucial left/right distinction:

- crystal symmetry acts on the right because it changes the crystal basis
- specimen symmetry acts on the left because it changes the specimen frame

The implementation uses the repository `SymmetrySpec` operators directly, so harmonic ODFs
do not invent a private symmetry model.

![Harmonic symmetry projection](../../figures/harmonic_odf_symmetry_projection.svg)

## How The Inversion Is Solved

Randle and Engler also note two practical issues with harmonic reconstruction
(`references/Introduction_to_Texture_Analysis__Macrotexture_Microtexture_and_Orientation_Mapping.pdf`,
pp. 105-107):

- the expansion must be truncated at a finite bandlimit $l_{\max}$
- diffraction pole figures do not determine odd terms under antipodal measurement, which is
  part of the classical ghost problem

PyTex handles this as follows:

1. Build a full Bunge quadrature grid over $\mathrm{SO}(3)$ with Haar weights proportional
   to $\sin\Phi$.
2. Evaluate the symmetry-projected raw basis on that grid.
3. Orthonormalize the projected basis numerically with the weighted Gram matrix.
4. Build the PF forward operator from the exact fibre mean of every basis function. The pole
   density at $\mathbf{y}$ is the mean of $f$ over the orientations taking the pole
   $\mathbf{h}$ to $\mathbf{y}$, and for the generalized spherical harmonics it has a closed form:

   $$
   \bigl\langle T_l^{mn} \bigr\rangle_{g\mathbf{h} = \mathbf{y}}
   = T_l^{m0}(R_{\mathbf{y}})\; T_l^{0n}(R_{\mathbf{h}}^{\mathsf T}),
   $$

   with $R_{\mathbf{v}}$ any rotation taking $\mathbf{z}$ to $\mathbf{v}$. Symmetry projection
   averages the first factor over the specimen operators and the second over the crystal
   operators and the $\{hkl\}$ family; Friedel's law averages $\mathbf{y}$ and $-\mathbf{y}$, which
   cancels every odd degree exactly. A uniform ODF predicts exactly 1 m.r.d.
5. Solve the band-limited coefficient system by Tikhonov-regularized least squares.

The quadrature grid only orthonormalizes the basis and carries the integrated diagnostics (mean
density, texture index, entropy, negative fraction); the forward model does not depend on it.
Before 2026-12-28 the forward model was a kernel-smoothed sum over the quadrature, which was
accurate only when the quadrature resolved the kernel: at the default 30 degree step and 7.5 degree
kernel a uniform ODF predicted pole densities between 0.43 and 1.21. `pole_kernel` is now recorded
on the result for compatibility and no longer enters the forward model.

## Even-Degree Handling

If all input pole figures are antipodal, PyTex defaults to `even_degrees_only=True`.

That matches the standard diffraction-texture limitation: antipodal PFs do not determine
odd harmonic orders uniquely. Users can override this behavior, but the default is chosen
to be physically and mathematically conservative.

## Example

```python
from pytex import (
    CrystalPlane,
    HarmonicODF,
    MillerIndex,
    SymmetrySpec,
    plot_odf,
)

sample_symmetry = SymmetrySpec.from_point_group("mmm", reference_frame=specimen)

pole_figures = [
    load_xrdml_pole_figure("measurements/pf_100.xrdml", pole=pole_100, specimen_frame=specimen),
    load_xrdml_pole_figure("measurements/pf_110.xrdml", pole=pole_110, specimen_frame=specimen),
    load_xrdml_pole_figure("measurements/pf_111.xrdml", pole=pole_111, specimen_frame=specimen),
]

report = HarmonicODF.invert_pole_figures(
    pole_figures,
    degree_bandlimit=6,
    regularization=1e-6,
    include_symmetry_family=True,
    specimen_symmetry=sample_symmetry,
    phi1_step_deg=30.0,
    big_phi_step_deg=20.0,
    phi2_step_deg=30.0,
)

print(report.relative_residual_norm)
print(report.matrix_rank)
print(report.mean_density)

sections = plot_odf(
    report.odf,
    kind="sections",
    section_phi2_deg=(0.0, 15.0, 30.0, 45.0, 60.0, 75.0),
    section_phi1_steps=121,
    section_big_phi_steps=61,
)
```

## Practical Guidance

- Start with `degree_bandlimit=4` or `6` before pushing the expansion harder.
- Start with coarse quadrature such as `30 deg / 20 deg / 30 deg`, then refine only if the
  residual and section plots justify it.
- Provide `specimen_symmetry` explicitly for rolled-sheet, fiber, or other common sample
  symmetries instead of hoping the inversion will infer it from the data.
- Treat `mean_density`, `minimum_density`, and `maximum_density` in the reconstruction
  report as review signals. A truncated harmonic ODF can still show negative lobes even
  when the fit to the PF data is numerically good.

## Current Limits

- The expansion is band-limited. Pole figures are exact for the truncated series; integrated
  diagnostics (mean density, texture index, entropy) are quadrature sums over the Bunge grid.
- The forward operator models ideal pole densities. It is not an instrument-corrected X-ray or
  neutron texture inversion (defocusing, absorption and background are the measurement's
  responsibility).
- Degree selection, regularization and quadrature density remain user-controlled scientific
  choices and should be documented in any published workflow.

## Related Material

- {doc}`texture_odf_inversion`
- {doc}`xrdml_texture_import`
- {doc}`../validation/automated_test_cases`
- {doc}`/theory/harmonic_odf_reconstruction`

## References

### Normative

- {doc}`../concepts/orientation_texture`
- {doc}`../concepts/technical_glossary_and_symbols`
- {doc}`../validation/mtex_parity_matrix`

### Informative

- `references/reference_index.md`
- `references/formulation_summary.md`
