# Discrete ODF and Pole-Figure Foundations in PyTex

## Scope

The current PyTex texture layer implements the foundational algorithms needed before full inversion and harmonic reconstruction:

- pole-figure synthesis from orientation sets,
- inverse-pole-figure synthesis from orientation sets,
- kernel-weighted ODF evaluation,
- volume-fraction queries around a reference orientation,
- discrete pole-figure inversion over an explicit orientation dictionary,
- contour pole-figure plotting from projected density grids,
- kernel-smoothed Bunge-section plotting for discrete ODF inspection.
- non-negative fitting of named texture-component mixtures to normalized ODF density.

## Pole-Figure Construction

Given a pole normal in the crystal frame and an orientation set $\{g_i\}$, the corresponding specimen directions are obtained by applying each orientation to the pole family. The current implementation uses explicit crystal-symmetry expansion of the pole family and stores the resulting specimen directions together with their weights.

## ODF Evaluation

PyTex treats a discrete ODF as a weighted orientation set $\{g_i, w_i\}$, $\sum_i w_i = 1$,
together with an angular kernel $K$ on $\mathrm{SO}(3)$: `de_la_vallee_poussin`, `gaussian`,
`abel_poisson` or `von_mises_fisher`, each calibrated so that $K(\text{halfwidth}) = K(0)/2$. A
density must be invariant under the crystal symmetry $G_c$ (acting on the right) and the specimen
symmetry $G_s$ (acting on the left), so the kernel is summed over every symmetric copy of the
support:

$$
f(g) = \frac{1}{|G_s|\,|G_c|}\sum_i w_i \sum_{s \in G_s}\sum_{t \in G_c}
K\!\left(\omega(g,\ s\, g_i\, t)\right).
$$

With `normalized=True` each kernel integrates to one over $\mathrm{SO}(3)$ under the Haar measure,
and the prefactor makes $f$ integrate to one as well, so the value is in multiples of a random
distribution: a uniform support reads 1 m.r.d. for every symmetry and kernel
(`tests/unit/test_texture.py` pins this for $1$, $mmm$, $6/mmm$ and $m\bar{3}m$). Evaluating only
the nearest symmetric copy is not the same thing: it misses every other copy's tail, which matters
for broad or heavy-tailed kernels, and its scale is $|G|$ times too large.

The sum is evaluated exactly up to the kernel's negligible level ($10^{-16}$ of the peak,
$10^{-10}$ for the truncated Gaussian and Abel-Poisson series): copies farther from a group of
queries than that radius are skipped, which the triangle inequality for the half-angle
$\arccos\lvert p \cdot q \rvert$ makes exact.

**Pole figures from the ODF.** The pole density at specimen direction $\mathbf{y}$ is the integral
of $f$ over the fibre of orientations taking $\mathbf{h}$ to $\mathbf{y}$. For a kernel
$K = \sum_l A_l\,\chi_l$ that integral is the kernel's Radon transform,
$R_K(\theta) = \sum_l A_l\,P_l(\cos\theta)$, with $\theta$ the angle between $\mathbf{y}$ and
$g_i \mathbf{h}$. PyTex uses $R_K$ (`KernelSpec.pole_response`); for de la Vallee Poussin it has
the same closed form as the kernel. Von Mises-Fisher, $K(\omega) = e^{\kappa(\cos\omega - 1)}$,
has no finite series, but on the fibre $\cos(\omega/2) = \cos(\theta/2)\,|\cos(t/2)|$ for the
spin $t$, so its transform is
$R_K(\theta) \propto e^{\kappa(\cos\theta - 1)}\,\tilde I_0\!\left(\kappa(1 + \cos\theta)/2\right)$,
with $\tilde I_0$ the exponentially scaled modified Bessel function. (Using $K(\theta)$ instead,
as PyTex did before 2026-12-29, was 0.6 % of the peak off at a 10° halfwidth and 15 % at 40°.)
A diffraction pole figure cannot tell $\mathbf{h}$ from $-\mathbf{h}$
(Friedel's law), so with `antipodal=True` the response is
$\tfrac{1}{2}\left[R_K(\theta) + R_K(\pi - \theta)\right]$, which annihilates every odd-degree term
and leaves the random level, `random_pole_density`, unchanged.

The random level of the peak-one von Mises–Fisher response is the integral of the
orientation kernel divided by its fibre average at zero tilt. With
$x=\sin^2(\omega/2)$ the normalized Haar angle density becomes
$2\sqrt{x/(1-x)}/\pi$. Integrating $e^{-2\kappa x}$ against this density gives
${}_1F_1(3/2;2;-2\kappa)$, so the random level is
${}_1F_1(3/2;2;-2\kappa)/\tilde I_0(\kappa)$.
A fixed grid can miss a sharp peak entirely. The
[texture examples](../examples/generated/texture.md) check the small-angle limit independently.

## Discrete Pole-Figure Inversion

The current inversion path is deliberately explicit. Given measurement directions $\mathbf{s}_m$, an orientation dictionary $\{g_j\}$, a pole family $\mathcal{H}$, and an angular kernel $K$, PyTex builds

$$
A_{mj} = \frac{1}{|\mathcal{H}|}\sum_{h \in \mathcal{H}} R_K\!\left(\angle(\mathbf{s}_m, g_j h)\right)
$$

with $R_K$ the pole response above (Friedel-averaged for an antipodal figure), and then solves a
regularized nonnegative least-squares problem

$$
\min_{\mathbf{w} \ge 0}\ \frac{1}{2}\lVert A\mathbf{w} - \mathbf{b}\rVert_2^2 + \frac{\lambda}{2}\lVert \mathbf{w}\rVert_2^2
$$

followed by normalization of the recovered weights so they define a discrete ODF.

This fits the present PyTex architecture because the orientation support remains explicit and scientifically inspectable.

## Named-Component Mixture Fitting

Given normalized ODF density $f(g_i)$ on explicit evaluation orientations and normalized kernel
responses $K(g_i,c_j)$ around named ideal components $c_j$, PyTex solves

$$
\min_{a_j,a_r\geq 0}\left\|\sum_j a_j K(g_i,c_j)+a_r-f(g_i)\right\|_2^2,
\qquad \sum_j a_j+a_r=1.
$$

The constant $a_r$ column is the optional random-texture contribution because a random ODF has
density one multiple of random everywhere. `fit_odf_components(...)` uses SciPy's constrained
SLSQP solver, checks that the design has full column rank, and returns `ODFComponentFit` with the
fractions, observed and predicted densities, RMS/maximum residuals, $R^2$, `describe()`, and a JSON
contract. The default component peaks use the ODF kernel; a different declared `KernelSpec` can be
supplied.

This is a basis fit, not an automatic phase-discovery method. Fractions depend on the named
components offered, the kernel halfwidth, and the orientation sampling used for the unweighted
residual. The default evaluates on the ODF support; a sparse or strongly non-uniform support should
be replaced with an explicit approximately uniform `evaluation_orientations` grid. A deficient
support raises instead of returning arbitrary fractions. The random term absorbs only uniform
density, not an omitted broad component, ghost correction, or uncertainty.

## Plotting And Inspection

PyTex uses the same discrete texture model for computation and plotting.

- Pole-figure contours are rendered from a smoothed density grid in the chosen projection plane.
- Euler-space ODF contours are rendered from the weighted support directly.
- Classical Bunge sections are rendered as kernel-smoothed inspection views through the discrete support.

These visualization surfaces directly reflect the underlying discrete orientation density
representation and its assigned kernel smoothing parameters.

## Current Limits

Bootstrap uncertainty and automatic component-centre/halfwidth refinement remain future work. The
current named-component surface fits declared ideal centres and keeps its residual explicit.

## Normative References

- H.-J. Bunge, *Texture Analysis in Materials Science: Mathematical Methods*, Butterworths, 1969. DOI: <https://doi.org/10.1016/C2013-0-11769-2>.
- R. A. Fisher, “Dispersion on a Sphere”, *Proceedings of the Royal Society A*, 217(1130), 1953, 295–305. DOI: <https://doi.org/10.1098/rspa.1953.0064>.
