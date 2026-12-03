# Line-Profile Analysis: Crystallite Size and Microstrain

This note derives the line-broadening analysis implemented in `pytex.diffraction.xrd_instrument`
and exposed in the workbench as **XRD → Crystallite size and microstrain**: the calibration of the
instrument's own width from a line-profile standard, the removal of that width from a specimen's
peaks, Scherrer's single-reflection size, and the Williamson–Hall separation of size from strain.
The workbench result carries the same derivation step by step with the numbers of each run
substituted; the worked examples are in {doc}`../examples/generated/line-profile-analysis`.

Symbols follow the "Line-profile analysis" table of
{doc}`../standards/terminology_and_symbol_registry`: widths are
full widths at half maximum (FWHM) on the $2\theta$ scale, $\theta$ is the Bragg angle, $\lambda$
the wavelength.

## 1. Why a peak has a width

A perfect, infinite crystal on a perfect diffractometer would diffract into a delta function at the
Bragg angle. A measured peak is wider for two independent reasons, and the analysis exists to tell
them apart.

- **The instrument.** Divergence of the incident beam, the receiving slit, the spectral width of
  the source and the specimen's transparency spread every reflection, whatever the specimen. This
  contribution depends on the diffractometer and its slits, not on the material.
- **The specimen.** A crystallite only $D$ thick has a reciprocal-lattice point of width about
  $1/D$; a spread of lattice spacings $\Delta d/d$ inside and between crystallites spreads the
  Bragg angle. Only this part carries information about the material.

A measured profile is the convolution of the instrument profile with the specimen profile, so the
first task is to know the instrument profile and the second is to undo the convolution.

## 2. The instrument function (Caglioti)

Measured on a standard whose own broadening is negligible (NIST SRM 660 LaB₆, SRM 640 Si), the
Gaussian part of the instrumental width follows Caglioti, Paoletti and Ricci (1958):

$$
H_{\mathrm{i}}^{2}(\theta) = U\tan^{2}\theta + V\tan\theta + W .
$$

The expression is **linear** in $U$, $V$, $W$. With $N \ge 3$ standard peaks the coefficients are
the least-squares solution of an over-determined linear system, one row per peak,

$$
\begin{bmatrix}
\tan^{2}\theta_{1} & \tan\theta_{1} & 1 \\
\vdots & \vdots & \vdots \\
\tan^{2}\theta_{N} & \tan\theta_{N} & 1
\end{bmatrix}
\begin{bmatrix} U \\ V \\ W \end{bmatrix}
=
\begin{bmatrix} H_{1}^{2} \\ \vdots \\ H_{N}^{2} \end{bmatrix},
\qquad
\begin{bmatrix} U \\ V \\ W \end{bmatrix} = (\mathbf{A}^{\mathsf{T}}\mathbf{A})^{-1}\mathbf{A}^{\mathsf{T}}\mathbf{h},
$$

with no starting values and no iteration. All three coefficients carry units of deg² because
$\tan\theta$ is a pure number. The calibration is refused if the fitted parabola becomes
non-positive anywhere inside the calibrated range, which happens when the standard peaks cover
too narrow an interval to constrain the curvature. A calibration applies only to data measured in
the same configuration (slits, monochromator, geometry) as the standard.

## 3. Removing the instrument

The convolution of two profiles of a known shape has a width given by a simple rule only for
pure shapes:

| Both profiles | Rule | When appropriate |
| --- | --- | --- |
| Gaussian | $\beta^{2} = H_{\mathrm{m}}^{2} - H_{\mathrm{i}}^{2}$ | well-behaved laboratory instrument, strain-dominated broadening |
| Lorentzian | $\beta = H_{\mathrm{m}} - H_{\mathrm{i}}$ | size-dominated broadening, whose profile is Lorentzian-like |
| pseudo-Voigt | each part deconvolved in its own algebra, recombined by Thompson–Cox–Hastings | mixed shapes |

In the pseudo-Voigt mode the observed width is split into Gaussian and Lorentzian parts with the
instrument's own mixing $\eta$, each part is deconvolved by its rule, and the two are recombined
with the Thompson–Cox–Hastings relation (Thompson, Cox & Hastings 1987). Using the instrument's
$\eta$ for the specimen is an assumption, and it is the one this mode is named for.

A measured width that is not larger than the instrumental width at the same angle is refused: a
specimen cannot be sharper than the instrument, and such data mean the calibration belongs to a
different configuration. When $H_{\mathrm{m}}$ only slightly exceeds $H_{\mathrm{i}}$, the
difference is small and poorly determined — the crystallites are then too large for line
broadening to measure, and the size should be reported as a lower bound, not a value.

Before any size or strain is computed, $\beta$ is converted to radians.

## 4. Scherrer's size

A crystal of thickness $D$ normal to the diffracting planes broadens a reflection by

$$
\beta = \frac{K\lambda}{D\cos\theta}
\qquad\Longleftrightarrow\qquad
D = \frac{K\lambda}{\beta\cos\theta},
$$

where the shape factor $K$ depends on the crystallite shape and on the breadth measure used; with
the FWHM and equiaxed crystallites $K \approx 0.9$ (Langford & Wilson 1978). $D$ is a
volume-weighted *apparent* size along the diffraction vector. It is not a grain size: a grain can
contain many coherently diffracting domains separated by low-angle boundaries or faults.

Scherrer's equation attributes **all** of the remaining breadth to size. When strain is present it
overestimates the size broadening, so a Scherrer size is a lower bound on the true size. Applied
reflection by reflection, its values then fall with angle — which is the signature that the
Williamson–Hall separation below is needed.

## 5. Williamson–Hall: separating size from strain

A spread of spacings $\Delta d/d$ of root-mean-square-like magnitude $\varepsilon$ broadens a
reflection, by differentiating Bragg's law ($\Delta\theta = -\tan\theta\,\Delta d/d$), by

$$
\beta_{\varepsilon} = 4\varepsilon\tan\theta
$$

(Stokes & Wilson 1944, with the conventional factor 4 for the full breadth of the strain
distribution). Size broadening goes as $1/\cos\theta$ and strain broadening as $\tan\theta$, so
across reflections they can be told apart. Williamson and Hall (1953) added the two breadths — exact
for Lorentzian profiles, an approximation otherwise — and multiplied by $\cos\theta$:

$$
\beta\cos\theta = \frac{K\lambda}{D} + \varepsilon\,(4\sin\theta).
$$

In coordinates $x = 4\sin\theta$, $y = \beta\cos\theta$ every reflection is a point, and the points
lie on a straight line whose **intercept** is $K\lambda/D$ and whose **slope** is $\varepsilon$
itself — not $4\varepsilon$, because the 4 is already in the abscissa. A horizontal line means
size broadening only; a line through the origin, strain only.

The line is fitted by ordinary least squares. With $\bar{x}$, $\bar{y}$ the means and
$S_{xx} = \sum (x_i - \bar{x})^{2}$, $S_{xy} = \sum (x_i - \bar{x})(y_i - \bar{y})$,

$$
\varepsilon = \frac{S_{xy}}{S_{xx}}, \qquad c = \bar{y} - \varepsilon\bar{x}, \qquad
D = \frac{K\lambda}{c},
$$

and, from the scatter $s^{2} = \sum r_i^{2}/(n-2)$ of the residuals,

$$
u(\varepsilon) = \sqrt{\frac{s^{2}}{S_{xx}}}, \qquad
u(c) = \sqrt{s^{2}\left(\frac{1}{n} + \frac{\bar{x}^{2}}{S_{xx}}\right)}, \qquad
\frac{u(D)}{D} = \frac{u(c)}{c}.
$$

A non-positive intercept is refused: it corresponds to an infinite or negative size and says the
data do not support the model, not that the crystallites are very large. With only two reflections
the line always fits exactly and no uncertainty can be estimated; in practice four or more
reflections spanning a wide angular range are needed, because the intercept of a line fitted over a
narrow range is barely constrained.

## 6. What the analysis does not do

- **Anisotropic broadening.** Dislocations broaden reflections in proportion to their contrast
  factors, so points scatter about the line by $hkl$ rather than at random. The modified
  Williamson–Hall method (Ungár & Borbély 1996) accounts for this; it is not implemented.
- **Stacking faults** in fcc and hcp metals broaden and shift particular families only.
- **Size distributions.** A single $D$ summarizes a distribution; Fourier (Warren–Averbach)
  analysis recovers more of it from the full peak shape.
- **Integral breadth.** The integral breadth (area over height) is the measure the original theory
  uses; the FWHM is used here, with $K$ chosen to match it.

## 7. Where each step appears in the workbench

| Step | Section above | Workbench derivation step |
| --- | --- | --- |
| Caglioti fit to the standard | 2 | Step 1 |
| Instrument removal and conversion to radians | 3 | Step 2 |
| Williamson–Hall coordinates | 5 | Step 3 |
| Least-squares line, $R^{2}$, uncertainties | 5 | Step 4 |
| Size and strain | 5 | Step 5 |
| Scherrer size of each reflection | 4 | Step 6 |

## References

Caglioti, G., Paoletti, A. & Ricci, F. P., *Nucl. Instrum.* **3** (1958) 223–228,
[doi:10.1016/0369-643X(58)90029-X](https://doi.org/10.1016/0369-643X(58)90029-X).

Scherrer, P., *Nachr. Ges. Wiss. Göttingen, Math.-Phys. Kl.* (1918) 98–100.

Langford, J. I. & Wilson, A. J. C., *J. Appl. Crystallogr.* **11** (1978) 102–113,
[doi:10.1107/S0021889878012844](https://doi.org/10.1107/S0021889878012844).

Stokes, A. R. & Wilson, A. J. C., *Proc. Phys. Soc.* **56** (1944) 174–181,
[doi:10.1088/0959-5309/56/3/303](https://doi.org/10.1088/0959-5309/56/3/303).

Williamson, G. K. & Hall, W. H., *Acta Metall.* **1** (1953) 22–31,
[doi:10.1016/0001-6160(53)90006-6](https://doi.org/10.1016/0001-6160(53)90006-6).

Thompson, P., Cox, D. E. & Hastings, J. B., *J. Appl. Crystallogr.* **20** (1987) 79–83,
[doi:10.1107/S0021889887087090](https://doi.org/10.1107/S0021889887087090).

Ungár, T. & Borbély, A., *Appl. Phys. Lett.* **69** (1996) 3173–3175,
[doi:10.1063/1.117951](https://doi.org/10.1063/1.117951).

Klug, H. P. & Alexander, L. E., *X-Ray Diffraction Procedures*, 2nd ed., Wiley (1974), ch. 9.
