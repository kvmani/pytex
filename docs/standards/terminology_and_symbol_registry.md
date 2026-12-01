# Terminology And Symbol Registry

This document fixes the repository-wide vocabulary and symbol policy for PyTex. It
is the single source of truth for nomenclature: the same term and the same symbol
keep the same meaning across every documentation surface and in code explanations.

## Purpose

PyTex is large enough that symbol drift and term drift become real scientific
risks. This registry exists so the same term and the same symbol keep the same
meaning across:

- Sphinx concept pages
- workflow guides
- notebook tutorials
- executable worked examples
- LaTeX theory and algorithm notes
- code explanations and docstrings where symbols are discussed
- canonical SVG figures

## Policy

- Stable scientific terms should be defined once here and reused elsewhere.
- Stable mathematical symbols should be introduced here or in the closest
  canonical theory note, then reused consistently.
- If a page needs a local symbol extension, it should state that extension
  explicitly and keep the core registry symbols unchanged.
- Pages that rely on registry terms should link back to the user-facing glossary
  page and, when needed, to this standards document.
- When a canonical SVG figure labels one of these terms or symbols, it should use
  the same wording and symbol form as this registry unless the figure explicitly
  documents a local teaching simplification.
- Executable worked examples must reference symbols from this registry; a symbol
  used in a worked example that is not yet registered must be added here first.
  See [Executable Worked Examples](executable_examples.md).

## Symbol Registration Policy

New notation is introduced through this registry, not ad hoc in a single page:

1. Prefer an existing registered symbol.
2. If a new symbol is genuinely needed, add it to the appropriate table below with
   a one-line fixed meaning before using it in prose, math, figures, notebooks,
   worked examples, or docstrings.
3. Do not reuse a registered symbol for a different meaning; choose a distinct
   symbol or an explicitly scoped local extension.
4. Keep storage-order and normalization conventions (quaternion order, reciprocal
   normalization, Euler labeling) identical to those fixed in
   [Notation and Conventions](notation_and_conventions.md).

## The Machine-Readable Half: `pytex.core.symbols`

This document fixes what a symbol *means*. `pytex.core.symbols` fixes how it is
*written*, for the surfaces that render one at runtime: a control label in the
workbench, a matplotlib axis, a line of log. Each entry carries the Unicode form,
the mathtext body without delimiters, and the same one-line meaning the tables
below give.

The two are meant to be read together, and the rule that keeps them together is
that a symbol shown to a user is **looked up, never typed**:

- A Greek letter written inline — into a service declaration, a JavaScript file,
  or a figure label — is unreviewable against this document. It is spelled three
  ways within a week (`phi1`, `Phi 1`, `φ1`), and nothing fails when it drifts.
- Naming the registered symbol instead makes the spelling a lookup, and an
  unregistered name a construction-time error rather than a typo that ships.
- Where a symbol must reach a surface that cannot import Python — the phase
  control's cell editor in the browser — the table is *served* to it, in the
  application manifest, rather than duplicated there.

The module is deliberately smaller than the tables below: it holds the symbols
the running application actually renders. A symbol defined here and not yet in
the module is registered and usable in prose, figures and worked examples; it is
added to the module at the moment some surface needs to draw it.

Two entries that look like duplicates are not. The holder tilts of a double-tilt
TEM stage and the lattice angles are both written $\alpha$ and $\beta$, and they
are unrelated quantities; they are separate registry entries with separate
meanings, which is what lets a help string, an error message, or a test say which
one a given control means even though the glyph is the same.

## Core Terms

| Term | Fixed meaning |
| --- | --- |
| reference frame | A named, domain-typed coordinate frame such as crystal, specimen, map, detector, laboratory, or reciprocal. |
| canonical Cartesian reference | The right-handed $(X, Y, Z)$ frame in which every `ReferenceFrame`'s axis vectors are expressed. |
| axis vectors | Components of a frame's three labelled axes in the canonical Cartesian reference; dimensionless orientation only, not lattice edge lengths. |
| sample frame | The rolling-geometry specimen frame with axes $\mathrm{RD}$ (rolling direction), $\mathrm{TD}$ (transverse direction), $\mathrm{ND}$ (normal direction). |
| frame transform | A typed rigid map between exactly two named frames, converting source-frame components into target-frame components. |
| frame graph | A registry of frames and declared transforms that resolves any connected pair by composing the shortest declared chain. |
| axis correspondence | A declaration, in axis labels, of which target axis each source axis lands on; equivalent to a signed permutation matrix. |
| frame triad | The drawable three-arrow representation of a reference frame, shared by 3D scenes, corner gizmos, and documentation SVG. |
| orientation | A crystal-to-specimen mapping carried by an explicit `Orientation` object. |
| rotation | A geometric active rotation that does not by itself define crystallographic source and target meaning. |
| misorientation | The orientation mapping between two orientations, before symmetry reduction. |
| disorientation | The symmetry-reduced misorientation of minimal rotation angle in the fundamental zone. |
| symmetry | Point-group-facing operator set used for orientation and direction reduction. |
| space group | Structure-facing crystallographic identity used for phases and CIF-backed construction. |
| pole figure | Distribution of crystal directions or plane normals expressed relative to specimen directions. |
| multiples of a random distribution (m.r.d.) | The scale on which a pole density or ODF value is 1 where the distribution is random. Defined by the solid-angle-weighted mean over the sampled region being exactly 1, so it is a property of an integral and not of a maximum or a sum. |
| recalculated pole figure | The pole density an ODF predicts, evaluated on the directions of a measured figure. With the *difference pole figure* (recalculated minus measured) it is the acceptance test of a pole-figure inversion. |
| RP factor | Mean relative deviation, in percent, of a recalculated from a measured pole figure over the points measured above a threshold (0.5 m.r.d. in PyTex): $RP = \frac{100}{N}\sum \lvert P_{\mathrm{calc}} - P_{\mathrm{obs}}\rvert / P_{\mathrm{obs}}$. Reported against the inverted (symmetrized) figures and against the measured ones; the gap is the cost of the sample-symmetry assumption. |
| axial sample symmetry | The fibre (cylindrical) statistical symmetry of drawn, extruded or axially read product: invariance under every rotation about the fibre axis and the two-folds perpendicular to it, the Curie group $\infty/mm$. Imposed on a pole figure exactly, as a trapezoid-weighted azimuthal average on each ring of constant tilt. Synonyms accepted: fibre, fiber, cylindrical. |
| LaboTex plate | A presentation of an ODF as every section at a fixed step over the whole symmetry-reduced Euler range, on one shared scale. |
| pole-figure sampling | Whether a pole figure's intensities are per-pole weights of a cloud of poles (**scattered poles**) or densities already evaluated at the given directions (**sampled density**). The two require different resampling estimators, so the reading is recorded rather than inferred. |
| random-standard defocusing calibration | A reflection-specific radial intensity-loss curve measured from an untextured reference specimen under the specimen scan's instrument conditions. Background is subtracted before azimuthal ring reduction and normalization to the lowest calibrated tilt; it is not a texture model. |
| pole-figure difference | The signed field $\Delta P$ obtained by subtracting one pole figure from another on a shared support. Signed, and therefore not itself a pole figure. |
| residual pole figure | A pole-figure difference between a measurement and the figure an ODF recalculates for it; the spatial form of a goodness-of-fit check. |
| solid-angle weights | Per-point integration weights making a sum over a sampled support approximate an integral over the sphere. Required whenever a mean is taken over a tilt/rotation raster, which over-samples the specimen normal. |
| inverse pole figure | Distribution of specimen directions expressed in crystal coordinates and reduced by symmetry where appropriate. |
| ODF | Orientation distribution function over orientation space. |
| fundamental zone | The symmetry-reduced subset of orientation space used for canonical orientation keys. |
| zone axis | Direct-space crystallographic direction defining an electron-diffraction viewing or incidence condition. |
| zone-axis order | The number of distinct Kikuchi band centre lines crossing a zone axis. The operational measure of how conspicuous the axis is on the screen: a four-band crossing is unmistakable, a two-band one is a guess. Distinct from the axis's indices, and the quantity a Kikuchi map sorts by. |
| Kossel cone | Either of the two cones of semi-angle $90^{\circ} - \theta_{B}$ about a plane normal, on which incoherently scattered electrons satisfy that plane's Bragg condition. Their traces are the two edges of a Kikuchi band. |
| Kikuchi map | The band-and-zone-axis network of a phase drawn on a stereographic projection of the crystal sphere, used to plan a tilt route between zone axes. Distinct from a Kikuchi *pattern*, which is one orientation on one detector in gnomonic coordinates. |
| band-followable route | A tilt path between zone axes in which every leg lies on a single Kikuchi band, so the operator has a line to track. Coincides with the geodesic, because both are defined by the plane the two axes span. |
| EBSD camera geometry | The placement of a backscatter-diffraction camera stated the way it is configured: stage tilt, camera elevation and azimuth, pattern centre, and camera distance. Built by `DiffractionGeometry.for_ebsd`, which owns the frame convention so no caller composes the stage rotation and the camera placement by hand. |
| pattern centre | The point where the camera axis meets the screen, with the camera distance, as the triple $(x^{*}, y^{*}, z^{*})$: the first two fractions of the detector extent, the third the distance as a fraction of the detector **width**. Vendors differ over the origin and the axis the fractions are taken along, so a value copied from a vendor file is not necessarily in this frame. |
| stage tilt | The rotation of the specimen about the tilt axis in an EBSD geometry, tipping the specimen normal towards the camera. Seventy degrees is the standard working point: backscatter yield rises with tilt, and so do foreshortening and depth-of-field loss. |
| holder frame | The specimen-domain frame for TEM work: rigidly attached to the specimen and the holder cartridge, coinciding with the laboratory frame at zero tilt. Not a new frame domain. |
| crystal-to-holder orientation | The rotation $\mathbf{U}$ taking crystal-frame vectors into holder-frame components; absorbs the separately unobservable specimen-mounting rotation. |
| holder tilt | A stage rotation about one of the two holder axes, $\alpha$ about the rod and $\beta$ about the cradle carried inside it. |
| tilt envelope | The set of stage positions a holder can physically reach, as a predicate with a continuous margin rather than a pair of limits. |
| diffraction rotation | The azimuth of the recorded diffraction pattern relative to the laboratory frame; instrument-specific, hysteretic in the lens settings, and not present in file metadata. |
| observation stabilizer | The rotations of the Laue class that map an observed zone plane to itself; the group up to which a single kinematic pattern determines an orientation. |
| ambiguity family | A competing hypothesis about the true orientation, of which only one is correct; distinct from a symmetry equivalent, which is a free choice. |
| powder pattern | Grid-sampled XRD spectrum built from discrete reflections and an optional broadening model. |
| multiplicity | Number of symmetry-equivalent members of a plane or direction family under the phase point group. |
| crystal scene | Reusable geometry bundle for 3D crystal rendering. |
| reciprocal star | The $*$ marking a reciprocal-space **basis vector** or reciprocal-frame axis label ($a^{*}$); never applied to Miller indices, which are already reciprocal-basis components. |
| symmetry family | The symmetry-related orbit of a plane or direction, written $\{hkl\}$ or $\langle uvw \rangle$; a single member is written $(hkl)$ or $[uvw]$. |
| overbar notation | A negative index rendered with a bar over the digit rather than a leading minus, in publication-facing output. |
| zone law | The condition $hu + kv + lw = 0$ for a direction $[uvw]$ lying in a plane $(hkl)$. |
| Bloch wave | An eigenvector of the dynamical structure matrix: a wavefield that propagates through a perfect crystal unchanged in shape, attenuated at its own rate. The many-beam solution is a superposition of them. |
| projection approximation | A dynamical calculation confined to the zeroth Laue zone. It samples the potential *projected* along the beam, whose symmetry is at least as high as the crystal's and is often strictly higher; every CBED symmetry conclusion drawn under it is unsafe. |
| anomalous absorption | The unequal absorption of the Bloch-wave branches, from the off-diagonal imaginary potential. It makes the bright-field rocking curve asymmetric in $s_{g}$ while leaving the dark-field one symmetric. |

## Core Symbols

### Frames, vectors, and rotations

| Symbol | Meaning |
| --- | --- |
| $\mathbf{v}$ | Generic vector in an explicitly named frame. |
| $\hat{\mathbf{v}}$ | Unit vector (normalized) in an explicitly named frame. |
| $\mathbf{R}$ | Rotation matrix acting actively on vectors. |
| $\mathbf{T}$ | Rigid placement of geometry into a shared world frame: $\mathbf{T}(\mathbf{x}) = \mathbf{R}\,\mathbf{x} + \mathbf{t}$ (the `Transform3D` visualization primitive). |
| $q$ | Unit quaternion in `w, x, y, z` storage order. |
| $(\phi_1, \Phi, \phi_2)$ | Bunge Euler angles. |
| $(\mathbf{n}, \omega)$ | Axis-angle pair: rotation axis $\mathbf{n}$ and angle $\omega$. |
| $\boldsymbol{\rho}$ | Rodrigues vector $\hat{\mathbf{n}}\tan(\omega/2)$; the chart in which symmetry fundamental zones are convex polyhedra. |
| $\boldsymbol{\rho}_{F}$ | Rodrigues-Frank homogeneous form $(\hat{\mathbf{n}}, \tan(\omega/2))$, whose magnitude is projective so $\omega = \pi$ stays representable. |
| $\mathbf{h}$ | Homochoric vector $\hat{\mathbf{n}}[\tfrac{3}{4}(\omega - \sin\omega)]^{1/3}$: the equal-volume chart of SO(3), a ball of radius $R_{1}$. |
| $\mathbf{c}$ | Cubochoric coordinate: the equal-volume chart mapped onto a cube of edge $a_{p} = \pi^{2/3}$, so a uniform Cartesian grid is a uniform grid of orientations. |
| $R_{1}$ | Radius of the homochoric ball, $(3\pi/4)^{1/3} \approx 1.3307$. |
| $a_{p}$ | Edge of the cubochoric cube, $\pi^{2/3} \approx 2.1450$; the cube and the ball both enclose the volume $\pi^{2}$ of SO(3). |
| $\mathbf{B}$ | Frame basis matrix whose columns are a frame's axis vectors in the canonical Cartesian reference: $\mathbf{x} = \mathbf{B}\,\mathbf{v}$. |
| $\mathrm{RD}, \mathrm{TD}, \mathrm{ND}$ | Rolling, transverse, and normal directions of the sample frame. |
| $\{hkl\}$ | Symmetry-related family of lattice planes. |
| $\langle uvw \rangle$ | Symmetry-related family of lattice directions. |

### Lattice and reciprocal lattice

| Symbol | Meaning |
| --- | --- |
| $\mathbf{a}, \mathbf{b}, \mathbf{c}$ | Direct-lattice basis vectors. |
| $a, b, c, \alpha, \beta, \gamma$ | Lattice parameters (edge lengths and angles). |
| $\mathbf{a}^{*}, \mathbf{b}^{*}, \mathbf{c}^{*}$ | Reciprocal-lattice basis vectors under the PyTex normalization rule. |
| $\mathbf{g}_{hkl}$ | Reciprocal-lattice vector associated with Miller indices $(hkl)$. |
| $\mathbf{G}$ | Direct-space metric tensor. |
| $\mathbf{G}^{*}$ | Reciprocal-space metric tensor, $\mathbf{G}^{*} = \mathbf{G}^{-1}$. Its six independent components are the free parameters of a lattice-parameter determination, because $1/d_{hkl}^{2} = \mathbf{h}^{\mathsf{T}} \mathbf{G}^{*} \mathbf{h}$ is linear in them. |
| $d_{hkl}$ | Interplanar spacing for the $(hkl)$ family. |
| $Q_{hkl}$ | $1/d_{hkl}^{2}$, the reciprocal square spacing. The quantity de Wolff's figure of merit measures discrepancies in, because it is linear in the cell parameters and so weights a given cell error equally at every angle. |

### Powder diffraction and precise lattice parameters

| Symbol | Meaning |
| --- | --- |
| $\lambda_{1}, \lambda_{2}$ | K$\alpha_1$ and K$\alpha_2$ wavelengths of a characteristic doublet. Both lines diffract from the same planes, so $\sin\theta_{2} = (\lambda_{2}/\lambda_{1})\sin\theta_{1}$ and the pair separates as $\tan\theta$. |
| $z$ | Detector zero-point error, a constant added to every measured $2\theta$. Belongs to the instrument, not the specimen. |
| $s$ | Specimen surface displacement from the diffractometer axis, in millimetres. Produces $\Delta(2\theta) = -2s\cos\theta / R$. |
| $R$ | Goniometer radius. |
| $\mu$ | Linear absorption coefficient of the specimen, governing the transparency aberration $\Delta(2\theta) = -\sin 2\theta / (2\mu R)$. |
| $\delta$ | Refractive-index decrement, $n = 1 - \delta$. Of order $10^{-5}$, which is the precision level a Cohen determination reaches, so it is not negligible there. |
| $f(\theta)$ | Extrapolation function of a precise lattice-parameter determination. Every admissible $f$ vanishes at $\theta = 90^{\circ}$, which is what makes the extrapolated cell the aberration-free one. |
| $D$ | Systematic-error (drift) coefficient refined alongside the cell, in the design column $D\,\sin^{2}\theta\,f(\theta)$. It is the same $f$ that the classical graphical construction plots $a$ against. |
| $U, V, W$ | Caglioti coefficients of the Gaussian instrumental width, $\mathrm{FWHM}^{2} = U\tan^{2}\theta + V\tan\theta + W$. |
| $\eta$ | Lorentzian mixing fraction of a pseudo-Voigt profile, $\eta L + (1-\eta) G$. |
| $M_{N}$ | de Wolff figure of merit, $Q_{N} / (2\langle|\Delta Q|\rangle N_{\mathrm{poss}})$. |
| $F_{N}$ | Smith-Snyder figure of merit, $N / (\langle|\Delta 2\theta|\rangle N_{\mathrm{poss}})$. |
| $R_{wp}$ | Weighted profile residual of a whole-pattern fit. |
| $E_{\mathrm{ph}}$ | Photon energy of a monochromatic X-ray beam, $E_{\mathrm{ph}} = hc/\lambda$ with $hc = 12.398\,419\,843$ keV Å. Distinct from $E$, Young's modulus. |
| $f_{\perp}$ | Fraction of the incident intensity polarized perpendicular to the scattering plane, giving the polarization factor $P = f_{\perp} + (1 - f_{\perp})\cos^{2}2\theta$: $\tfrac{1}{2}$ for a tube, near 1 for a synchrotron with a vertical scattering plane, near 0 with a horizontal one. |
| $P(2\theta)$ | Polarization factor of the scattered intensity. |

### Line-profile analysis: crystallite size and microstrain

Widths are full widths at half maximum (FWHM) on the $2\theta$ scale. The size $D$ here is a
separate entry from the drift coefficient $D$ of a lattice-parameter determination above; the
two never appear in one calculation.

| Symbol | Meaning |
| --- | --- |
| $2\theta$, $\theta$ | Scattering angle of a powder reflection and its Bragg angle, $\theta = \tfrac{1}{2}(2\theta)$. |
| $H_{\mathrm{m}}$ | Measured FWHM of a specimen peak, in degrees of $2\theta$. |
| $H_{\mathrm{i}}$ | Instrumental FWHM at the same angle, from the Caglioti function $H_{\mathrm{i}}^{2} = U\tan^{2}\theta + V\tan\theta + W$ fitted to a line-profile standard. |
| $\beta$ | Specimen-only FWHM, the instrument removed: $\beta^{2} = H_{\mathrm{m}}^{2} - H_{\mathrm{i}}^{2}$ (Gaussian) or $\beta = H_{\mathrm{m}} - H_{\mathrm{i}}$ (Lorentzian). In radians wherever it enters a size or strain. |
| $K$ | Scherrer shape factor, 0.9 by convention for equiaxed crystallites. |
| $D$ | Apparent crystallite size, $D = K\lambda/(\beta\cos\theta)$ per reflection (Scherrer) or $K\lambda$ over the Williamson–Hall intercept. |
| $\varepsilon$ | Microstrain, the slope of the Williamson–Hall line $\beta\cos\theta = K\lambda/D + \varepsilon\,(4\sin\theta)$. |

### Residual stress by the sin²ψ method

Standard uncertainty is written $u(x)$ throughout this section and its module, following the
GUM, because $\sigma$ is the stress. The $\psi$ and $\varphi$ here are specimen tilt and azimuth of
a diffractometer measurement; they are scoped to this section and distinct from the pole-figure
polar angle and the Bunge angles, although $\psi$ is measured from the same specimen $+Z$ axis.

| Symbol | Meaning |
| --- | --- |
| $\psi$ | Tilt of the scattering vector from the specimen surface normal $S_3$. Its sign matters when out-of-plane shear is present. |
| $\varphi$ | Azimuth of the tilt plane in the specimen surface, measured from $S_1$ towards $S_2$. |
| $\mathbf{m}$ | Specimen-frame unit scattering vector $(\cos\varphi\sin\psi, \sin\varphi\sin\psi, \cos\psi)$. |
| $\varepsilon_{\varphi\psi}$ | Lattice strain measured along $\mathbf{m}$, $(d_{\varphi\psi} - d_{0})/d_{0} = \mathbf{m}\cdot\boldsymbol{\varepsilon}\cdot\mathbf{m}$. |
| $d_{0}$ | Stress-free interplanar spacing of the stress reflection. |
| $a_{0}, c_{0}$ | Stress-free lattice parameters from which $d_{0}$ is computed. |
| $\sigma_{ij}$ | Components of the macroscopic (type I) stress tensor in the specimen frame $S_1 S_2 S_3$; tensile positive, in MPa. |
| $\sigma_{\varphi}$ | Normal stress along azimuth $\varphi$ in the surface, $\sigma_{11}\cos^{2}\varphi + \sigma_{12}\sin 2\varphi + \sigma_{22}\sin^{2}\varphi$. |
| $\tau_{\varphi}$ | Out-of-plane shear along azimuth $\varphi$, $\sigma_{13}\cos\varphi + \sigma_{23}\sin\varphi$. Splits $d$ against $\sin^{2}\psi$ into $\psi>0$ and $\psi<0$ branches. |
| $\sigma_{\mathrm{I}}, \sigma_{\mathrm{II}}$ | In-plane principal stresses, $\sigma_{\mathrm{I}} \ge \sigma_{\mathrm{II}}$. |
| $S_{1}, \tfrac{1}{2}S_{2}$ | Diffraction (X-ray) elastic constants of a reflection: $\varepsilon_{\varphi\psi} = \tfrac{1}{2}S_{2}\,\mathbf{m}\cdot\boldsymbol{\sigma}\cdot\mathbf{m} + S_{1}\operatorname{tr}\boldsymbol{\sigma}$. For an isotropic solid $S_{1} = -\nu/E$ and $\tfrac{1}{2}S_{2} = (1+\nu)/E$. Quoted in $\mathrm{TPa}^{-1}$. |
| $E, \nu$ | Young's modulus and Poisson's ratio of an isotropic solid. |
| $\Gamma$ | Cubic orientation parameter $(h^{2}k^{2} + k^{2}l^{2} + l^{2}h^{2})/(h^{2}+k^{2}+l^{2})^{2}$ on which the Reuss constants of a cubic reflection depend linearly. Numerically the $J$ of the elastic-properties table evaluated at the plane normal. |
| $a_{1}, a_{2}$ | Branch mean $(d_{+} + d_{-})/2$ and half-difference $(d_{+} - d_{-})/2$ at one $\lvert\psi\rvert$: the psi-splitting (Dölle–Hauk) evaluation. |
| $t_{i}$ | Deleted (externally studentized) residual of measurement $i$: its strain residual against the tensor fitted without it, in units of its Birge-scaled standard uncertainty. Beyond 3.5 a measurement is suggested as an outlier. |
| $u(x)$ | Standard uncertainty of $x$. |
| $\chi^{2}_{\nu}$ | Reduced chi-squared of a weighted fit; its square root scales the statistical uncertainty when it exceeds one (the Birge ratio). |

### FIB lamella planning

Scoped to `pytex.fib` and its theory note. The sample frame here is the FIB sample frame
$X_s, Y_s, Z_s$ with $Z_s$ the **outward** surface normal, built from the EBSD specimen frame by
`SurfaceGeometry`. Standard uncertainty is written $u(x)$, as in the residual-stress section.

| Symbol | Meaning |
| --- | --- |
| $\mathbf{u}_{C}$ | Unit target zone axis in the crystal frame; $U$ is its symmetry orbit, both senses. |
| $\mathbf{d}_{S}$ | Sample-frame image of an orbit member, $\mathbf{d}_{S} = \mathbf{M}\,\mathbf{g}\,\mathbf{u}_{C}$ with $\mathbf{g}$ crystal-to-specimen and $\mathbf{M}$ specimen-to-sample. |
| $\varepsilon(\mathbf{u})$ | Out-of-plane angle of a member, $\arcsin\lvert\mathbf{d}_{S}\cdot Z_s\rvert$. Distinct from strain $\varepsilon$ and from the EBSD camera elevation $\epsilon$. |
| $\varepsilon^{*}$ | $\min_{U}\varepsilon$: the residual tilt the TEM holder must supply for a vertically milled lamella. |
| $\mathbf{n}_{L}, \mathbf{t}_{L}$ | Lamella-plane normal (in the surface, the TEM beam direction) and long axis $\mathbf{t}_{L} = Z_s \times \mathbf{n}_{L}$. |
| $\theta_{S}$ | Azimuth of $\mathbf{n}_{L}$ in the sample frame, from $X_s$ towards $Y_s$, in $[0^{\circ}, 180^{\circ})$. |
| $\theta_{I}$ | The same azimuth in the SEM image frame, through the registration. |
| $\theta_{\mathrm{ion}}$ | FIB pattern rotation, $s_{R}(\theta_{S} + R_{\mathrm{st}}) + R_{0}$. |
| $T$ | Ion-column angle from the electron column (52 or 54 degrees); the milling stage tilt. |
| $s_{R}, R_{0}$ | Calibrated sense and offset of the FIB pattern rotation, measured with fiducials. |
| $R_{\mathrm{st}}$ | Stage rotation reading at milling. |
| $\phi$ | Unknown in-plane mounting rotation of the lamella about $\mathbf{n}_{L}$ on the TEM grid. Distinct from the Bunge angles and from the stress azimuth $\varphi$. |
| $L, W, D, t$ | Lamella length along $\mathbf{t}_{L}$, trench-to-trench width along $\mathbf{n}_{L}$, milling depth, and final thickness. |
| $k$ | Coverage factor of the expanded uncertainty $U = k\,u(\varepsilon^{*})$. |

### Miller indices and crystallographic geometry

| Symbol | Meaning |
| --- | --- |
| $(hkl)$ | Miller plane indices; $(hkil)$ for the four-index hexagonal form. |
| $[uvw]$ | Miller direction indices; $[uvtw]$ for the four-index hexagonal form. |
| $\mathbf{n}$ | Plane normal direction. |
| $\angle(\mathbf{n}_1, \mathbf{n}_2)$ | Angle between two plane normals (interplanar angle). |
| $\angle(\mathbf{d}_1, \mathbf{d}_2)$ | Angle between two lattice directions. |
| $m_{\{hkl\}}$ | Symmetry multiplicity of a plane family under the phase point group. |
| $\mathbf{M}$ | Direction-index correspondence matrix of an orientation relationship: $\mathbf{u}_{c} = \mathbf{M}\,\mathbf{u}_{p}$ with $\mathbf{M} = \mathbf{A}_{c}^{-1}\mathbf{R}\,\mathbf{A}_{p}$ built from the direct structure matrices. |
| $\mathbf{M}^{*}$ | Plane-index correspondence matrix of an orientation relationship: $\mathbf{h}_{c} = \mathbf{M}^{*}\,\mathbf{h}_{p}$, with $\mathbf{M}^{*} = \mathbf{M}^{-\mathsf{T}}$ so the zone law $\mathbf{h} \cdot \mathbf{u}$ is preserved. |
| $G_p$, $G_c$ | Parent and child crystal point groups, as sets of proper rotation operators. |
| $G_c \left(R\,G_p\,R^{\mathsf{T}}\right) G_c$ | Same-parent boundary fingerprint: the set of misorientations two child grains of one parent can exhibit, since $\mathbf{C}_i^{\mathsf{T}}\mathbf{C}_j = \mathbf{V}_i \mathbf{V}_j^{\mathsf{T}}$ and $\mathbf{V}_i = R\,S_{p,i}$. Each child orientation is defined only up to its own crystal symmetry, hence the double coset. |
| $\mathbf{V}_i = \mathbf{C}_i^{\mathsf{T}} \mathbf{P}_i$ | Measured parent-to-child rotation of one orientation pair, in the canonical crystal-to-specimen convention $\mathbf{C} = \mathbf{P}\,\mathbf{V}^{\mathsf{T}}$. The quantity every OR fitting and determination surface averages. |
| $G_c \mathbf{V} G_p$ | Double coset of one measured pair: all symmetry-equivalent descriptions of its parent-to-child rotation. Its maximum-trace (minimum-angle) element is the pair's disorientation description of the relationship, and is the seed for determining an OR with no nominal supplied. Not unique when the relationship's own rotation is symmetric. |

### Variant identification from one measured pair

Used by `pytex.core.variant_identification` and the workbench's step-by-step variant
identification. Orientations are crystal-to-specimen matrices throughout.

| Symbol | Meaning |
| --- | --- |
| $\mathbf{P}$, $\mathbf{C}$ | Parent and child orientation matrices, taking crystal components to specimen components. |
| $\mathbf{R}_{z}(\alpha)$, $\mathbf{R}_{x}(\alpha)$ | Elementary rotations about one coordinate axis; Bunge $\mathbf{P} = \mathbf{R}_{z}(\varphi_1)\mathbf{R}_{x}(\Phi)\mathbf{R}_{z}(\varphi_2)$. |
| $\mathbf{R}$ | Parent-to-child rotation of an orientation relationship, crystal to crystal: $\mathbf{u}_{c} = \mathbf{R}\,\mathbf{u}_{p}$ for Cartesian components. |
| $\mathbf{F}$ | Orthonormal triad $[\hat{\mathbf{x}}\;\hat{\mathbf{y}}\;\hat{\mathbf{n}}]$ of a plane-and-direction statement, so $\mathbf{R} = \mathbf{F}_{c}\mathbf{F}_{p}^{\mathsf{T}}$. |
| $\hat{\mathbf{n}}$, $\hat{\mathbf{d}}$ | Unit plane normal and unit direction vector in a crystal Cartesian frame. |
| $\hat{\mathbf{x}}$, $\hat{\mathbf{y}}$ | Triad axes: $\hat{\mathbf{d}}$ made normal to $\hat{\mathbf{n}}$ and normalized, and $\hat{\mathbf{n}} \times \hat{\mathbf{x}}$. |
| $\mathbf{V}_{\mathrm{m}}$ | Measured parent-to-child rotation of the pair, $\mathbf{C}^{\mathsf{T}}\mathbf{P}$ (the $\mathbf{V}_i$ above for one pair). |
| $\mathbf{V}_{k}$ | Rotation of variant $k$, $\mathbf{R}\,\mathbf{S}_{p,k}^{\mathsf{T}}$, in PyTex generation order. |
| $\mathbf{S}_{p}$, $\mathbf{S}_{c}$ | A proper rotation of the parent and of the child point group, $\mathbf{S}_{p} \in G_p$, $\mathbf{S}_{c} \in G_c$. |
| $\theta_{k}$ | Misfit of variant $k$: $\min_{\mathbf{S}_{c} \in G_c}$ of the rotation angle of $\mathbf{V}_{k}\mathbf{V}_{\mathrm{m}}^{\mathsf{T}}\mathbf{S}_{c}$. |
| $\theta^{*}$ | Misfit of the identified variant, $\min_k \theta_k$; $\mathbf{S}_{c}^{*}$ is the child operator achieving it. |
| $\Delta\mathbf{g}$ | Residual rotation of the identified variant, $\mathbf{V}_{k^{*}}\mathbf{V}_{\mathrm{m}}^{\mathsf{T}}\mathbf{S}_{c}^{*}$. |
| $\tau$ | Assignment tolerance: a variant is accepted when $\theta^{*} \le \tau$ and no other variant is inside $\tau$. |
| $\delta$ | Angle between the specimen-frame images of a parent and a child member a variant holds parallel. |

### Orientation and misorientation

For measured-pair OR fitting, $w_i$ is the normalized non-negative scalar evidence weight
of pair $i$ (sum one). $\mathbf{Q}_{\mathrm{OR}}$ is its quaternion scatter matrix,
$\sum_i w_i q_i q_i^{\mathsf{T}}$, distinct from the direction-index correspondence
matrix $\mathbf{M}$. The effective pair count is $1/\sum_i w_i^2$, a measure of weight
concentration; it carries no independence or confidence-interval claim.

| Symbol | Meaning |
| --- | --- |
| $g$ | An orientation (crystal-to-specimen mapping). |
| $\Delta g$ | A misorientation between two orientations. |
| $\omega$ | Disorientation angle: minimal misorientation angle over the symmetry group. |
| $\Sigma$ | Coincidence-site-lattice index of a boundary (for example $\Sigma 3$). |

### Pole figures and texture intensity

| Symbol | Meaning |
| --- | --- |
| $P_{hkl}(\mathbf{y})$ | Pole density of the plane family $\{hkl\}$ at specimen direction $\mathbf{y}$, in multiples of a random distribution. |
| $\Delta P$ | Signed difference of two pole densities on a shared support. |
| $w_i$ | Solid-angle integration weight of sampled direction $i$; weights sum to 1 over the sampled region. |
| $\psi$ | Polar (tilt) angle of a specimen direction from the specimen-frame $+Z$ axis. |
| $d_i$ | Positive random-standard defocusing factor at specimen tilt $i$, normalized to 1 at the lowest calibrated tilt. A specimen intensity is corrected as $(I_i-b)/d_i$, never $I_i/d_i-b$. |
| $\ell$ | Degree of a generalized spherical harmonic term. Diffraction pole figures determine only **even** $\ell$, which is the ghost problem and removes close to half the ODF basis. |
| $P_{\mathrm{rand}}$ | Kernel-density response a random texture produces. Dividing a raw KDE response by it is what puts a pole figure on the m.r.d. scale; it depends on the kernel halfwidth, so un-normalized figures from different kernels are not comparable. |
| $a_j$, $a_r$ | Non-negative volume fractions in a named-component ODF mixture: $a_j$ multiplies component-kernel response $j$, $a_r$ multiplies the constant random-density response, and $\sum_j a_j+a_r=1$. |
| $\mathcal{T}$ | Fundamental sector: the spherical region holding one representative of each direction orbit. The standard stereographic triangle, generalized to any point group. |
| $\mathbf{K}$ | Colour-key basis: the $3\times3$ matrix whose **columns** are the fundamental sector's corner directions. |
| $\boldsymbol{\beta}$ | Barycentric weights of a direction in the sector-corner basis, $\mathbf{K}\boldsymbol{\beta} = \hat{\mathbf{d}}_{\mathcal{T}}$. Non-negative exactly inside the sector, so the membership test and the colour are the same inequalities. Distinct from the solid-angle weight $w_i$. |
| $\mathbf{C}_{\mathrm{rgb}}$ | Corner colour matrix whose rows are the RGB triples assigned to the sector corners; the identity gives the standard red/green/blue key. |
| $\gamma_{s}$ | IPF saturation parameter. Channels are raised to $1/\gamma_{s}$, so the default $\gamma_{s} = 0.5$ squares them. A contrast control with no crystallographic content; distinct from the lattice angle $\gamma$ and the relativistic factor. |

### The Kearns parameter

| Symbol | Meaning |
| --- | --- |
| $f$, $f_{\mathrm{RD}}$, $f_{\mathrm{TD}}$, $f_{\mathrm{ND}}$ | Kearns orientation parameter along a specimen direction: the volume-weighted mean of $\cos^{2}$ of the angle between each crystal's basal pole and that direction, and hence the effective fraction of basal poles aligned with it. Bounded to $[0,1]$; exactly $1/3$ for a random texture. Distinct from the ODF density $f(g)$, which is a function on $SO(3)$. |
| $\mathbf{A}$ | Pole orientation tensor $\langle \mathbf{c}\,\mathbf{c}^{\mathsf{T}}\rangle$ of the basal-pole distribution in the specimen frame, so that $f(\mathbf{d}) = \mathbf{d}^{\mathsf{T}}\mathbf{A}\mathbf{d}$. Unit trace, which is why the Kearns parameters of an orthonormal triad sum identically to 1. The weighted counterpart of the directional-statistics orientation tensor $\boldsymbol{\Theta}$. |
| $\phi$ | Tilt of a crystal's basal pole $[0001]$ from the specimen reference direction. Distinct from the first Euler angle $\varphi_1$ and from the pole-figure azimuth. |
| $I(\phi)$ | Basal-pole density averaged over the full $360^{\circ}$ of azimuth about the reference direction — the *tilt profile*. Kearns' Eq. (5) integrates it against $\sin\phi\cos^{2}\phi$. Scale-free: only ratios of $I$ enter $f$. |
| $V_{\Delta\phi}$ | Volume fraction of crystals whose basal pole lies in the tilt band $\Delta\phi$, equal to $I(\phi)\sin\phi\,\Delta\phi$ normalized over $[0,\pi/2]$. Vanishes at $\phi = 0$ however intense the pole is there, because the band has no area. |
| $\phi_{hkil}$ | Fixed angle between the $(hkil)$ plane normal and $[0001]$, from the phase's reciprocal metric. What lets a $\theta$-$2\theta$ peak intensity be read as a basal-pole density at a known tilt. |
| $\rho$, $\beta$ | ODF kernel shrinkage: $\rho = \langle\cos^{2}\beta\rangle$ of a pole smeared by the kernel, and $\beta = (3\rho-1)/2$ the factor by which convolution scales every departure of $\mathbf{A}$ from $\mathbf{I}/3$. Here $\beta$ is a scalar shrinkage factor, distinct from the lattice angle $\beta$ and the holder tilt $\beta$. |

### Directional statistics

| Symbol | Meaning |
| --- | --- |
| $\boldsymbol{\Theta}$ | Orientation tensor $\tfrac{1}{n}\sum_i \hat{\mathbf{v}}_i\hat{\mathbf{v}}_i^{\mathsf{T}}$ of a direction set. Invariant under $\hat{\mathbf{v}} \mapsto -\hat{\mathbf{v}}$, so it is the correct summary for axial data where the resultant cancels. Unit trace. Distinct from the rigid placement $\mathbf{T}$. |
| $\lambda_1 \le \lambda_2 \le \lambda_3$ | Eigenvalues of $\boldsymbol{\Theta}$; non-negative and summing to 1. $(\tfrac13,\tfrac13,\tfrac13)$ uniform, $(0,\tfrac12,\tfrac12)$ girdle, $(0,0,1)$ cluster. A mean axis is identified only when $\lambda_3 > \lambda_2$. |

### Elastic properties

| Symbol | Meaning |
| --- | --- |
| $C_{ijkl}$, $S_{ijkl}$ | Rank-four elastic stiffness and compliance tensors in crystal-frame Cartesian coordinates. The primary representation; the $6\times6$ Voigt matrices are views of them. |
| $C_{mn}$, $S_{mn}$ | Voigt-compressed stiffness and compliance. Stiffness carries no factors; **compliance carries a factor 2 per shear index**, so $S_{mn} = f_m f_n S_{ijkl}$ with $f_m = 2$ for $m > 3$. Dropping the factors silently corrupts every shear modulus. |
| $E(\hat{\mathbf{n}})$ | Young's modulus along crystal direction $\hat{\mathbf{n}}$, $1/E = n_i n_j n_k n_l S_{ijkl}$. |
| $J$ | Cubic orientation factor $n_1^2n_2^2 + n_2^2n_3^2 + n_3^2n_1^2$; the only way direction enters cubic $E(\hat{\mathbf{n}})$. Runs $0$ along $\langle 100\rangle$ to $1/3$ along $\langle 111\rangle$. |
| $A_{Z}$ | Zener anisotropy ratio $2C_{44}/(C_{11}-C_{12})$; exactly 1 for an elastically isotropic cubic crystal. |
| $K_{V}, K_{R}$ | Voigt and Reuss aggregate bulk moduli. **Identical for cubic symmetry**, so a cubic aggregate's bulk modulus is exact rather than bounded. |
| $\mu_{V}, \mu_{R}, \mu_{H}$ | Voigt, Reuss and Hill aggregate shear moduli. Distinct from the invariant measure $\mathrm{d}\mu$ on $SO(3)$. $\mu_{H}$ is an average of bounds and is not itself a bound. |

### Slip and plasticity

| Symbol | Meaning |
| --- | --- |
| $m$ | Schmid factor $\cos\phi\cos\lambda$ of a slip system under uniaxial stress. Bounded above by exactly $1/2$, attained at $\phi = \lambda = 45^{\circ}$. |
| $\mathbf{N}^{(s)}$ | Symmetric Schmid tensor of slip system $s$, $\tfrac{1}{2}(\hat{\mathbf{d}}\hat{\mathbf{n}}^{\mathsf{T}} + \hat{\mathbf{n}}\hat{\mathbf{d}}^{\mathsf{T}})$, expressed in the sample frame. |
| $\gamma^{(s)}$ | Slip amount on system $s$; non-negative, with the two shear senses carried as separate systems. Distinct from the IPF saturation $\gamma_{s}$. |
| $\Gamma$ | Total slip $\sum_s \gamma^{(s)}$ minimised by the full-constraint Taylor problem. |
| $M$ | Taylor factor $\Gamma / \varepsilon_{\mathrm{eq}}$. Unique even when the slip combination attaining it is not. |
| $\varepsilon_{\mathrm{eq}}$ | Von Mises equivalent strain $\sqrt{\tfrac{2}{3}\boldsymbol{\varepsilon}:\boldsymbol{\varepsilon}}$. |

### Diffraction

| Symbol | Meaning |
| --- | --- |
| $\lambda$ | Radiation wavelength. |
| $\theta$ | Bragg half-angle. |
| $2\theta$ | Powder-diffraction scattering angle reported in XRD plots. |
| $F_{hkl}$ | Reflection structure-factor quantity or current PyTex proxy where explicitly stated. |
| $R_{p}$ | Unweighted powder-profile agreement factor, $\sum_i |I_{\mathrm{obs},i}-I_{\mathrm{calc},i}| / \sum_i I_{\mathrm{obs},i}$, following the IUCr pdCIF definition. |
| $R_{wp}$ | Weighted powder-profile agreement factor, $[\sum_i w_i(I_{\mathrm{obs},i}-I_{\mathrm{calc},i})^2 / \sum_i w_i I_{\mathrm{obs},i}^2]^{1/2}$, following the IUCr pdCIF definition. Distinct from an expected R factor or a full Rietveld goodness of fit. |
| $\hat{\mathbf{z}}$ | Unit zone-axis direction in direct space. |
| $u, v$ | Detector-plane plotting coordinates in SAED or detector geometry contexts. |
| $s_{g}$ | Excitation error of reflection $\mathbf{g}$: its deviation from the exact Bragg condition, measured along the zone axis in reciprocal angstrom. |
| $S_t(s_g)$ | Normalized finite-thickness amplitude shape factor for a plane-parallel foil, $\sin(\pi t s_g)/(\pi t s_g)=\operatorname{sinc}(t s_g)$; the corresponding kinematic intensity factor is $|S_t(s_g)|^2$. |
| $\xi_{g}$ | Two-beam extinction distance of reflection $\mathbf{g}$: the depth period of the intensity exchange between the transmitted and diffracted beams, $\pi V_{c}\cos\theta_{B}/(\lambda|F_{g}|)$. |
| $f_{e}(s)$ | Electron atomic scattering factor in angstrom, from the X-ray form factor by Mott-Bethe: $(Z - f_{x})/(8\pi^{2}a_{0}s^{2})$. |
| $\alpha$ | Convergence semi-angle of the illumination cone in CBED; sets the disc radius $\alpha/\lambda$ and the Kossel-Moellenstedt threshold. |
| $t$ | Foil thickness along the beam. |
| $H$ | Reciprocal-lattice layer spacing along a zone axis, $1/|\mathbf{r}_{uvw}|$; measured by the HOLZ ring radii $G_{n} \simeq \sqrt{2nH/\lambda}$. |
| $\theta_{B}$ | Bragg angle of a specific reflection, $\arcsin(\lambda/2d)$. Written with the subscript wherever it must not be confused with the generic scattering half-angle $\theta$. |
| $2\theta_{B}$ | Angular width of a Kikuchi band, exactly twice the Bragg angle and independent of detector geometry. Since $2\theta_{B} = 2\arcsin(\lambda/2d) \approx \lambda/d$, width is a *decreasing* function of spacing: the widest bands come from high-index planes and the strongest from low-index ones. |
| $\sigma$ | Stage tilt in an EBSD geometry, about the laboratory tilt axis. With the camera elevation $\epsilon$, the specimen normal projects at gnomonic radius $\tan(90^{\circ} - \sigma + \epsilon)$ — the identity that checks the whole convention. |
| $\epsilon$ | Elevation of the EBSD camera axis above the plane perpendicular to the beam. At $\epsilon = 0$ the beam lies in the screen plane and has no gnomonic image, which is correct: an EBSD camera never sees the incident beam. Distinct from $\varepsilon$, strain. |
| $\psi$ | Polar angle from the centre of a projection. Azimuthal projection radii: $\tan\psi$ gnomonic, $\tan(\psi/2)$ stereographic, $2\sin(\psi/2)$ equal-area. |
| $\delta\varphi$ | Uncertainty in the diffraction rotation: the azimuthal calibration error between the recorded pattern and the stage axes. A tilt of $\theta$ planned under this uncertainty misses by $2\arcsin(\sin(\delta\varphi/2)\sin\theta) \approx \delta\varphi\sin\theta$. |
| $\nu_{g}$ | Complex Fourier coefficient of the scaled lattice potential, $\lambda F_{g}/(\pi V_{c}\cos\theta_{g})$; the off-diagonal element of the dynamical structure matrix, with $|\nu_{g}| = 1/\xi_{g}$. Its **phase** is what distinguishes a centrosymmetric structure from a non-centrosymmetric one. |
| $\xi'_{g}$ | Absorption distance of reflection $\mathbf{g}$: the imaginary partner of $\xi_{g}$ in the complex optical potential. $\xi'_{0}$ is normal absorption (a scalar $e^{-2\pi t/\xi'_{0}}$); $\xi'_{g}$ for $g \neq 0$ is anomalous absorption. |
| $\mathbf{A}$ | Dynamical structure matrix of the coupled beam equations $\mathrm{d}\psi/\mathrm{d}z = i\pi\mathbf{A}\psi$: diagonal $2s_{g} + i/\xi'_{0}$, off-diagonal $\nu_{g-h} + i/\xi'_{g-h}$. |
| $\gamma_{j}$ | Bloch-wave excitation: the $j$-th eigenvalue of $\mathbf{A}$. Its real part locates the dispersion surface; its imaginary part is that branch's absorption coefficient. |
| $I_{\mathrm{dd}}$ | Double-diffraction intensity assigned to a kinematically forbidden reflection reached as $\mathbf{g}_{1} + \mathbf{g}_{2}$. An observability estimate, never a kinematic intensity: the kinematic intensity of such a reflection is exactly zero. |
| $c$ | Double-diffraction coupling constant scaling $I_{\mathrm{dd}}$. Absorbs what a kinematic treatment cannot supply — beam coupling strength and specimen thickness. Dimensionless, in $(0, 1]$. |
| $\Delta f$ | Objective lens defocus in high-resolution transmission electron microscopy. |
| $C_{s}$ | Spherical aberration coefficient of the objective lens. |
| $C_{c}$ | Chromatic aberration coefficient of the objective lens. |
| $\alpha_{\mathrm{obj}}$ | Objective aperture semiangle cutoff in high-resolution transmission electron microscopy. |
| $\Delta$ | Focal spread of the illumination: the width of the temporal coherence envelope, set by the chromatic coefficient $C_{c}$ together with the energy and lens-current spreads. Distinct from $C_{c}$ itself, which it is often mislabelled as: $\Delta$ has units of length at the specimen, $C_{c}$ of lens length.
| $C_{5}$ | Fifth-order spherical aberration coefficient of the objective lens. Round, like $C_{s}$: it shifts the wave aberration equally at every azimuth. |
| $C_{12}$ | Two-fold astigmatism amplitude of the objective lens, in the Krivanek aberration numbering $C_{nm}$ (order $n$, azimuthal multiplicity $m$) used by aberration correctors. Distinct from the elastic stiffness components $C_{ij}$, which carry Voigt indices and units of stress. It enters the wave aberration as $\pi\lambda q^{2}C_{12}\cos 2(\theta_{q}-\varphi_{12})$, so along $\varphi_{12}$ it is algebraically a defocus offset of $+C_{12}$ and across it one of $-C_{12}$. |
| $\varphi_{12}$ | Azimuth of the two-fold astigmatism axis in the back focal plane. |
| $C_{21}$ | Axial coma amplitude, entering the wave aberration as $\tfrac{2}{3}\pi\lambda^{2}q^{3}C_{21}\cos(\theta_{q}-\varphi_{21})$. Its single-fold symmetry makes phase transfer differ between opposite azimuths. |
| $\varphi_{21}$ | Azimuth of the axial coma axis in the back focal plane. |
| $C_{23}$ | Three-fold astigmatism (trefoil) amplitude, entering the wave aberration as $\tfrac{2}{3}\pi\lambda^{2}q^{3}C_{23}\cos 3(\theta_{q}-\varphi_{23})$. |
| $\varphi_{23}$ | Azimuth of the trefoil axis in the back focal plane. |
| $\theta_{q}$ | Azimuth in the back focal plane at which a transfer profile is cut. For a round lens every cut is identical; once $C_{12}$, $C_{21}$ or $C_{23}$ is nonzero a single cut describes one direction rather than the lens. |
| $C_{5}$ | Fifth-order spherical aberration coefficient of the objective lens. Round, like $C_{s}$: it shifts the wave aberration equally at every azimuth. |
| $C_{12}$ | Two-fold astigmatism amplitude of the objective lens, in the Krivanek aberration numbering $C_{nm}$ (order $n$, azimuthal multiplicity $m$) used by aberration correctors. Distinct from the elastic stiffness components $C_{ij}$, which carry Voigt indices and units of stress. It enters the wave aberration as $\pi\lambda q^{2}C_{12}\cos 2(\theta_{q}-\varphi_{12})$, so along $\varphi_{12}$ it is algebraically a defocus offset of $+C_{12}$ and across it one of $-C_{12}$. |
| $\varphi_{12}$ | Azimuth of the two-fold astigmatism axis in the back focal plane. |
| $C_{21}$ | Axial coma amplitude, entering the wave aberration as $\tfrac{2}{3}\pi\lambda^{2}q^{3}C_{21}\cos(\theta_{q}-\varphi_{21})$. Its single-fold symmetry makes phase transfer differ between opposite azimuths. |
| $\varphi_{21}$ | Azimuth of the axial coma axis in the back focal plane. |
| $C_{23}$ | Three-fold astigmatism (trefoil) amplitude, entering the wave aberration as $\tfrac{2}{3}\pi\lambda^{2}q^{3}C_{23}\cos 3(\theta_{q}-\varphi_{23})$. |
| $\varphi_{23}$ | Azimuth of the trefoil axis in the back focal plane. |
| $\theta_{q}$ | Azimuth in the back focal plane at which a transfer profile is cut. For a round lens every cut is identical; once $C_{12}$, $C_{21}$ or $C_{23}$ is nonzero a single cut describes one direction rather than the lens. |
| $\mathbf{g}$ | Lateral spatial frequency on the multislice Fourier grid, in Å⁻¹ with no factor $2\pi$; at a Bragg beam it is the reciprocal-lattice vector of that reflection. The CTF note writes the same frequency as $q$, which elsewhere denotes a quaternion. |
| $\sigma_{e}$ | Relativistic interaction parameter of the beam electron, $2\pi m e\lambda/h^{2}$ in V⁻¹ Å⁻¹: the phase shift per unit projected potential. Subscripted to keep it distinct from the EBSD stage tilt $\sigma$. |
| $v_{n}(\mathbf{r})$ | Projected potential of multislice slice $n$, $\int V\,dz$ over the slice, in V Å. |
| $\tau_{n}(\mathbf{r})$ | Transmission function of slice $n$, $e^{i\sigma_{e}v_{n}}$, band-limited: a pure phase grating. Written $\tau$ because $t$ is the foil thickness. |
| $\Delta z$ | Slice thickness of a multislice calculation. |
| $\mathcal{P}_{\Delta z}(\mathbf{g})$ | Fresnel propagator over $\Delta z$, $e^{-i\pi\lambda g^{2}\Delta z}$ (with a tilt ramp when the beam is tilted). |
| $\psi_{n}(\mathbf{r})$ | Electron wave at the entrance of slice $n$; $\psi_{\mathrm{exit}}$ is the wave at the exit surface. Subscripted to keep it distinct from the polar angle $\psi$. |
| $g_{\max}$ | Band limit of the multislice grid: two thirds of the Nyquist frequency, $1/(3\Delta x)$. |
| $\chi(\mathbf{g})$ | Wave aberration of the objective lens, in radians. |
| $E_{c}$, $E_{s}$ | Temporal (focal-spread) and spatial (illumination-angle) coherence envelopes of the objective-lens transfer. |
| $V_{0}$ | Mean inner potential of a crystal, in volts. |
| $u_{\mathrm{th}}$ | One-axis RMS thermal displacement of an atom, $\sqrt{B/8\pi^{2}}$; the frozen-phonon and Debye–Waller parameter. Subscripted to keep it distinct from the detector coordinate $u$. |
| $N_{\mathrm{fp}}$ | Number of frozen-phonon configurations averaged. |
| $\boldsymbol{\theta}_{\mathrm{tilt}}$ | Beam tilt $(\theta_{x}, \theta_{y})$ from the zone axis in a multislice calculation, in mrad. |

## References

### Normative

- [Notation and Conventions](notation_and_conventions.md)
- [Executable Worked Examples](executable_examples.md)
- [Reference Canon](reference_canon.md)

### Informative

- <a href="../site/concepts/technical_glossary_and_symbols.md">Technical Glossary and Symbols</a>
