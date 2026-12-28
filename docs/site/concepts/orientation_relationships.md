# Orientation Relationships And Index Correspondence

An orientation relationship (OR) fixes how a product ("child") crystal is
oriented relative to its parent during a phase transformation. PyTex treats OR
analysis as a flagship capability: the goal is that indices, orientations,
variants, and (eventually) map-scale reconstructions all move through one
explicit semantic model. This page covers the stable surface implemented
today.

## The three objects an OR carries

PyTex keeps three mathematically distinct objects explicit (see the
{doc}`OR analysis foundation <../architecture/orientation_relationship_analysis_foundation>`
for the full doctrine):

1. **The rigid rotation** $\mathbf{R}$ between parent and child Cartesian
   crystal frames (`parent_to_child_rotation`). It maps unit vectors and
   composes with orientations.
2. **The index correspondence** — the linear maps that carry Miller indices:
   $\mathbf{u}_{c} = \mathbf{M}\,\mathbf{u}_{p}$ for directions with
   $\mathbf{M} = \mathbf{A}_{c}^{-1}\mathbf{R}\,\mathbf{A}_{p}$ (direct
   structure matrices), and $\mathbf{h}_{c} = \mathbf{M}^{*}\,\mathbf{h}_{p}$
   for planes with $\mathbf{M}^{*} = \mathbf{M}^{-\mathsf{T}}$ (reciprocal
   bases). The inverse-transpose relation preserves the zone law
   $\mathbf{h} \cdot \mathbf{u}$, so a direction lying in a plane stays in
   the mapped plane. Correspondence matrices are generally not rotations and
   generally irrational.
3. **The transformation deformation** — `deformation_gradient()` builds the
   nearest-integer lattice correspondence and returns the parent-frame
   gradient with its polar decomposition: for fcc-bcc steel parameters the
   textbook Bain principal strains, and for KS/NW the literature rigid-body
   rotations relative to Bain ($11.06^{\circ}$/$9.74^{\circ}$) as the
   residual polar rotation.

## Composition convention

PyTex orientations map **crystal to specimen** (the normative convention in
the notation standard). The child orientation produced by a variant is
therefore

$$
g_{\text{child}} = g_{\text{parent}} \circ \mathbf{V}^{\mathsf{T}},
$$

so that corresponding parent and child crystal directions
($\mathbf{d}_{c} = \mathbf{V}\,\mathbf{d}_{p}$) point along the same
specimen direction — the physical meaning of an OR parallelism. Every
prediction, deviation, fitting, and reconstruction surface uses this
composition, crystal-symmetry equivalents act by right multiplication
($g' = g\,S$), and a regression test pins the convention against the
specimen-space parallelism identity.

## Constructing named relationships

`OrientationRelationship` ships literature constructors — Bain,
Kurdjumov-Sachs, Nishiyama-Wassermann, Greninger-Troiano, Pitsch (fcc-bcc),
Burgers (bcc-hcp), and Shoji-Nishiyama (fcc-hcp, the epsilon-martensite
relationship with 4 variants) — plus the generic
`from_parallel_plane_direction(...)` builder for user-defined ORs. Catalogs
(`standard_fcc_bcc_relationships`, `standard_bcc_hcp_relationships`,
`standard_fcc_hcp_relationships`) bundle them per phase pair.

### Two cubic-cubic relationships that are not transformations

Not every relationship between two cubic phases is a phase transformation, and
two that are not are common enough to be named rather than measured:

`from_cube_on_cube_correspondence(...)`
: $(001)_{p} \parallel (001)_{c}$ with $[100]_{p} \parallel [100]_{c}$ — the
  two lattices share all three axes, so the rotation is the identity and there
  is **one variant**. This is the coherent cubic precipitate on a cubic matrix:
  $\gamma'$ in a nickel superalloy, TiN or NbC in ferrite, an epitaxial cubic
  film on a cubic substrate. In a composite diffraction pattern every child
  reflection then lies on a parent reciprocal-lattice row, so a superlattice
  spot can only come from the child's *motif* — which is exactly the reading
  the identity rotation makes available.

`from_fcc_twin_correspondence(...)`
: $(111)_{p} \parallel (111)_{c}$ with $[1\bar{1}0]_{p} \parallel
  [\bar{1}10]_{c}$ — the coherent annealing or deformation twin of an fcc
  metal, stated as the two-fold rotation about the $\langle 111 \rangle$
  twin-plane normal. The raw rotation is $180^{\circ}$; reduced by cubic
  symmetry it is the $\Sigma 3$ misorientation, $60^{\circ}$ about
  $\langle 111 \rangle$, which is what an EBSD map reports. Four $\{111\}$
  planes give **four variants**, and two $\Sigma 3$ twins meeting produce the
  $\Sigma 9$ boundary at $38.94^{\circ}$ — a consequence the intervariant
  misorientation table returns without being told.

  Matrix and twin are the same material, and an `OrientationRelationship`
  between a phase and itself is rejected at construction, so a twin is
  expressed as two `Phase` objects differing in name — `Phase("nickel", ...)`
  and `Phase("nickel (twin)", ...)`. That is not a workaround: the twin is a
  distinct orientation domain, an EBSD map segments it as one, and naming it
  separately is what lets every variant, boundary and diffraction report say
  which domain a quantity belongs to.

Both join `standard_cubic_cubic_relationships`, which
`default_relationship_catalog` adds to the fcc→bcc family for a cubic-cubic
pair. Without them a measured $\Sigma 3$ boundary was reported as so many
degrees away from Bain, which is true and useless.

### Stating a relationship of your own

`from_parallel_plane_direction(...)` is not a lesser path than the named
constructors — it is the path all of them take. Every entry above is one call
to it with the parallelisms of its publication written down. Anything stated
that way therefore gets the same treatment as a catalogued relationship: the
misorientation, every crystallographically distinct variant, the packet
grouping, the intervariant boundary table, the variant pole figure, and the
composite diffraction pattern.

In the workbench the same is true of the **Custom** entry in every
relationship picker: choosing it takes the parent plane, child plane, parent
direction and child direction from four index boxes and builds the
relationship through this constructor. The in-plane direction need not be
exactly perpendicular to the plane normal — the normal component is removed —
so a literature statement that is only approximately self-consistent still
yields a proper rotation rather than an error.

The Variants panel additionally carries **A relationship you state yourself** as
a view in its own right (`variants.custom_relationship`). It takes the two
phases — either of which may be a loaded CIF — the two parallelisms, and a
**name**, and reports the misorientation, the variant list, the packet grouping
and the intervariant boundary spectrum together. The name is passed to this
constructor, so it is the name the relationship carries into `describe()`,
reports and figures.

## Mapping indices across the relationship

The correspondence surface answers the canonical OR questions:

- `map_plane_to_child(plane)` / `map_direction_to_child(direction)` — which
  child $(hkl)$ / $[uvw]$ corresponds to this parent plane or direction?
- `map_plane_to_parent(...)` / `map_direction_to_parent(...)` — the inverse,
  for reading product-phase measurements against parent stereography.
- `correspondence_direct()` / `correspondence_reciprocal()` — the raw
  $\mathbf{M}$ and $\mathbf{M}^{*}$ matrices, per relationship or per
  variant.
- `map_plane_across_variants(...)` / `map_direction_across_variants(...)` —
  the variant-resolved tables.

Every mapping returns the **exact** (generally irrational) target components,
the nearest primitive-integer **rationalization** (bounded index search, sign
sensitive, default bound 17 to cover the Greninger-Troiano
$\langle 5\,12\,17 \rangle$ family), and the **angular residual** between
them, so "nearly parallel" is always a quantified statement rather than an
implicit rounding.

Hexagonal phases participate with full index meaning: Burgers maps
$(110)_{\beta}$ to the basal plane $(0001)_{\alpha}$ and
$[\bar{1}11]_{\beta}$ to $[11\bar{2}0]_{\alpha}$ (stored as the
three-index $[110]$).

## Variant pole figures

`variant_pole_figure(parent_orientation, relationship, child_plane)` predicts
where every variant's child plane family lands on the specimen sphere, and
`plot_variant_pole_figure(...)` renders the color-per-variant stereographic
overlay — the standard way to read measured product-phase pole figures for
operative variants and variant selection. The prediction is pinned by the
packet-plane coincidence: each KS variant's $\{011\}$ pole set contains the
specimen-frame normal of its packet's parent $\{111\}$ member.

## Variant packets

`variant_close_packed_groups(relationship, parent_plane)` labels each variant
by the parent family member it carries into exact parallelism — the packet
classification of martensite crystallography. Kurdjumov-Sachs with the
$\{111\}$ family yields the four packets of six variants of lath martensite
(Morito et al.); Burgers with $\{110\}$ yields six groups of two.

## The OR as a misorientation, and deviation from it

`misorientation()` returns the symmetry-reduced (disorientation)
representative of the relationship — the way ORs are measured and reported
from EBSD boundary data. For Kurdjumov-Sachs this is the published
$42.85^{\circ}$ rotation about $\langle 0.968\;0.178\;0.178 \rangle$;
Nishiyama-Wassermann gives $45.99^{\circ}$ and Bain $45^{\circ}$ about
$\langle 100 \rangle$.

`or_deviation(parents, children, relationship)` quantifies how well measured
parent/child orientation pairs obey a nominal OR: for each pair it reports
the smallest child-symmetry-reduced angle to any variant prediction, plus the
winning variant index. Exact synthetic data returns zeros; children generated
with Greninger-Troiano deviate by the documented $2.40^{\circ}$ from
Kurdjumov-Sachs and $2.86^{\circ}$ from Nishiyama-Wassermann — the report's
aggregate statistics are the entry point for OR fitting.

## Which boundaries can share a parent

Reconstructing parent grains, or identifying the operative relationship from a
fully transformed microstructure, both reduce to one question: *could these two
neighbouring product grains have come from the same parent?*

The answer is exact. A child formed from parent $\mathbf{P}$ through variant
$\mathbf{V}_i$ is $\mathbf{C}_i = \mathbf{P}\mathbf{V}_i^{\mathsf{T}}$, so the
crystal-frame boundary misorientation of two same-parent children is

$$\mathbf{C}_i^{\mathsf{T}}\mathbf{C}_j = \mathbf{V}_i \mathbf{V}_j^{\mathsf{T}}.$$

Writing $\mathbf{V}_i = R\,S_{p,i}$ with $R$ the parent-to-child rotation and
$S_p$ the parent point group, the whole family collapses to $R\,G_p\,R^{\mathsf{T}}$
— the parent group *conjugated* by the OR rotation. Each child orientation is
itself defined only up to its own crystal symmetry, so the observable set is the
double coset

$$G_c \left(R\,G_p\,R^{\mathsf{T}}\right) G_c,$$

returned by `intervariant_boundary_fingerprint(relationship)`.
`boundary_fingerprint_distances_deg(...)` scores measured boundaries against it,
and a distance near zero means the two grains are consistent with a shared
parent. Both are used by `reconstruct_parent_grains` and
`identify_orientation_relationship`, so the two workflows share one definition.

**Match the rotation, not just the angle.** It is tempting to compare only the
misorientation angle against the intervariant table from
`intervariant_misorientation_angles_deg`. That discards the axis, and for a
cubic-cubic relationship the angle spectrum is dense enough over its range that
a few-degree window admits most *unrelated* boundaries: measured on uniformly
random rotations, an angle-only test at $3^{\circ}$ accepts about $53\%$ of
them for Kurdjumov-Sachs, against about $7\%$ for the full-rotation test — and
at $1^{\circ}$, $29\%$ against $0.3\%$. At map scale that difference is the
difference between resolving distinct parent grains and silently merging them.
The stricter test costs no sensitivity: true same-parent boundaries score zero
to within the $10^{-6}$-degree round-trip floor.

The set is also a useful object in its own right. The Kurdjumov-Sachs
fingerprint contains the $\Sigma 3$ twin relation — $60^{\circ}$ about
$\langle 111 \rangle$, Morito's V1–V20 intervariant pair — which is why
twin-related martensite variants are so common; this identity is pinned as a
worked example.

**The set has volume, and that bounds what reconstruction can conclude.**
Because the fingerprint occupies a finite fraction of orientation space, two
*unrelated* grains will sometimes share a fingerprint-consistent boundary by
pure coincidence — about $7\%$ of the time at a $3^{\circ}$ tolerance for
Kurdjumov-Sachs, $0.3\%$ at $1^{\circ}$. On a densely connected grain graph
each parent pair shares many boundaries, so such a coincidence is not rare, and
**no edge test can reject one** — it is indistinguishable from a genuine
same-parent boundary by construction. It is also relationship-dependent:
Burgers has 12 variants against Kurdjumov-Sachs's 24, so its admissible set is
much smaller and it tolerates far looser matching.

This is why `reconstruct_parent_grains` does not treat connectivity as proof of
a shared parent. Linked grains are only a *proposal*; each cluster is then split
by asking whether one parent orientation explains all of it, which separates a
pair joined by a coincidental boundary. That recovers most of what the
coincidence would otherwise cost — at map scale it lifts parent recovery from
about 70 of 100 to about 100 of 100 at the default tolerance. The residual
limit is the case where the ambiguity extends to the parent hypotheses
themselves.

Two details matter on measured maps. A child orientation is only known up to
its own symmetry, so a child stored as $\mathbf{C}$ implies one candidate
parent per variant, $\mathbf{C}\mathbf{S}_{c}\mathbf{V}_{0}$, and every one
of them is proposed: a measured map stores an arbitrary symmetric equivalent,
and proposing only $\mathbf{C}\mathbf{V}_{0}$ would be wrong for most grains.
And parents related by a $\Sigma 3$ annealing twin share six of the 24
Kurdjumov-Sachs variants exactly, so a child grain on a shared variant is
explained by both twins; orientation cannot decide, and such a grain joins the
group most of its neighbours belong to. The support count behind the vote is a
neighbour search among candidate parents, so memory grows linearly with the
cluster size.

`ParentGrainReconstructionResult` reports this directly as
`chance_link_probability`, and its `describe()` warns when the expected number
of chance links across the tested edges reaches one. The quantity depends only
on the relationship and the tolerance, never on the data, so it is available on
real maps where no ground truth exists. See the
[Reconstruction Robustness Study](../validation/reconstruction_robustness_study.md)
for the measured envelope.

## Fitting the operative relationship

`fit_orientation_relationship(parents, children, nominal)` goes one step
further and refines the relationship itself: each measured parent-to-child
map is aligned to the current estimate through both symmetry groups, the
aligned rotations are averaged with the quaternion eigen-mean, and the steps
iterate to convergence. Starting from a Kurdjumov-Sachs nominal on
Greninger-Troiano data, the fit recovers GT exactly and reports the
$2.40^{\circ}$ distance from the assumed nominal; on noisy data the
residual statistics quantify the fit. The returned
`OrientationRelationshipFitReport` carries the fitted
`OrientationRelationship` and a `describe()` summary.

## "I measured two phases — what is the OR?"

`characterize_orientation_relationship(parents, children)` answers the
question an EBSD user actually asks, in one call and without needing to guess
the answer first. Given paired parent and child grain-mean orientations it

1. **fits** the operative rotation, seeded from the data itself rather than
   from a nominal relationship (see below);
2. **names** it, by ranking the fit against the standard catalog for the two
   crystal systems under both symmetry groups;
3. **states** it crystallographically, recovering the parallel planes and
   directions that define it; and
4. **judges** it — `is_conclusive` is `False` unless the winner both fits
   within tolerance and leads the runner-up by more than the measurement
   scatter and its own misfit.

`orientation_relationship_from_euler(parent_euler_deg, child_euler_deg, ...)`
is the same thing taking two columns of Bunge Euler angles in degrees, which
is how the measurements usually arrive.

### The data-derived starting estimate

Each pair contributes $V_i = C_i^{\mathsf{T}} P_i$. Without a nominal
relationship the first pair is reduced to its minimum-angle representative in
the double coset $G_c V_0 G_p$; the parent symmetry operation that
distinguishes one variant from another lives inside that coset, so pairs drawn
from *different* variants still have an equivalent description close to this
one, and the alignment step finds it.

Only one pair is reduced, deliberately. Reducing every pair independently and
averaging the results looks more robust and is not: the maximum-trace element
is not unique when the relationship's own rotation is symmetric, so different
pairs land on different tied representatives whose mean is a rotation none of
them shows. Bain is the concrete failure — $45^{\circ}$ about
$\langle 100 \rangle$ with three variants averages to a meaningless
$26.9^{\circ}$, which then reads as Kurdjumov-Sachs. Seeding from one pair and
resolving the rest against it breaks the ties consistently, and a regression
test pins it.

### Reading a rotation back as crystallography

`describe_orientation_relationship(relationship)` recovers the parallel-plane
and parallel-direction clauses from a rotation alone. A rotation has three
degrees of freedom, so one plane parallelism (two constraints) plus one
in-plane direction parallelism (the third) determines it completely — which is
exactly the classical form, $(111) \parallel (011)$ with
$[10\bar{1}] \parallel [11\bar{1}]$ for Kurdjumov-Sachs, and
$(011)_{\beta} \parallel (0001)_{\alpha}$ with
$[\bar{1}11]_{\beta} \parallel [\bar{1}2\bar{1}0]_{\alpha}$ for Burgers
(hexagonal phases are labeled in four-index Miller-Bravais form).

A rotation typically satisfies *several* exact low-index parallelisms at once,
all of them true. Which one the literature quotes is a fact about the two
structures — their close-packed planes and directions — not about the
rotation, and index magnitude alone cannot recover it. So the search takes a
preference: by default, the relationship's own recorded defining families, and
for a fitted relationship, those of the catalog member it matched. The
reported deviations then *verify* the statement against the fitted rotation
instead of asserting it.

## Parallelism finders

`find_parallel_planes(relationship, parent_plane)` enumerates the parent
plane's symmetry family and reports, per variant, every child plane within an
angular tolerance of exact parallelism — under Kurdjumov-Sachs each of the 24
variants pairs exactly one $\{111\}$ member with a $\{011\}$ child plane
at zero deviation (its close-packed plane), and
`find_parallel_directions(...)` does the same for the
$\langle 110 \rangle \parallel \langle 111 \rangle$ directions. The result
is a typed `ParallelismReport` whose `describe()` prints the parallelism
table.

## "What does this plane become in every variant?"

`variant_correspondence_table(relationship, objects)` tabulates any parent
plane or direction — one, or a list — through every product variant, returning
a row per (source, variant) with the exact image, its nearest integer indices,
the angular residual between them, and an equivalence-group label that collapses
variants giving crystallographically equivalent images. `sense="child_to_parent"`
runs the map the other way, for interpreting product-phase measurements against
parent stereography.

The grouping is what turns 24 rows into a readable answer. Under Kurdjumov-Sachs
the austenite $(111)$ has exactly **four distinct images across the 24 variants,
six variants each**: the $\{011\}$ ferrite plane at zero residual — those six are
one packet in Morito's sense — and three higher-index rationalizations. The
reverse map is not selective in the same way: mapping the child $(011)$ back
lands on a $\{111\}$ parent plane in *all* 24, because every variant's own
close-packed image came from some $\{111\}$ member.

`exact_rows()` isolates the rows whose image really is the low-index object
reported, which is the physically interesting subset. Exact correspondences are
a property of the relationship and do not depend on the rationalization bound;
how the remaining irrational images group *does*, because a larger bound splits
them across more index families, and `describe()` says so.

Tables export as `to_csv(path)`, `to_markdown()`, `to_records()` (a
DataFrame-ready list of dicts) and `to_json_dict()`.

## Explainable reports

Every OR surface explains itself in convention-explicit prose:
`OrientationRelationship.describe()` states the phases and point groups, the
defining parallelisms, the misorientation representative, and the variant
count; correspondence results, deviation reports, parallelism reports,
variant selections, and parent reconstructions all carry `describe()`
methods whose statements are validated by tests (the explainable-results
doctrine of the development guide).

## Variants

`generate_variants()` enumerates the crystallographically distinct child
orientations (cube-on-cube 1; Bain 3; the coherent fcc twin 4; NW, Pitsch,
Burgers 12; KS, GT 24), and
`intervariant_misorientations(...)` gives the axis/angle table between
variants. Mapping the parent close-packed plane across all 24 KS variants
shows the expected physics: exactly the six variants sharing that
close-packed plane return $\{011\}$ with zero residual; the other eighteen
land on irrational images.

## Verified numerical examples

The executable worked examples in the
[transformation gallery](../examples/generated/transformation.md) compute the
Kurdjumov-Sachs plane correspondence and the Bain direction correspondence
live from the code and check them against their defining parallelisms. Three
more cover the relationships added above: the coherent twin against the
$\Sigma 3$ coincidence-site value, cube-on-cube against the identity, and a
custom statement of Kurdjumov-Sachs against the catalogued constructor —
which is what pins the user-defined path to the named one.

## The notebook teaching track

Three executed tutorial notebooks walk this whole surface with rendered
outputs, diagrams, and the underlying equations:

- {doc}`../tutorials/notebooks/18_orientation_relationships_fundamentals` —
  conventions, KS variants, intervariant spectrum, packets, variant pole
  figures, deviation and fitting;
- {doc}`../tutorials/notebooks/19_lattice_correspondence_and_transformation_strain`
  — index correspondence, the Bain strain rendered in 3D, polar rotations,
  the Burgers basal-on-(110) overlay;
- {doc}`../tutorials/notebooks/20_or_catalogs_identification_and_reconstruction`
  — every standard catalog with computed separations, then identification,
  rotation refinement, and parent-grain reconstruction end to end.

The scientific diagrams they embed (doctrine pipeline, variant-generation
algorithm, Bain correspondence cells, the F7/F8 pipeline, and the Burgers
family geometry) live under `docs/site/_static/or/` and are reusable in
reports and slides.
