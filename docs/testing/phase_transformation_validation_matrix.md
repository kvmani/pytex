# Phase Transformation Validation Matrix

This document is the authoritative validation ledger for PyTex phase-transformation workflows.

## Status Keys

- `implemented`: automated coverage and validation notes exist for the current category
- `foundational`: the implementation exists and is scientifically structured, but the external or
  literature-backed validation surface is not yet complete
- `planned`: the category is accepted but not yet validated adequately
- `n/a`: not applicable to current PyTex scope, with explanation

## Matrix

| Area | Baseline | Status | Notes |
| --- | --- | --- | --- |
| Orientation-relationship semantic contracts | Core invariant tests and canonical data-model doctrine | implemented | Parent and child phases, frames, and provenance are checked through automated tests. |
| Orientation-relationship construction from explicit plane-direction correspondence | Deterministic right-handed basis construction plus unit tests | implemented | `OrientationRelationship.from_parallel_plane_direction(...)` is covered for matrix recovery and phase mismatch rejection. |
| Named Bain correspondence helper | Deterministic correspondence construction plus cubic-phase guards | implemented | `OrientationRelationship.from_bain_correspondence(...)` is covered for the stated `(001)_p || (001)_c`, `[110]_p || [100]_c` mapping and rejects non-cubic parents. |
| Named Nishiyama-Wassermann helper | Deterministic correspondence construction plus cubic-phase guards | implemented | `OrientationRelationship.from_nishiyama_wassermann_correspondence(...)` is covered for the stated `(111)_p || (011)_c`, `[1-10]_p || [100]_c` mapping and rejects non-cubic children. |
| Variant generation and uniqueness | Internal deterministic tests plus symmetry-backed invariants | implemented | `TransformationVariant` generation is covered by unit tests and benchmark manifests. |
| Variant-indexed predicted child orientations | Internal deterministic tests and manifest-backed workflow identity | implemented | `PhaseTransformationRecord.predicted_child_orientations()` now respects explicit variant assignments. |
| Transformation manifest schema | Stable JSON schema plus round-trip tests | implemented | `TransformationManifest` now records dedicated transformation workflow context. |
| Experimental parent-candidate scoring | Internal deterministic tests and benchmark identity | implemented | Candidate-parent ranking is staged under `pytex.experimental` with explicit non-stable status. |
| Literature-tracked starter transformation families | Textbook Bain and Nishiyama-Wassermann correspondences | foundational | PyTex now tracks named literature-facing helpers and tests, but broader family breadth and curated datasets remain ahead. |
| Index correspondence (parent-child Miller mapping) | Analytic identities: defining parallelisms (KS, Bain, Burgers), inverse-transpose and zone-law invariants, round trips, KS close-packed-group counts across all 24 variants | implemented | `correspondence_direct`/`correspondence_reciprocal`, `map_plane_to_child`/`map_direction_to_child` and parent-inverses, variant tables; rationalized indices with atan2 angular residuals; hexagonal Miller-Bravais covered; worked examples in the transformation gallery. |
| OR misorientation representation | Literature axis/angle representatives: KS 42.85 deg <0.968 0.178 0.178>, NW 45.99 deg, Bain 45 deg <100> | implemented | `OrientationRelationship.misorientation()` returns the deterministic disorientation representative; pinned in tests and a worked example. |
| OR deviation metric | Analytic zero on exact synthetic children with planted-variant recovery; documented KS-GT (2.40 deg) and NW-GT (2.86 deg) separations reproduced | implemented | `or_deviation(...)` returns per-pair minimal deviations and best-variant indices with aggregate statistics; the entry point for OR fitting. |
| Parallelism finders over symmetry families | KS close-packed pairing: each of the 24 variants pairs exactly one {111} member with a {011} child plane (and one <110> member with a <111> child direction) at zero deviation | implemented | `find_parallel_planes` / `find_parallel_directions` enumerate integer symmetry orbits and report per-variant matches within tolerance as a typed `ParallelismReport`. |
| Explainable OR reports (`describe()`) | Substring-validated prose: conventions, defining parallelisms, misorientation representative, deviation statistics, variant frequencies, ambiguity flags | implemented | `describe()` on `OrientationRelationship`, correspondence results, `ORDeviationReport`, `ParallelismReport`, `VariantSelectionReport`, `ParentReconstructionReport` per the development-guide explainable-results doctrine. |
| OR fitting from measured pairs | Analytic recovery: exact GT pairs refit GT identically from both a GT and a KS starting nominal (reported nominal distance reproduces the documented 2.40 deg KS-GT separation); seeded 0.5-deg-noise fits land within 0.15 deg of truth with residuals at the noise level | implemented | `fit_orientation_relationship(...)` performs symmetry-aligned quaternion eigen-mean averaging with iterative realignment; MTEX `calcParent2Child` parity comparison and a worked example remain queued. |
| OR determination from measured pairs (TX1) | Definitional parallelisms recovered at zero deviation for KS ({111}||{011}, <110>||<111>), NW ({111}||{011}, <110>||<100>) and Burgers ((011)||(0001), <111>||<11-20>); published catalog separations reproduced (KS-NW 5.26 deg, KS-GT 2.40 deg); all five fcc->bcc catalog members and Burgers recovered from their own variants at <1e-4 deg; a random rotation matches no catalog member | implemented | `characterize_orientation_relationship(...)` / `orientation_relationship_from_euler(...)` fit without a nominal, rank the catalog, extract the statement, and return an explicit `is_conclusive` verdict. Validation is **synthetic**; measured-EBSD fixtures are outstanding. Two worked examples in the transformation gallery. |
| OR determination noise envelope | Planted KS with added Gaussian orientation scatter: conclusive identification at 0.5 and 2.0 deg; correctly reported *inconclusive* at 5.0 deg, which is comparable to the 2.40 deg KS-GT catalog spacing | implemented | The failure mode is an admitted "cannot separate the candidates", not a confident wrong name. Pinned in `tests/unit/test_or_characterization.py`. |
| Double-coset seeding of the seedless fit | Bain regression: 45 deg about <100> with three variants must refit to 45 deg and rank as Bain. Averaging independently-reduced representatives yields 26.9 deg and misreads as KS, because the maximum-trace coset element is not unique for a symmetric relationship | implemented | Seeding from one pair and aligning the rest against it breaks the ties consistently; `test_bain_survives_the_double_coset_tie` fails if that changes back. |
| Parallelism statement extraction from a rotation | Defining parallelisms of KS, NW and Burgers recovered from the rotation alone at zero deviation, deduplicated by index family, hexagonal sides labeled in four-index Miller-Bravais form | implemented | `describe_orientation_relationship(...)`. A rotation satisfies several exact low-index parallelisms at once, so the search takes a documented preference (the relationship's own defining families, or the matched catalog member's) rather than an arbitrary index-magnitude tie-break. |
| Relationship-catalog dispatch | Crystal-system dispatch table: cubic-cubic to the fcc->bcc family, cubic-hexagonal to Burgers plus Shoji-Nishiyama, hexagonal-cubic to the hcp->bcc family, cubic-orthorhombic to ferrite-cementite; unsupported pairs return `None` | implemented | `default_relationship_catalog(...)`. Cubic-cubic cannot distinguish fcc from bcc by point group, so it assumes the austenite->ferrite class and says so. |
| Variant correspondence tables (TX2) | KS packet identity: (111) austenite has 4 crystallographically distinct images across the 24 variants, 6 variants each, of which 6 give a {011} ferrite plane at zero residual — and those 6 are exactly the packet `variant_close_packed_groups` returns. A nominated <110> direction is exact in 4 of 24 (it lies in 2 of the 4 {111} planes, 2 variants each). Burgers (011)beta is basal in 2 of 12 (six packets of two) | implemented | `variant_correspondence_table(...)` handles one or many objects, both mapping senses, equivalence grouping by index family, hexagonal four-index labels, and CSV/Markdown/JSON/records export with `describe()`. Worked example in the transformation gallery. |
| Variant-table reverse sense and round trip | The child (011) maps back onto a {111} parent plane in **all** 24 KS variants (one equivalence group), unlike the selective forward map; forward-then-reverse through one variant recovers the source indices exactly | implemented | `sense="child_to_parent"` routes through `map_plane_to_parent` / `map_direction_to_parent`, so there is one index-map definition per direction. |
| Variant-table rationalization behavior | Raising `max_index` never worsens a residual (the larger candidate set contains the smaller); the set of exactly-parallel variants is identical at `max_index` 3 and 17; where the residual is zero the exact components and the reported indices are collinear to 1e-9 | implemented | Pins that the rationalization bound affects only how irrational images are labeled, never which correspondences are exact — stated in `describe()`. |
| Variant packet classification (close-packed groups) | Morito lath-martensite hierarchy: KS {111} yields four packets of six variants; Burgers {110} yields six groups of two | implemented | `variant_close_packed_groups(...)` labels variants by the parent family member each carries into exact parallelism; validated with the full 24-variant single-parent fixture below. |
| Lath-martensite structure fixture (single parent, all 24 KS variants) | Morito et al. block/packet structure: reconstruction gathers all 24 children into one parent recovered exactly; variant selection recovers every planted index; packets 4x6 | implemented | End-to-end literature-structure validation of reconstruction + selection + packet classification on one fixture. External measured-data fixtures remain queued. |
| Variant pole figures (predicted overlays) | Packet-plane coincidence: every KS variant's predicted {011} pole set contains the specimen-frame normal of its packet's parent {111} member (all 24 variants, exact) | implemented | `variant_pole_figure(...)` computes specimen-frame poles per variant under the canonical composition; `plot_variant_pole_figure(...)` renders the color-per-variant stereographic overlay. |
| OR-fitting worked example | Gallery example `or-fit-recovers-gt-from-ks-nominal`: zero residual + documented 2.40 deg KS-GT separation, computed live | implemented | Closes the queued documentation gap for `fit_orientation_relationship`. |
| Transformation deformation gradients (Bain-strain family) | Textbook Bain principal stretches (sqrt(2) a_c/a_p twice, a_c/a_p once) and volume ratio 2(a_c/a_p)^3 exact; KS/NW share Bain stretches with polar rotations 11.06/9.74 deg (the literature rigid rotations from Bain) | implemented | `deformation_gradient()` uses the nearest-integer lattice correspondence and polar decomposition; describe() reports principal strains, volume change, and residual rotation. |
| Named Shoji-Nishiyama (fcc-hcp) correspondence | Literature variant count (4, one per {111} parent plane), defining parallelism (111)->(0001) exact, one-variant-per-packet structure | implemented | `from_shoji_nishiyama_correspondence(...)` with cubic/hexagonal guards; `standard_fcc_hcp_relationships` catalog. |
| OR identification from boundaries (experimental, F7 first stage) | Synthetic microstructures: the generating relationship wins with mean fingerprint distance 0 (KS and GT cases) with >1 deg margins over all other fcc-bcc candidates; 0.3-deg noise preserves the ranking | foundational | `pytex.experimental.identify_orientation_relationship(...)` scores boundary misorientations against each candidate's double-coset intervariant fingerprint; no parent orientations required. The second stage (rotation refinement) is a separate row below. |
| OR rotation refinement from boundaries (experimental, F7 second stage) | Exact GT boundaries + KS nominal: converges to the true GT rotation (symmetry-reduced distance ~0 at the 1e-6 deg round-trip noise floor) with the 2.404 deg KS-GT update reported; 0.3-deg-noise KS boundaries + NW nominal recover KS to <0.5 deg | foundational | `pytex.experimental.refine_orientation_relationship_from_boundaries(...)`: alternates nearest-double-coset-element assignment with least-squares rotation updates on smooth $2\sin(\theta/2)$ chordal residuals (SciPy LM); rotation identifiable up to coset symmetry, distances reported symmetry-reduced. |
| Named Pitsch-Schrader (hcp-bcc) correspondence | Defining parallelism (0001)->(110) exact; literature 5.26 deg separation from the inverse Burgers relationship; 3 variants (internally derived orbit count) | implemented | `from_pitsch_schrader_correspondence(...)` with hexagonal-parent/cubic-child guards; `standard_hcp_bcc_relationships` catalog bundles PS + inverse Burgers. |
| Named Bagaryatsky and Isaichev (ferrite-cementite) correspondences | All three Bagaryatsky axis parallelisms exact in the Pnma setting ([1-1-1]->[100], [211]->[010], (0-11)->(001), Bhadeshia MST 34 (2018)); Isaichev (101)->(031) exact; symmetry-reduced Bagaryatsky-Isaichev separation 3.586 deg about exactly the cementite a-axis (literature ~3.8 deg, axial-ratio-dependent); 12 and 24 variants (internally derived orbit counts) | implemented | `from_bagaryatsky_correspondence(...)` / `from_isaichev_correspondence(...)` with cubic-parent/orthorhombic-child guards (first orthorhombic-child constructors); `standard_ferrite_cementite_relationships` catalog. |
| Named Potter (hcp-bcc) correspondence | Defining parallelisms exact: (01-11)->{110} and <2-1-10>-><111> (Potter 1973, V-N precipitates); basal-plane image residual equals the symmetry-reduced separation from inverse Burgers (1.370 deg at c/a=4.68/2.95; literature "~2 deg" is c/a-dependent); 12 variants (internally derived orbit count) | implemented | `from_potter_correspondence(...)` with hexagonal-parent/cubic-child guards; appended to the `standard_hcp_bcc_relationships` catalog. |
| Same-parent boundary fingerprint | Group-theoretic identities: the set contains the identity, is closed under child symmetry on both sides, and every one of the 276 KS variant-pair boundaries of a common parent sits at zero distance (1e-5 deg arccos floor). Literature identity: the Sigma3 relation (60 deg about <111>) is an admissible KS same-parent boundary — Morito's V1-V20 pair. Discrimination measured on 4000 uniformly random unrelated boundaries (pinned seed): 7.1% false-accept at 3 deg and 0.26% at 1 deg, against 52.8% / 28.6% for an angle-only test | implemented | `intervariant_boundary_fingerprint(...)` + `boundary_fingerprint_distances_deg(...)` (blocked GEMM kernel, bounded transient). Shared by reconstruction and OR identification. Worked example `or-ks-same-parent-boundary-fingerprint`. The false-accept rates are measured properties of the method, not literature values. |
| Map-scale parent-grain reconstruction (experimental v1) | Synthetic planted-parent recovery: three KS parents with five children each are re-grouped exactly (cross-parent edges rejected), parents recovered to 0 deg; 0.3-deg-noise case keeps the partition with residuals at the noise level. Multi-parent stress fixture: six randomly oriented parents whose cross-parent boundaries are asserted >8 deg from the fingerprint are partitioned exactly, where the previous angle-only edge test merged them | foundational | `pytex.experimental.reconstruct_parent_grains(...)`: full-rotation fingerprint edge test (axis and angle — see the row above; the earlier angle-only test is a fixed defect, recorded in the CHANGELOG as a scientific behavior change), union-find clustering followed by a single-parent consistency vote that splits coincidentally joined clusters, then quaternion-eigen-mean parent refinement; `describe()` states ambiguity caveats. Operating envelope characterized in [Reconstruction Robustness Study](reconstruction_robustness_study.md): zero false links across 48 sparse-adjacency cells (~700 trials) AND across the map-scale sweep, parent accuracy tracking sigma/sqrt(n), and a two-sided tolerance rule (>= 4x scatter, but <= ~1 deg for cubic-cubic KS on dense graphs). **Map scale:** with connectivity-only clustering the default 3.0 deg tolerance recovered only 69.7 of 100 parents under KS, because genuinely ambiguous cross-parent boundaries — not edge-test errors, whose rate is zero — merged parents. Adding the single-parent consistency vote raises that to 99.7 of 100 with 95% of grains in pure clusters, and to an exact partition at <= 1.0 deg for both KS and Burgers. Results now report `chance_link_probability` and `describe()` warns when the expected chance-link count reaches one. Literature fixtures (martensite→austenite, alpha→beta Ti) and MTEX `calcParent2Child` parity remain ahead before stabilization; the parity campaign is defined but its MTEX side is ungenerated (no MATLAB available in the development environment). |

The synthetic file-to-graph regression in `tests/unit/test_parent_grain_reconstruction.py`
also imports and serializes CTF scans with two analytic parent orientations.
Three raster layouts and four controlled scatter levels check grain sizes
from 2 to 18 pixels, physical boundary lengths, parent partitions and
orientations, and the expected splits above tolerance. The [robustness
study](reconstruction_robustness_study.md#controlled-scatter-on-irregular-grain-outlines)
records the tested limits. Measured-data and MTEX comparison remain open.

## Measured benchmark candidates (2026-12-06)

| Candidate | Independent measurements and reuse | External output and compatibility |
| --- | --- | --- |
| [Taylor et al. data, v1.0.0](https://zenodo.org/records/8348372) | The record lists CC BY 4.0. The authors measured austenite at 1000 °C before tracking martensitic and bainitic transformation. The independently acquired parent map is the physical reference, subject to registration and indexing uncertainty. [Paper](https://doi.org/10.1016/j.scriptamat.2023.115924) | The 10.4 GB 7z lists CTF frames, a format PyTex supports. The benchmark frame identities, registration, and a matching machine-readable external parent map or assignment table are unverified. |
| [Collins et al. supplement, v1](https://zenodo.org/records/10469461) | The record lists CC BY 4.0 and the study measured high-temperature austenite and room-temperature BCC in the same region of SA-540 steel. [Paper](https://eprints.whiterose.ac.uk/id/eprint/213188/) | The published reconstruction used AZtecCrystal 3.1. The archive (189,020,902 bytes, MD5 `561b75a0e197ac48e6f4c5fdad94d740`) was retrieved on 2026-12-07. Its `1. EBSD/Surface/GOI` folder holds the measured austenite, the BCC child map and the AZtecCrystal reconstruction of one field as CTF files; see the screening below. |
| [Niessen et al. MTEX supplement, v1](https://zenodo.org/records/4727072) | The record lists CC BY 4.0 and provides scripts and a mixed-phase TRIP measurement in `.cpr/.crc`. PyTex's native scan reader does not accept that format. | The paper and tutorials show MTEX estimates. The supplement's file list contains scripts and input data. A frozen numeric reconstruction paired with independent full parent assignments was not identified. [Paper](https://doi.org/10.1107/S1600576721011560) |

The Cloud proxy returned HTTP 403 for both steel archives on 2026-12-06. The
Collins archive downloaded on 2026-12-07; the Taylor archive was not retried. Resume with a specific
parent/child frame pair, reuse terms and checksums, a shared coordinate
registration and indexed overlap mask, and independently derived parent labels
and orientations from the measured parent map. For the software comparison,
obtain a frozen external result for those same child pixels or grains, with its
tool version, settings, orientation convention, and a mapping to the common
coordinates. Report measured-parent recovery separately from agreement with
the external estimate. Different tools may number the same grains differently.

## Measured screening: Collins et al. GOI field (2026-12-07)

`scripts/screen_measured_parent_reconstruction.py` reads the three GOI maps:
austenite measured at temperature (52 × 43 points, 1 µm), the room-temperature
BCC child (181 × 147 points, 0.3 µm) and AZtecCrystal's reconstruction of the
child map (its phase 3). Reading them required two reader fixes: these AZtec
files begin with a UTF-8 byte-order mark, and the reconstruction declares two
phases named "Austenite".

The comparison is by orientation only. The maps are not yet registered pixel
to pixel, so these numbers bound orientation recovery and say nothing about
parent grain shapes. The three largest measured grains are about 60° apart,
consistent with annealing twins.

| Estimate | Largest parents, disorientation to the nearest measured grain |
| --- | --- |
| AZtecCrystal 3.1 | 0.81°, 2.71°, 2.64° |
| PyTex, nominal Kurdjumov-Sachs, 2–5° tolerance | the largest parent (16–59 % of child points) lies 11.8–27.9° away |
| PyTex, nominal Nishiyama-Wassermann, 2–5° tolerance | the largest parent lies 13.5–24.4° away; at 2° a parent covering 12 % lies 0.70° away |
| PyTex, relationship refined from 135 child boundaries (2.05° update) | the largest parent lies 13.0–23.2° away |
| PyTex after the child-branch fix (2026-12-28), nominal KS, 5° | the largest parent (75.5 % of child points) lies 0.60° away; the next two 2.12° and 2.51° |
| PyTex after the fix, relationship refined from 195 boundaries, 5° | the largest parent (82.2 %) lies 0.53° away; the next two 3.50° and 1.06° |

**Root cause found (2026-12-28).** The vote and the parent refinement used only
the stored branch of each child orientation: a child is known only up to its own
symmetry (``C S_c``), so the parents it can imply are ``C S_c V_0`` for every
child operator, but only ``C V_0`` was proposed and aligned. Synthetic tests
built children exactly as ``P V^T`` and could not see it; on any measured map
most proposals were wrong parents. With the branches of planted children
scrambled, three parents came back as 25 fragments up to 48° off; after the fix
they are recovered exactly. Boundary-based OR refinement also depended on the
stored branches (0.8° on this field) and now canonicalizes each boundary first.
PyTex's variant model itself was verified on this field: with AZtecCrystal's
parent at each pixel, the forward model ``g_child = g_parent V^T`` explains the
measured children with a median misfit of 3.3° (KS), against 49° for the
transposed composition.

**Pixel-level agreement with AZtecCrystal** (its reconstruction is on the child
grid, so no registration is needed): before the fix 0–2 % of child pixels had a
PyTex parent within 3° of AZtecCrystal's; after it about 40 % (50–60 % within
5°), median 3.1–4.1°. The largest PyTex parent still spans the two largest
measured grains (40 % and 39 % of the measured map), which are about 60° apart:
the twin-related parents share child variants and merge. This is the remaining
gap; the comparison with the measured map itself is still by orientation only.

**Why the twins still merge (diagnosed 2026-12-28).** Under Kurdjumov-Sachs a
Σ3 twin pair shares six of its 24 variants exactly (the others are 10.5°,
14.9° and 20.6° apart). Of the twin's pixels that PyTex places in the matrix
parent, 98 % lie in child grains that both twins explain within 5°. Most lie in
just two child grains of about 2,000 points each (12 % of the map apiece),
which the 3° segmentation grew across many blocks. A grain mean that large
represents neither parent well, so the field is close to the resolution limit
of a grain-level method. Assigning an ambiguous grain to its neighbours' group
(added the same day) raises pixel agreement with AZtecCrystal within 5° by
1.4 to 9.8 points in four of the six settings (from 47–54 % to 49–62 %) and
leaves the other two unchanged. Changing the segmentation to 1–2° does not help (31–48 % within
3°). Assigning each child point naively to the best-fitting parent of its grain or
an adjacent grain makes it worse (30–36 % within 3°, against 37–43 % at grain
level), because single-point misfits are noisy. Closing the gap needs a
spatially regularized pixel-level assignment, as AZtecCrystal and MTEX's
variant-graph methods use; that is planned as a new capability.

**Finding (2026-12-07, superseded in part above).** PyTex's grain-graph reconstruction does not yet recover the
measured parents of this field, while AZtecCrystal does to within 3°. This is
the first test of the method against an independently measured parent, and it
fails. Leading hypotheses, untested: twin-related parents share child variants,
so clusters merge across a Σ3 boundary and the cluster's parent estimate falls
between the two; the method votes with grain means, where AZtecCrystal and
MTEX vote with pixels or variant graphs; and the 3° child segmentation may
merge variants or split blocks. Until this is resolved, parent reconstruction
stays experimental and claims no measured-data validation.

### Registered comparison procedure

The benchmark script accepts an optional registration file:

```bash
python scripts/screen_measured_parent_reconstruction.py "<GOI folder>" --registration landmarks.json
```

Supply a JSON object with one entry named `measured_parent` and another named
`external_agreement`. Each entry has paired `child_landmarks_um` and
`reference_landmarks_um` arrays of physical `[x, y]` coordinates. Identify
matching landmarks from independent spatial evidence and verify axes, units
and the specimen orientation convention before fitting. Record the landmark
provenance with the benchmark. The script fits a reference-to-child
translation from those coordinates and reports every landmark residual in
micrometres for each fit. This model requires common axes and permits an
offset. Rotation, distortion, or uncertain landmarks require independent
resolution before scoring the field.

Each indexed child centre is sampled in the containing physical reference
cell using that reference's X and Y steps. Cells are half-open on the positive
edges. Outside positions and missing cells are excluded. The output reports
the indexed child count, reference overlap and jointly scored points for each
comparison. Partition precision and recall use same-parent pixel pairs among
the jointly scored points, so arbitrary grain numbering has no effect.
Angular mean, median and 95th percentile compare the reconstructed and
reference grain means paired by registered location, with one sample per
jointly scored point. Undefined metrics are emitted as JSON `null`.

For each reference, specify a `quality_limits` object before examining results.
Choose `max_residual_um` (nonnegative) from the registration uncertainty and
`min_overlap_fraction` and `min_assignment_fraction` (both in (0, 1]) from the
support required by the study. No cutoffs have been validated for Collins.
The `support` record reports the maximum landmark residual, overlap divided by
indexed child count and scored points divided by overlap, with null for a zero
denominator. Missing limits, excessive residuals, inadequate fractions or no
scored points leave `qualified` false and give diagnostic flags. Conditional
scores remain available. Qualification concerns fit and coverage alone and
cannot establish reconstruction accuracy or independent landmark provenance.

The method was checked using planted translations, unequal steps, a missing
cell, and known split and merge cases. No new measured comparison was run.
The four annotated twin boundaries and sensitivity to a documented left-edge
exclusion still require the source maps and the spatial evidence. The
orientation-only screening result above remains the measured evidence.

## Current Posture

PyTex now has explicit transformation primitives, a dedicated manifest contract, named literature
starter correspondences, and a bounded experimental reconstruction-scoring surface. The semantics
are no longer ad hoc, but the validation posture is still foundational because broad
literature-backed families and curated reconstruction datasets are not yet in place.

## Evidence Hardening Queue

Before broader transformation algorithms move out of experimental scope, the next validation pass
should add:

- a curated orientation-relationship family ledger that records source convention, plane-direction
  correspondences, and PyTex canonical mapping
- literature-backed variant-count and variant-orbit checks beyond the starter Bain and
  Nishiyama-Wassermann helpers
- at least one small parent-reconstruction benchmark with explicit ambiguity and failure-mode notes

## References

### Normative

- `strategy.md`
- `../architecture/phase_transformation_foundation.md`

### Informative

- Porter, Easterling, Sherif, *Phase Transformations in Metals and Alloys*
- `../../benchmarks/transformation/variant_prediction_benchmark_manifest.json`
