# The PyTex Workbench: Desktop And Intranet Application

The workbench is an interactive application over the PyTex library. It ships as a desktop app and
as an intranet web app from **one codebase**: the scientific code, the service layer, and the entire
user interface are shared, and the two diverge only in how a window opens and where a saved file is
written.

The design record — including the decisions that fix the architecture — is
{doc}`../architecture/application_platform`. This page is the user guide.

## Running It

Both verbs come from the same module, and neither needs anything beyond the library's own
dependencies: the server is `http.server` from the standard library, and the frontend is
hand-written ES modules with no bundler and no third-party JavaScript.

```{code-block} console
$ python -m pytex.app desktop
```

Opens a maximized native window through `pywebview` if it is installed, and the default browser
otherwise. Maximizing by default keeps the calculation-activity bar inside the operating system's
work area; the window remains resizable down to 960 × 640. Use `--browser` to force the browser, and
`--port` to pin the loopback port.

```{code-block} console
$ python -m pytex.app serve
```

Serves the application over HTTP, on loopback by default. Pass `--host 0.0.0.0` to serve
colleagues on an intranet.

```{warning}
The application has **no authentication**. Binding it to anything other than loopback exposes every
operation to everyone who can reach the port, which is why it is not the default and has to be asked
for explicitly. Serve it only on a trusted network.
```

A third verb prints the operation manifest as JSON, which is how to script against the service layer
without a browser:

```{code-block} console
$ python -m pytex.app operations
```

### Configuring a deployment

Almost nothing about the workbench is configurable, and that is deliberate: a scientific result
must not depend on a file somebody edited. Three things are genuinely a site decision, and they
live in one optional YAML file — whether the feedback form is offered and where its record is
written, whether feedback is also forwarded through an internal SMTP relay, and whether a
first-time visitor is greeted with the tour.

`config/pytex_app.example.yml` in the repository is the annotated template. Copy it to whichever
of these the deployment prefers; the first that exists wins, and the startup log line
`Workbench configuration read from ...` names the file that actually took effect.

1. the path in the `PYTEX_APP_CONFIG` environment variable
2. `./pytex_app.yml`, in the directory the server is started from
3. `~/.pytex/pytex_app.yml`

With no file at all the application still works: feedback is collected to `~/.pytex/feedback.json`,
no e-mail is sent, and the tour is offered. An unknown key is an error at startup rather than a
warning, because the usual way to get one is a misspelling and a misspelled relay host is a relay
that silently never delivers. A relay password is never written in the file — the file names an
environment variable and the loader reads it. See {mod}`pytex.app.config`.

## What Is In It

Seven workspaces holding nineteen panels. Every one of them ships with runnable examples, so a user with
no data of their own can still exercise every feature — the manifest test executes each example, so
an example cannot rot.

| Workspace | What it answers |
| --- | --- |
| **Crystal Viewer** | What does this structure look like, with these planes and directions drawn on it? |
| **TEM Analysis** | Everything transmission-electron, in four sub-tabs (below). |
| **XRD** | Which powder peaks should this structure produce, and how do radiation and profile choices change the diffractogram? |
| **EBSD** | What is in this scan, what does its map show, where should it be believed — and how should the indexed grain be examined next? Nine sub-tabs (below). |
| **Variants** | Where do the child orientations of one parent grain point, and how do they meet? |
| **Texture** | Where does a crystal plane point across a whole polycrystal, and what is the one number that summarises it? Two sub-tabs (below). |
| **Calculator** | Interplanar angles, symmetry families, d-spacings, orientation relationships. |

The **TEM Analysis** workspace carries four sub-tabs, because they are four views of one technique
rather than four subjects:

| Sub-tab | What it answers |
| --- | --- |
| **SAED Simulator** | What pattern would this crystal give down this axis, and where do its Kikuchi bands fall? |
| **TEM Solver** | Which zone axis is this pattern, where should I go next, and can the holder get there? |
| **CBED** | What would a convergent-beam exposure of this zone show, how thick is the foil, and what is the point group? |
| **Composite SAED** | What does a two-phase SAED pattern contain, and which variant is that spot? |

The **Texture** workspace carries two sub-tabs. They are one texture read at two levels of
compression: the figures show where the poles are, and the Kearns parameter is the single
second-rank number a designer quotes from exactly that distribution.

| Sub-tab | What it answers |
| --- | --- |
| **Texture** | Where does a crystal plane point across the polycrystal — as a pole figure, an inverse pole figure, or ODF sections? |
| **Kearns parameter** | What fraction of basal poles lies along each specimen direction, by whichever of the five routes the available data supports? |

The **EBSD** workspace carries nine sub-tabs: six over one scan, followed by three tools that need
no scan. A scan opened in any of the first six is open in
all six, because it belongs to the session rather than to a panel — analysing the practice
dataset in one view while a user's own file is loaded in another would be the worst answer
available.

| Sub-tab | What it answers |
| --- | --- |
| **IPF map** | Which crystal direction lies along a specimen axis at each point, with grains, boundaries and any scalar modulation? |
| **GROD** | How far has each point turned from its own grain's reference orientation — the intragranular gradient? |
| **KAM** | How far has each point turned from its neighbours — the local deformation? |
| **Scan summary** | What *is* this scan: points, grid, step, phases, indexing quality, microstructure? |
| **Distributions** | How is grain size, boundary misorientation, KAM, GROD or a measured channel distributed? |
| **Pole figures** | Where do the measured orientations point, as the scatter rather than as a contour of it? |
| **Kikuchi simulator** | What pattern would this phase at this orientation throw onto this camera — and does my geometry look right? |
| **ECCI workflow** | From an EBSD-indexed orientation, which stage tilt and rotation place a target direction on axis for a two-beam ECCI condition? |
| **OR from grains** | Given the measured orientations of parent and product grains, what orientation relationship is this material transforming through? |

The three map tabs are one panel opened on three colourings, not three panels: every control is
present in each of them, so a reader who arrived at GROD can switch to KAM or to a
confidence-index map without changing tabs. They exist as tabs because "show me the local
misorientation" is something a user comes to the workspace to do, and a sub-tab is where they will
look for it.

The **Kikuchi simulator** and **ECCI workflow** are the odd ones out and deliberately so: they take
no scan, because they are forward and experiment-planning problems downstream of an indexed
orientation. The simulator is configured the way the microscope is
— stage tilt, camera elevation and azimuth, pattern centre and camera distance — and it states the
frame it does that in rather than implying one. See
[Kikuchi band geometry](kikuchi_geometry.md) for the convention and the arithmetic that checks it.

### The ECCI stage console

The ECCI panel puts the Kikuchi pattern and the on-axis view side by side and a **stage console**
under them, because the question the panel exists to answer is not "how far off the beam is the
target" but "which way do I move to fix it". A deviation angle answers the first and not the
second, and watching one number while nudging a control is a slow way to learn the difference.

The console holds three things. A schematic of the stage — the beam fixed, the specimen swinging by
the tilt angle, and the rotation drawn as a plan view down the specimen normal — so the numbers in
the controls have a physical picture attached. A **target tracker**: the beam at the centre of rings
drawn every fifteen degrees, the target as a point whose distance from the middle is exactly the
deviation reported in words beside it, and reaching the two-beam condition is the act of walking
that point into the bullseye. And the tilt and rotation controls themselves, as sliders that
re-simulate both views on every move.

The two arrows on the tracker are what make the controls legible. Each is the displacement the
target actually undergoes for a positive move of that control **at the current stage state**,
magnified so a degree is visible. Their lengths are not equal and their directions are not fixed:
near the pole a degree of rotation moves the target almost nowhere and its arrow shrinks to show
it, which is the single most useful thing to know when the rotation control appears to be doing
nothing. They are finite differences of the same geometry the panel simulates with, not a second
closed form, so they cannot drift away from what the stage does — a test compares each arrow with
the target's position after genuinely re-simulating at the moved state.

The stage state has exactly one home. The console owns it, the rail's generated boxes for it are
hidden, and *Solve* computes the move from wherever the console currently is.

Every panel is generated from a **self-describing operation manifest**. A capability registered in
Python appears in the interface — with its controls, its units, its help text, and its citations —
without anyone editing a menu, which is what keeps the documentation from drifting away from the
behaviour.

Press <kbd>Ctrl</kbd>+<kbd>K</kbd> to search every operation, example and material at once.

## Help, Documentation, And Appearance

Help in the Workbench is available rather than present, at three depths. The **?** beside a field
explains that input in place, from the same declaration Python validates the input against. A
**ⓘ** line explains a *view* — what a figure is, what an example set demonstrates, what a group of
controls does not change — and is closed until asked; its label names its subject, so
*Why the beam is picked first* and *Which files, in which order* can be told apart without opening
either. The **Help** button explains the active
operation, every input, the returned result and the scientific sources.

Nothing that answers a question already asked is put behind either of those. A map legend, an
empty-state message, a submission receipt and the summary of the calculation you have just chosen
stay on screen, because collapsing them would hide the answer rather than the explanation. Each operation also names
the closest canonical Sphinx page; **Read the full guide** opens that page for the theory,
conventions, worked examples and related APIs. The manifest test verifies that every operation has
a link and that its MyST source exists under `docs/site/`, so documentation moves cannot leave a
stale button behind.

The **About** button opens the identity panel: the running version, what the program is, the author
and their institute, contact addresses, and the licence with its warranty disclaimer. Every fact in
it is served by {mod}`pytex.app.about` on the application manifest, so the version shown is the
version that answered the request rather than a number typed into a page — and the licence shown is
the one `pyproject.toml` and `LICENSE` declare, which `tests/unit/test_app_about.py` checks against
both files.

The **Feedback** button opens a short form for a feature request, something that reads wrongly, a
scientific correction, or general feedback. Only the message is required: a note worth reading is
worth reading anonymously, and asking for a name suppresses exactly the frank criticism that is
most useful. The page attaches which workspace and panel were open, because "the legend is
unreadable" is a different report depending on which figure it was about.

Every submission is appended to a JSON file on the server *before* anything is sent, so a relay
that is down costs a notification rather than a note; the receipt on screen says which of the two
happened. A deployment that has configured an internal relay also e-mails it to the maintainer.
Both the invitation text and the relay are deployment settings — see
[Configuring a deployment](#configuring-a-deployment) — and a half-written note survives closing
the drawer, because people go back to look at the thing they are describing and come back.

A first visit opens with a short **tour**: the seven workspaces, where the controls come from, the
feature search, the message log, and the feedback form. Every step has a Skip button, skipping is
remembered per browser, and the tour can be reopened at any time from the Help panel. A deployment
can switch it off, or ask for it on every visit, in the same file.

The colour-theme control cycles through **Auto**, **Light**, and **Dark**. Auto follows the operating
system; an explicit choice is remembered by the shared frontend, so it behaves identically in the
browser and desktop window. On a narrow screen the masthead actions collapse to icons while
retaining their full titles and accessible names, and the workspace tabs wrap rather than
disappearing into an unmarked horizontal scroller. A grouped workspace's sub-tabs wrap the same
way, in their own strip below the masthead.

The Composite SAED panel adds an **Appearance** group below **Simulate pattern**. Filled or
unfilled circle, square, triangle, diamond, star and cross symbols, overall spot-size scale,
intensity-to-size mapping, parent colour and variant palette redraw the current result immediately.
Variant encoding can use shape, size, colour or any combination of those channels. The default
shape + size + colour mode gives every one of the 24 product variants a distinct symbol, and each
legend chip mirrors the exact marker shown in the pattern.
These are presentation choices: changing them does not run the simulation again and cannot alter
detector coordinates, indices, intensities, hover data or exports. **Perceptual intensity** keeps
weak reflections legible, **Area follows intensity** makes marker area quantitative, and
**Constant size** is useful when comparing geometry alone. The colourblind-safe cycle is the
preferred palette when colour must distinguish variants. Double-diffraction spots keep their
dashed edge when all spots are unfilled, preserving their scientific designation. The transmitted
beam is always rendered independently as a double-ring centre mark, labelled **(000) transmitted**
in the plot and **Transmitted beam (000)** in the legend.

The legend is also a visibility controller. Click any source chip to hide or restore that source;
its pressed state remains visible and keyboard focus is preserved. **Show all** restores the full
composite, **Parent only** removes every product lattice, and **Focus a variantâ€¦** retains the
parent reference plus one selected variant. Visibility is presentation-only too: hidden rows remain
in the result table and every numerical export.

The **XRD** workspace uses the same canonical phase picker to generate structure-aware powder
patterns. It exposes Cu, Mo and Co radiation, single-line or Kα1/Kα2 doublets, tabulated X-ray form
factors, Gaussian or pseudo-Voigt broadening, scan range, angular sampling and index limit. The
result retains both the sampled profile and an indexed Kα1 reflection table with $2\theta$, $d$,
multiplicity, $|F|$ and Lorentz–polarization factor. Hovering a peak reads that exported row.
Profile and reflection-stick colours, line width, area fill, labels and linear, square-root or
log-like display scaling update immediately without recomputing or altering the scientific result.
Four built-in standards demonstrate fcc indexing and Cu doublet splitting, silicon extinctions,
the wavelength shift under Mo radiation and the hcp zirconium metric.

### The shape of a control panel

A control gets the width its value needs and no more. An index box holds three monospaced
characters and a sign, which is every index anyone types, so a three-index row is three small boxes
rather than a field spanning the rail. A number, a picker, a single index row and a short text
field put their label *beside* them rather than above, which is the difference between a 36-pixel
field and a 59-pixel one — on the EBSD map panel it is the difference between the whole panel
fitting and the run button being below the fold.

The controls that keep a label above them do so for a reason rather than by omission: a text area
and a JSON editor need the full width, an add-a-row index stack grows downwards so a label pinned
to its first row would drift away from what it names, and a checkbox already carries its label
beside the box. Below 60 rem of viewport every label goes back on top rather than the control
shrinking to a width no value fits in.

### Entering Miller indices

Every plane and direction is entered one index to a box, labelled with the letter it holds: `h`,
`k`, `l` for a plane, `u`, `v`, `w` for a direction, and `h`, `k`, `i`, `l` for a four-index
hexagonal row. A parameter that takes any number of rows — the planes superimposed on a structure,
the poles of a set of pole figures — is a stack of those rows with **+ Add row** beneath and a **×**
beside each.

There is no text field to type `110` into, and the service layer refuses that form if it is sent
directly. This is not pedantry about notation. A run of digits only has one reading while every
index is a single digit: `10 10 0` written as `10100` is equally `(1, 0, 100)` and `(101, 0, 0)`,
and the wrong reading does not fail — it returns a plausible number for indices nobody entered.
Negative indices take an ordinary minus sign; PyTex writes them back with overbars, through
{mod}`pytex.core.notation`.

The SAED Simulator's zone-axis boxes always take the three-index direction `[uvw]`, including for
a hexagonal phase. Hexagonal and trigonal results use the literature-standard four-index
Miller-Bravais form `[uvtw]`, so the result shows both forms and states their equivalence. For
example, entering `[2 -1 0]` for alpha zirconium is reported as `[5 -4 -1 0]`; these are two exact
index representations of the same physical direction, not two different zone axes.

## Reading A Result

Every result carries four things, and the fourth is the one that makes the application usable as an
instrument rather than a picture generator.

1. **A prose summary** that states what was computed, with its conventions explicit. This is the
   explainable-results doctrine of `AGENTS.md` at the application surface: a result that cannot say
   in words what it means is not finished.
2. **A table**, one row per reported entity, at full precision.
3. **Notes and citations**, including the caveats that apply to the specific settings used — the
   kinematic-intensity warning appears on a monatomic phase because that is where it matters most.
4. **A live cursor readout and hover detail on every drawn entity.** Hovering a diffraction spot
   gives its indices, spacing, intensity, phase and variant; hovering a pole gives its variant,
   packet and Miller indices. The payload is the same row the CSV export writes, so what the screen
   says and what the file contains cannot disagree.

Every two-dimensional graphic uses the same inspection gestures: scroll over the graphic to zoom
about the pointer, Shift-drag (or middle-drag) to pan, and press **Fit** to restore the full figure.
The percentage in the plot toolbar is the current magnification. The Crystal Viewer uses scroll to
zoom and ordinary drag to rotate its three-dimensional camera, so it keeps its own Reset control.

The Crystal Viewer's **Object properties** section separates structure from presentation. It can
hide object classes; scale and fade atoms; recolour each species; set bond and cell edge weight;
adjust plane and direction colour/opacity; scale annotations; show or hide the axis gizmo; and tune
the studio lighting and depth cue. Atoms are shaded as spheres and bonds as cylinders by default;
**Matte** softens the highlight and **Flat** gives an intentionally diagrammatic disc-and-line view.
Azimuth and elevation move the light in screen space, while ambient, diffuse, specular, highlight
sharpness, and depth cue controls expose the professional rendering model without mixing it into
the crystallographic inputs. A change redraws the existing scene immediately—no crystallographic
service is called, and no atom, plane or index moves. Publishing the figure sends the validated
appearance object with the camera; the browser converts its screen-space light into the crystal
frame so the Python renderer uses the same camera-relative illumination, visible object classes,
colours, opacities, and relative sizes.

```{note}
The on-screen table is a **preview**: the first 200 rows, with the caption saying so. Every export
carries all of them. A texture ODF is over a thousand rows, and a scroll box with no search is not
how anyone reads a thousand numbers.
```

## The Message Log

One console is docked at the bottom of the window, and every part of the application reports into
it: the panels when a spot is picked or a control is rejected, the service layer when a calculation
starts and finishes, and Python's own `logging` — the last of which a desktop user could otherwise
never see, since a native window has no terminal behind it.

It exists because the same session's story used to be split four ways: a toast that vanished after
nine seconds, a strip that counted calculations without describing them, an error line beside a
control, and a terminal. There was no way to answer "what did the application just do, and in what
order".

Each record carries a severity, a timestamp, the surface that reported it, and structured detail:

| Level | For |
| --- | --- |
| **Progress** | A long task's percentage and estimated time remaining, e.g. `50% progress. ETA: 2 min 30 sec`. |
| **Debug** | Detail only a maintainer wants. |
| **Info** | Ordinary narration: a workspace opened, a calculation started. |
| **Important** | A result worth noticing — the number of grains found, the disc regime, where a file was saved. |
| **Success** | Something completed, with how long it took. |
| **Warning** | Something suspect that did not stop the work, such as a malformed entry in a control. |
| **Error** | Work that failed, quoting the same sentence shown beside the offending control. |
| **Critical** | A failure that leaves the application unusable, such as the server becoming unreachable. |

Collapsed, the bar shows the newest message and a count of unseen warnings and errors. Opened, the
stream filters by severity and by text, and copies as plain text for pasting into an issue. A long
task's progress ticks collapse onto a single line that counts up, rather than burying everything
else under a thousand entries.

Two delivery paths, deliberately. A call's own records ride back **on its response envelope**, so a
message about a calculation can never arrive before the result it describes; everything else —
server start-up, background work — is polled from `GET /api/log?since=<sequence>`. Merging on the
sequence number is what keeps a record delivered by both paths from appearing twice.

The rule for what belongs here: a record is a finished sentence, addressed to the researcher, with
the numbers in it. `Spot 2 is selected: coordinates are (452.48, 709.30) px.` — not
`handleClick fired`.

## Exporting

Two kinds of export, and the distinction is deliberate.

**A publication figure.** The Figure button on a plotting panel renders the same scene through
`pytex.plotting` in the journal style. The interactive view and the figure are the same geometry,
because the camera and the settings travel with the request.

Choose the format for the drawing, not by habit: a lit sphere is a mesh and a vector format writes
every facet of it, so PNG is right for the crystal viewer; a pole figure is line art, so SVG is
right there and is roughly twenty times smaller.

**Any figure, at full resolution.** Every plot frame and every figure card has a **Save** menu:

- **Download PNG** rasterizes the complete drawing (not the zoomed view) at 300 dpi of its size,
  with the long side at least 2400 px for a plot drawn in a narrow column, and raised further when
  the drawing embeds a raster so that raster is reproduced at least one output pixel per source
  pixel. A frame that holds several drawings side by side exports them as one picture.
- **Download SVG** writes the vector drawing with the page's styles written onto every element, so
  it looks the same in Inkscape or Illustrator as on screen.
- **Copy image** puts the PNG on the clipboard. Browsers allow that only on a secure origin (HTTPS
  or `localhost`), so on a plain-HTTP intranet host the copy is refused; the refusal is reported in
  the message log and the download works regardless.
- A panel whose figure *is* a computed image also offers that image at its own pixels, never
  resampled, and, where the numbers matter, at full precision:

  | Panel | Native-resolution downloads |
  | --- | --- |
  | HRTEM → Micrograph | Micrograph and power spectrum as PNG (one pixel per simulated pixel, as drawn) and as **32-bit float TIFF** (the computed intensity, and $\log_{10}(1 + \lvert\mathrm{FFT}\rvert^2)$ for the spectrum). |
  | HRTEM → Focal / thickness series | The tableau as one PNG at native pixels, and a **ZIP** of every image as PNG and 32-bit TIFF, with `series.csv` (thickness, defocus, RMS contrast, mean intensity of each image) and a `README.txt` of pixel size, orientation and units. |
  | CBED | The pattern at one pixel per simulated sample, with the current contrast and with linear intensity. |
  | EBSD maps | The map with one pixel per measurement point, without boundaries or picks drawn over it. |

  Every file opens the same way up as the panel draws it: the first row is the top of the image.
  The TIFFs are the data, not a picture of them, so they open in ImageJ/Fiji, DigitalMicrograph,
  Python or MATLAB for measurement and for comparison with an experimental image. A computed image
  has exactly the pixels the calculation used; for more pixels, refine the sampling (HRTEM accepts
  down to 0.02 Å per pixel) rather than enlarging the download.

Everything is done in the page, with no network access, so it works on an air-gapped host.

**Figures of the intermediate results.** Operations that reach their answer through several steps
return server-drawn figures of those steps — the measured data with the fitted model over it, the
residuals with their error bars, the diagnostics — each with a caption saying what is plotted and
a *What it shows* paragraph saying what it implies for this run. They are drawn once by
`pytex.app.figures`, as self-contained SVG with the text as paths, so the figure on screen, the
download and the report are the same picture.

The figures each analysis adds to the panel's own plot:

| Operation | Figures of the intermediate results |
| --- | --- |
| XRD → Determine lattice parameters | Measured scan; fitted peak profiles over the scan and each peak close up; indexing (observed against calculated lines, Δ2θ ± σ); peak-fit diagnostics; final residuals ± σ; normalized residuals with ±2σ/±3σ bands; systematic correction against 2θ ± σ; parameter correlations; cubic extrapolation ± σ; method comparison ± σ. Le Bail: observed, calculated and difference profiles. |
| XRD → Background, Rietveld, Crystallite size, Identify, Powder pattern | Background under the scan; Rietveld observed/calculated/difference, weighted residuals and parameter shifts in σ; Caglioti calibration, width decomposition, Williamson–Hall line with its ±1σ band, Scherrer sizes; every candidate's lines under the scan and its score breakdown; the pattern and the factors behind each intensity. |
| Kearns parameter (every route) | Tilt profile, volume share and the running Kearns sum ending at f; the triad against 1/3; c-axis tilt distributions with a sampling standard error; each section's scan with its reflections. |
| Measured texture | Recalculated against measured pole figures; misfit against tilt; component fractions against random. |
| TEM Solver, HRTEM, CBED | Picks against lattice nodes with magnified residuals; measured against calculated spacings and every candidate's score; the micrograph's spectrum against the lens transfer function; the defocus-thickness tableau, contrast through focus and beams against thickness; the two-beam thickness fit with its uncertainty. |
| EBSD, Variants | Indexing-quality and grain-size distributions with the CI threshold; each measured pair against the fitted orientation relationship, and the distance to every catalogued one. |

**Re-plottable numbers, and a readable account of them.** Five formats. The CSV is one row per
entity at full precision; the XLSX adds a sheet recording the inputs; the JSON is the complete
result, reloadable. The **Report** is a Markdown page written for a person rather than a program:
the answer and how far to trust it, the warnings, the figures (embedded), the evidence, the
diagnostics, the method, the exact inputs that produced it, and the citations — the thing to paste
into a notebook entry, which none of the others is. **Report + figures** is a zip of the same
report with every figure as its own SVG file and the complete result as JSON. Report, Report +
figures and JSON are offered on every result, and a result with no table at all still exports,
because the prose, the figures and the provenance are the point.

The buttons are generated from the manifest, like everything else here, so a format added in Python
appears on every result at once.

**The intermediate stages behind a result.** An analysis made of several steps also reports each
step: its own quantities, its own table, its own figures, a status mark (✓ done, ! check this
before believing what follows, i an input) and a note on how to read it. A report whose stages
name their section is read as **Result → Evidence → Diagnostics → Method → Audit details**, with
the headline numbers and any warnings above everything else; other results list their stages
under **How this result was reached**, where the first stage with a warning opens itself. The Report writes every stage as a section and the XLSX adds a `Stages` sheet plus one sheet
per stage table, so the chain of evidence survives export. Lattice-parameter determination and
phase identification report their stages today; every stage, quantity and column is defined in
{doc}`../algorithms/precise_lattice_parameter_determination` and
{doc}`../algorithms/phase_identification`, in the sections headed *Reading the workbench report*.

```{note}
In the desktop shell every export goes through a native save dialog, because an embedded web view
silently discards a browser download. Both shells announce where the file went. An export that
passes in silence is the failure this path exists to prevent.
```

## Worked Reading: Two Panels With Known Answers

Three of the panels can be checked against answers that are fixed before the calculation runs, which
makes them the right places to start.

### The variants panel, against Morito's table

Open **Variants** and run the first example. One austenite grain under Kurdjumov-Sachs produces
**24 variants**, and colouring by packet shows them falling into **4 groups of 6** — one per member
of the parent {111} family, because each variant carries exactly one {111} into exact parallelism
with a child {110}. That grouping is the packet a lath martensite micrograph shows as a block.

Switch the view to the misorientation spectrum. The 276 variant pairs collapse onto **ten discrete
disorientations**: 10.53°, 14.88°, 20.61°, 21.06°, 47.11°, 49.47°, 50.51°, 51.73°, 57.21° and
60.00°. Those are the values of Morito *et al.*, Acta Mater. **51** (2003) 1789, Table 2. Of the ten,
only three occur *within* a packet — 10.53°, 49.47° and 60° — and those three are the ones with an
exactly rational axis, ⟨111⟩ and ⟨110⟩. The 60°/⟨111⟩ pair is the Σ3 twin relation.

#### The relationship picker, and stating one of your own

Every panel that generates variants — the variant table, the pole figure, the intervariant
misorientations, the variant wall, and the composite SAED pattern — offers the same picker, so a
relationship means the same thing in all of them. Beside the classical transformation
relationships it carries two cubic-cubic entries that are not transformations at all:

| Entry | Statement | Variants |
| --- | --- | --- |
| **Cube-on-cube** | $(001)_p \parallel (001)_c$, $[100]_p \parallel [100]_c$ | 1 |
| **Coherent twin (fcc, Σ3)** | $(111)_p \parallel (111)_c$, $[1\bar{1}0]_p \parallel [\bar{1}10]_c$ | 4 |

Cube-on-cube is the coherent cubic precipitate on a cubic matrix, and its identity rotation is why
every child reflection in its composite pattern lands on a parent reciprocal-lattice row. The twin
is the annealing or deformation twin: 180° about the ⟨111⟩ twin-plane normal, which cubic symmetry
reduces to the Σ3 60°/⟨111⟩ an EBSD map reports. Run its intervariant misorientations and the table
returns 38.94° — the Σ9 boundary two Σ3 twins make, which nothing told it to expect.

The last entry is **Custom**. Four index boxes take a parent plane, a child plane, a parent
direction and a child direction, and the panel builds the relationship those parallelisms imply.
This is not a lesser path: it is the same `from_parallel_plane_direction` constructor every named
relationship in the list is one call to. A custom relationship therefore gets the whole treatment —
misorientation, variant count, packet grouping, intervariant boundaries, variant pole figure,
composite SAED. Typing Kurdjumov-Sachs into it, (111) ∥ (011) with [-101] ∥ [-1-11], reproduces the
catalogued Kurdjumov-Sachs exactly, and a worked example pins that.

The direction need not lie exactly in its plane: the normal component is removed, so a literature
statement that is only approximately self-consistent still yields a proper rotation. A direction
*parallel* to its own plane normal leaves no rotation about that normal to fix, and is refused with
the reason said on the control.

#### A relationship you state yourself, as its own view

**Custom** is an entry in every picker; **A relationship you state yourself** is the panel's own
view for the case where the user-stated relationship *is* the subject. Choose it and the four index
rows open with the panel rather than behind a disclosure, beside two phase controls and one more
box: a **name**.

The name is not decoration. It is carried into the relationship object, so it is what the title,
the prose, the `describe()` text and the exported JSON call the relationship — a statement taken
from a paper is reported under the paper's name rather than as an anonymous custom entry.

Either phase may be a built-in, a cell typed into the panel, or a `.cif` file loaded through the
shared phase control, so the everyday case — two structures downloaded as CIFs and a relationship
read off a figure caption — is four file-and-index actions with no Python. The view answers the
whole question in one place:

- the misorientation the statement implies, as an angle about an axis;
- how many crystallographically distinct child orientations one parent grain produces;
- which packet each of them falls in, under a parent family you choose;
- the discrete spectrum of boundaries those variants can make with each other.

The **Table** control chooses which of the last two is shown as rows; both are computed either way
and both are in the export, so it selects a view rather than a calculation.

The variant count is the first thing to read, because it is a consequence of the statement rather
than a setting: Kurdjumov-Sachs typed in gives 24, Nishiyama-Wassermann 12, cube-on-cube 1. A
relationship from a paper that does not return the paper's variant count has not been entered as
the paper states it. Two examples in the rail run that check — Kurdjumov-Sachs stated rather than
selected, and Pitsch-Schrader, which PyTex does not catalogue at all and which gives six variants
where Burgers gives twelve on the same beta-to-alpha zirconium pair.

Two phases are always required, and PyTex refuses a relationship between a phase and itself. A twin
or a coherent precipitate of one material is therefore stated as two phases differing in name,
which is not a workaround: the separate name is what lets a variant, a boundary or a diffraction
report say which orientation domain a number belongs to.

This is the panel's whole argument: a measured misorientation histogram from prior-austenite grains
should show peaks at those angles and nowhere else, and a peak elsewhere is a boundary between two
*different* parent grains.

### Two measured grains, and the relationship between them

The Variants panel's fifth view, **Relationship between two measured grains**, is the everyday EBSD
question run end to end. Enter two orientations as Euler angles in the convention your software
exports, pick the two phases, and it returns the rotation fitted to the pair, its distance from
every catalogued relationship, a conclusive-or-not verdict, and the relationship restated in
integers.

The defaults are an exact **Burgers** pair — a beta-zirconium grain at (30, 40, 10) and the alpha
grain its first variant produces — so the opening press demonstrates a known answer rather than
producing an unverifiable number: Burgers at zero, Shoji-Nishiyama far behind it. Load the
Greninger-Troiano example for the fcc-to-bcc ladder, where the spacings are the literature's:
Kurdjumov-Sachs at zero, Greninger-Troiano 2.40° behind it, Nishiyama-Wassermann 5.26° behind that.
Seeing the whole ladder is what makes the naming a judgement rather than an assertion.

The catalogue a run is ranked against follows the two *crystal systems*, not a global list: a
bcc-to-hcp measurement is compared with Burgers and Shoji-Nishiyama, and the martensite
relationships never appear, because a relationship defined between two cubic phases cannot be a
reading of a hexagonal product.

**Four different angles reach this one screen, and they are not interchangeable.** The panel labels
each with the word for what it measures, and the same words come from the service so the two cannot
drift apart:

| Shown as | What it measures |
| --- | --- |
| Scatter (mean residual) | How far the measured pairs sit from one fitted rotation. **Zero for a single pair, by construction** — one pair cannot be contradicted by its own residual, and the summary says so rather than letting a zero read as a quality claim. |
| Catalogue distance | How far the fit sits from a named relationship, symmetry-reduced. This is what identifies it. |
| Cost of writing it | What restating the fit in integers costs: the symmetry-reduced angle between the integer statement and the fit. |
| Clause deviation | How far one index pair sits from the exact image of its parent object. |

**The integer statement is an idealization, and the card says its price beside it.** Run the second
example: the pair is exact Greninger-Troiano, the panel names it correctly at zero — and the integer
statement, held to index two, comes out as the *Kurdjumov-Sachs* one, because Greninger-Troiano has
no low-index direction pair. Writing it that way costs 2.40°, exactly the separation between the two
relationships. Reported without that number it would read as a measurement of Kurdjumov-Sachs. Raise
the index bound and the cost falls as the indices get untidier; the trade is the user's to make, so
it is shown rather than decided. See {doc}`../theory/orientation_relationship_determination`.

### Seeing the measured pair, and what the idealization costs

The sixth view, **Both measured grains, in the specimen frame**, is the picture of the answer the
previous one gives in numbers. Three things about it are the measurement's doing rather than
presentation choices.

**The world frame is the specimen frame.** Both crystals are placed by their measured orientations,
so the triad in the corner reads RD, TD, ND — not a, b, c as in the catalogue views, where the world
frame is the parent crystal frame. Read in the wrong frame, every placement in this picture would be
wrong. One camera turns both, and for a stronger reason than in the catalogue views: the relative
placement came from the data, so there is nothing to lock.

**Each parallelism is drawn twice.** A catalogue relationship holds its plane and direction parallel
exactly, so one patch says everything. A measured pair does not: the parent-side object and the
child-side object sit a clause deviation apart. Both are drawn, in the two phase colours, so the
visible gap between them *is* the deviation — and the legend says so, in those words, because a
doubled patch should read as the point rather than as a rendering fault. Drawing one side would show
a parallelism the measurement does not have.

**The idealization is a third crystal, not a substitute.** With *Also place the idealized child* on,
the child is drawn a second time in grey, where the integer statement would put it. Run the *What
2.4 degrees looks like* example: the pair is exact Greninger-Troiano, and the grey child stands
2.40° from the orange one — the cost of writing the relationship with Kurdjumov-Sachs indices, as a
rotation of a crystal rather than a number in a table. The status line reports the same angle, and a
test asserts the two agree, since they are one quantity reached by two routes.

### The variant wall, and the pair view behind it

The Variants panel offers views of two kinds. Two are figures of where the variants *point* — the
pole figure and the misorientation spectrum, described above. Two more show what the variants *are*,
as crystals.

The panel's canonical case, and its default throughout, is **Burgers bcc-to-hcp in zirconium**. It
is the default for a reason worth stating: its two phases belong to *different crystal systems*, so
the default exercises the surfaces a cubic-to-cubic case leaves untested — four-index
Miller-Bravais labels, a hexagonal child frame, and a packet family that is {110} rather than {111}.
Twelve variants in six packets of two also fit on one screen at a size where the plane drawn on them
can actually be seen; twenty-four do not.

**Parent and every variant** is the wall. The parent stands in its own reference panel, and beside
it one panel per variant — twelve for Burgers, twenty-four for Kurdjumov-Sachs — all at one camera.
Each panel is a *pair*, not a thumbnail:

- The **parent is drawn in every panel**, ghosted, beside its variant. The parallelism is a statement
  about two crystals, so both have to be in the picture; the reference panel says what "no rotation"
  looks like, which is what relative judgement needs.
- The **plane and direction are drawn on both crystals**. This is exact rather than decorative: the
  two objects are parallel by construction, and a parallel object is unchanged by the translation
  that separates the crystals, so the second copy is the same plane drawn where the second crystal
  is. Drawing it once would put the whole statement on one crystal and leave the other unmarked.
- **Both crystal frames are drawn**, each in its phase's colour and its phase's notation — `a b c`
  for the cubic parent, `a1 a2 c` for the hexagonal child. A single triad in a two-crystal figure is
  worse than none, because it will be read as belonging to whichever crystal the reader is looking
  at, and half the time that is the wrong one.

Under each panel is the part that can be checked: the variant's index and packet, the **specific**
plane and direction pair *that* variant holds parallel, the **Euler angles** that placed it with the
parent at (0, 0, 0), and its rotation stated as an angle about an axis named against the **parent
basis and the child basis alike** — the same physical axis, indexed two ways, each label carrying
how far it sits from the exact axis, because an OR axis is not in general rational in either basis.

The wall's bar states the camera lock, which was always real and previously invisible: dragging any
panel turns all of them, so what is compared between panels is orientation and never framing. Its
presets put the shared parent frame in a named orientation — down `a`, `b` or `c` — plus one
**edge-on** preset per packet, which is exact in that packet's panels and says which plane it is
exact for. There is deliberately no "edge-on to every panel's plane" button: one camera cannot be
edge-on to twelve different {110} members at once, and a control promising it would be wrong in
eleven panels out of twelve.

One number is stated once, for the whole wall rather than per panel: the symmetry-reduced
**disorientation**, 45.29° for Burgers. It is the same for every variant — it names the
relationship, not the variant — and repeating it under twelve pictures would suggest the panels
could disagree about it. What distinguishes the variants is the *axis* of their rotation and *which*
family member they carry into parallelism, and those are per panel.

**Parent and one variant** is the same figure with one variant in it, opened by clicking any panel
of the wall. With room to state them, the facts move under the picture in full rather than into
tooltips, and the status line reads out how far each parallel plane is from **edge-on** and each
parallel direction from **end-on** — because a plane two degrees off edge-on looks edge-on, and no
picture can tell you otherwise.

**A hexagonal phase is drawn as its prism.** Three rhombic cells about one atomic column — the
figure every textbook draws — rather than the single 120-degree rhombus the lattice is written on,
which shows a third of it and in which the sixfold symmetry cannot be seen. The prism's axis goes
through a column of atoms, so the six corner columns are occupied; centred on the cell origin
instead, a phase whose sites sit at (1/3, 2/3) — which is how hcp is usually written — would draw a
prism with empty corners. Switch **Draw hexagonal phases as the prism** off for the rhombic cell.
Cubic and other phases are unaffected, because there is no prism to draw.

**Every overlay is clipped to the cell it belongs to.** A plane overlay is a statement about a
lattice, so it is drawn where that lattice is: it enters the cell through one edge and leaves
through another, and no part of it lies outside the crystal. The member of the family drawn is the
one with the **largest cross-section** through the box, which is what a reader means by "the (110)
plane of this cell". With the prism on, the cell in question is the prism: a basal plane comes out
as the hexagon, not as the rhombus inside it. The parallel direction is drawn as a **chord of that plane** — the claim a
plane-and-direction pair makes is that the direction lies in the plane, and clipped to the polygon
the arrow demonstrates it instead of merely having the right slope.

Switch **Draw the plane normals** on and each patch gains an arrow from its centre, exactly one
interplanar spacing long, dashed and in a fourth colour. The length is the measurement: it spans
the gap to the next plane of the family, and the label quotes the same *d*. The colour and the dash
are there because a normal is a construction line — it is not one of the objects the two crystals
hold parallel, and drawn like one it would be read as one.

Three further things are worth stating rather than leaving to be noticed.

**The overlay carries the variant's own indices.** Each variant holds a *different* member of the
parent family parallel, so the plane named under each panel changes across the wall — six values
over the twelve Burgers panels, one per packet, and the packet swatch beside it agrees. Quoting the
relationship's nominal pair on every panel would give twelve pictures that look right and are wrong
for eleven of them. The overlay drawn *on* the crystals carries the same pair text as the caption,
in the same notation, so a hexagonal plane cannot appear as `(001)` in the picture and `(0001)`
underneath it.

**Colour is the phase, not the element** — and the shared plane and direction are neither phase's
colour. The two phases of an orientation relationship are usually the same element: austenite and
ferrite are both iron, and both zirconium phases are zirconium. Colouring by species would paint
both crystals one colour and leave a blob in which no parallelism can be read. The parallel objects
belong to neither crystal — they are the statement being made about both — so they are drawn in a
third and a fourth colour, and the legend says all four things in those words.

**All the crystallography is still in Python.** The one-up view arrives with both structures already
placed in the parent frame, so one camera drives them and cannot drift between them. The wall
arrives as the two structures *once*, in their own crystal frames, plus one 3×3 placement matrix per
variant: sending twenty-four placed copies of both crystals would be tens of megabytes to say what a
matrix multiply says exactly, and applying one of those matrices is the same arithmetic the camera
already does. The two agree by test — the matrix the wall uses for variant *k* is the one the one-up
view places variant *k* by — because a grid and a detail view that disagreed would be worse than
either alone.

### Determining the relationship from measured grains

The **OR from grains** sub-tab of the EBSD workspace answers the question the Variants panel's
catalogue views assume: *which* relationship is this material transforming through? Its input is a
table of measured orientations — one parent grain and one product grain per row, as they come out of
an indexing run — and its output is the fitted rotation, the name of the catalogued relationship it
matches, the statement in integers, and the coincident planes and directions the fit admits.

**The input is a table, and that is the point.** A single pair fits any rotation *exactly*: its
residual is zero by construction, so one pair can never be contradicted by its own data and gives no
evidence that the relationship is real. Several pairs give a **scatter**, which is the only number in
the answer that says whether the fit means anything. Rows can be added, removed, or pasted in
wholesale, because what a user has is a column of Euler angles from OIM, AZtec or MTEX rather than
six numbers to retype. Paste six Euler angles per row, or add a seventh column containing
the relative evidence weight. Six-column input receives weight 1. A malformed row rejects
the entire paste and leaves the text available for correction; it is never silently omitted.

**Inspect measurement evidence before naming the relationship.** Leave the weights at 1
unless there is an independently justified reason to change them. Set a pair's weight to
zero to exclude a suspected mismatch while keeping its angles, residual and variant
assignment in the result. Record the reason alongside the exported inputs. The verdict uses
weighted scatter; the result also preserves the ordinary mean and maximum over all pairs.
Compare the answers before and after an exclusion rather than choosing weights to obtain
a preferred catalogue name. The effective pair count describes concentration of weights,
not independent grains or a confidence interval. See the
[computed examples](../examples/generated/weighted-or-fitting.md) and
[weighted fitting theory](../theory/orientation_relationship_determination.md).

**Pairs from different variants are welcome.** One positive-weight measured rotation supplies
the minimum-angle seed; the remaining pairs are aligned to the current estimate through both
crystal symmetry groups before averaging. This absorbs the parent symmetry operation that
distinguishes variants without independently choosing incompatible symmetry branches. Three product
grains inside one parent, on three different variants, therefore fit *one* rotation with no scatter —
which is essential, because on a real map the grains inside one parent are on different variants by
definition.

The defaults are three exact Burgers pairs — one beta grain and three alpha grains grown from it
through variants 1, 5 and 9 — so the panel opens on an answer that can be checked: Burgers, at zero,
with zero scatter, leading the runner-up by tens of degrees. The second example perturbs the same
grains by a few tenths of a degree, which is what a well-calibrated map delivers; the name survives
and the scatter appears, which is what having more than one pair is *for*.

The answer is laid out verdict first, evidence after:

| Block | What it is for |
| --- | --- |
| The verdict | The relationship, whether the naming is conclusive, the fitted rotation with its axis named in both crystal bases, the scatter, and the lead over the runner-up. |
| The ladder | Every catalogued relationship for these two crystal systems as a bar, with the naming tolerance drawn on as a rule. "Is it Burgers or Shoji-Nishiyama" is a comparison of magnitudes against a threshold, which is what a bar chart with a rule on it says. |
| The statement | The relationship written the way a paper writes it, with each clause's deviation and the total price of writing it in integers. |
| The coincidences | The candidate plane and direction pairs, **ranked, runners-up included**. A winner alone cannot say whether it led by a mile or was drawn from a near-tie, and those are different situations for anyone about to write the relationship down. |
| The pairs | One row per measured pair: its residual, and which variant of the fitted relationship it sits on, with the distance to that variant. A large distance means the pair does not belong to this parent at all — worth seeing rather than rounded away to an index. |

**Naming is deliberately conservative.** A relationship is called conclusive only when it fits within
the tolerance *and* leads the runner-up by more than the data's own scatter. Two relationships a
degree apart cannot be told apart by data that scatters by two, and the honest answer is to say so
rather than to name the nearer one.

Once the relationship is identified, **Open this relationship in the variant wall** carries it into
the Variants workspace and draws it. What crosses is the *name* and the two phases, not the fitted
rotation: the wall draws catalogued relationships, and quietly substituting a fitted rotation for the
catalogue entry would leave the picture and its caption describing different things.

### The measured-texture panel, loaded once

The **Texture** workspace opens on **Measured texture**. Its rail holds everything the analysis
needs — the XRDML pole-figure files, the plane of each, the phase (and so the crystal symmetry) and
the sample symmetry, including **axial** — and one press of **Analyse texture** fills three tabs:

- **Pole figures**: a plate with, for every figure, the *measured*, *symmetrized*, *recalculated*
  and *difference* readings on one intensity scale (the difference on its own diverging scale about
  zero), or any one reading of one figure with a hover read-out of all four;
- **ODF sections**: constant φ₂ by default, or φ₁ or σ, as the standard sections, every section at
  a fixed step (the LaboTex plate), or chosen values — switchable in the tab itself;
- **Volume fractions**: each ideal orientation of the crystal system, against what a random texture
  holds in the same ball.

Nothing is re-entered when the tab changes, and the service reuses the inversion when only the view
does. Run the *rolled fcc sheet* example and read the difference figures first: an RP factor of a
few percent and speckle, not lobes, is what an ODF that reproduces its data looks like. Then run the
*axial symmetry on a zirconium tube* example, whose specimen is not axial, and watch the RP factor
against the measured figures jump while the fit to the symmetrized ones stays good. The full method,
its equations and its verification are in
[texture analysis in the workbench](texture_analysis_workbench.md).

### The texture panel, against the m.r.d. scale

Open **Texture ▸ Texture** (the model textures) and run the random baseline first. It reads **1 m.r.d. everywhere**, and the status
line reports the area-weighted mean as 1.000. That is not a coincidence to admire but the definition
of the scale: multiples of a random distribution means exactly that a texture-free material is 1, and
the area-weighted mean of any correctly normalised pole figure is 1 whatever the texture. A figure
whose mean is not 1 has not been normalised, and its numbers mean nothing outside itself.

Then choose the Goss component and plot (011). Goss is written {011}⟨100⟩ — the {011} plane lies in
the sheet plane — so its (011) pole must sit at the **centre** of the figure, which is ND. It does.
The notation is a testable claim about where the poles go, and checking it needs no reference
figure.

### The Kearns panel, against itself three times over

Open **Kearns parameter** and run the three examples in order. They are not three demonstrations of
three features: they are three *independent* measurements of one synthetic specimen — a basal fibre
of 30° spread about ND whose true f_ND is 0.642 — and they must agree.

The exact route resolves the basal poles of the orientations directly and returns **0.641**. The
diffractogram route sees only thirteen peak heights, knows nothing about orientations, and returns
**0.642**. The tilt-profile route integrates nine numbers by Kearns' own 1965 quadrature and returns
**0.642**. That agreement is the panel's whole argument, and it is checkable without a reference
value because the defaults were generated from a texture whose answer was known first.

### The closure check, and what it does not prove

Every route that returns a triad prints its sum, and it is always 1.0000. That is worth
understanding rather than admiring, because it is the diagnostic most easily misread.

Where the three values come from **one pole orientation tensor** — the orientation, pole-figure and
ODF routes — the sum is 1 *by construction*: the tensor averages **c cᵀ** over unit vectors, so its
trace is 1 whatever the data were. The panel says "closes by construction" and refuses to colour it
as a passed check, because it is not one.

Open the pole-figure route on `fixtures/xrdml/synthetic_random_standard.xrdml` and declare it a
`0 0 0 2` figure of α-Zr to see why that matters. The file is a *random* standard, so the true f is
1/3 in every direction. The panel reports **f_ND = 0.518** — wrong by more than half — and the triad
sums to **1.0000** while it does. The figure reaches only 60° of tilt, so the pseudo-norm
renormalises over the measured cap alone, and because the `sin φ` weighting makes high tilt count
most, that assumption is where the answer goes. The panel therefore shows the **coverage** warning
beside the closure line: 50% of the hemisphere measured, the rest assumed.

The sum becomes a real test only where the three values were measured **independently** — three
principal sections by the diffractogram route. There no identity forces them to agree, and a
departure means an unmeasured tilt range, a wrong random standard, or an unbalanced background. A
single diffractogram section shows no closure check at all, because one section gives one number.

The route **Kearns f from three measured scans** is that case. Open one symmetric θ–2θ scan per
section — the slot is named by the section's *surface normal*: axial, radial, transverse for a tube;
RD, ND, TD for a plate — or press **Compute f** with none open to analyse demonstration scans of a
known tube texture. Each section gets a card drawing its scan with every predicted reflection
marked (used, not detected, or excluded) and the tilt profile integrated from it; the stages below
list every reflection's fitted and random intensity and every quadrature node. The closure note
reads the sum against the 0.94–1.06 Kearns found, and the table gives the values normalised to sum
to one beside the raw ones.

### Contour presentation

Pole figures and ODF sections can be shown as **contour lines**, **filled contours**, or both. The
**Contour properties** section controls the automatic number of levels or an exact positive level
list (for example `0.5, 1, 2, 4` m.r.d.), the upper colour limit, palette, isoline colour/weight,
fill opacity, and pole-figure display-grid resolution. The default m.r.d. palette keeps 1 m.r.d.
as the neutral random baseline; Viridis and Turbo are available for presentation needs.

Pole-figure values arrive on a spherical sampling support, so the browser inverse-distance
interpolates them onto a clipped projection grid for display. Marching squares draws isolines and
the same grid is quantised into filled bands, guaranteeing that line and fill boundaries use the
same declared levels. This interpolation is presentation-only: hover targets remain the computed
samples, and CSV/XLSX/JSON/Report exports retain the service values. **SVG** in the plot toolbar
saves the current line/filled appearance through the same saver used by both app shells.

### Calculation progress and history

Every Python service call narrates itself into the message console described above: one record when
it starts, one when it finishes with its elapsed time, and an error record quoting the same sentence
shown beside the offending control when it fails.

While a call is in flight a **progress bar spans the window** immediately above the message bar. It
names what is being waited for, states how long the call has taken so far, and — when it can — how
much longer it is likely to take. There is one bar for the whole application rather than one per
panel: somebody waiting for a refinement should not have to know which panel they are in to find out
how long is left.

The bar has three states, and they are drawn differently on purpose.

| State | What it means | What it shows |
| --- | --- | --- |
| **Measured** | The operation counted its own work and reported the fraction done. | A solid bar, the operation's own stage names, a real percentage, and a remaining time extrapolated from the rate observed during *this* run. |
| **Estimated** | The operation reported nothing, but it has run here before. | A striped bar filled against the median of the previous runs, worded with "about", and stating how many runs the estimate came from. |
| **Unknown** | A first run of something that cannot count its own work. | Elapsed time only, and a striped bar carrying no position. |

The distinction is not cosmetic. A measured percentage is a statement about work completed; an
estimated one is an extrapolation from timings on this machine, and a reader who cannot tell them
apart has been told a guess is a measurement. That is why the estimated bar is striped and says
"about", why the unknown bar refuses to show a percentage at all rather than inventing one, and why
an estimate is offered only after two previous runs — a single run is a sample, and the first run of
anything is usually the slowest, because it is the one that imports the scientific stack.

An estimated bar is also held just short of full while it overruns, rather than sitting at 100% while
the work continues. The learned timings live in this browser's local storage, which is the right
scope: an estimate learned on a workstation is wrong on a laptop, and both are wrong for the next
person on a shared intranet server.

**Which operations report a measured fraction.** An operation reports by instrumenting its own loop,
so this list grows as loops are instrumented rather than by a setting: phase identification reports
the fraction of candidate phases scored; Rietveld refinement reports the share of its evaluation
budget spent, with the stage naming the evaluation number so the bar reads as an upper bound rather
than a fraction of the fit; HRTEM simulation reports
the fraction of slices propagated in the PyTex multislice (per frozen-phonon configuration), the
fraction of atoms placed in the phase-object path, and the sequence of named stages in the abTEM
path, which exposes no per-slice callback. Everything else shows elapsed time and, after a couple of runs, an estimate.

The console and the bar are interface aids, not a scientific record. Reproducible parameters and
provenance remain in result exports and reports; the log is bounded and is discarded when the
process ends.

### Browser verification

The repository exercises the shared frontend in Chromium with `npm run test:browser`. The critical
suite opens every workspace, completes each panel's default scientific calculation (including the
TEM auto-pick/index path), verifies the visible error envelope and the message console, rejects page
and console errors, and checks that all nine workspaces remain reachable at 390 × 844. These are
real requests to a loopback PyTex server. Playwright exists only in the development lockfile; the
application delivered to users remains hand-written ES modules with no third-party browser code.

```{warning}
The kernel halfwidth is a **smoothing choice, not a property of the material**. Too small and the
figure shows the individual grains that were sampled; too large and real detail is washed out. It is
the setting most often left unreported in the literature, which is why the application puts it in the
control rail rather than burying it in a default.
```

## The Crystal Viewer's Orientation Dock

Turning a structure by hand answers *what does it look like from here*. It used to leave *where is
here* unanswered, which is the question a texture or a slip analysis actually needs. The dock beside
the structure answers it three ways at once, and all three describe the view you are looking at
rather than a view you have to set up separately. A fourth figure sits with them and deliberately
does *not* move with the view: the Kikuchi map, which is the atlas the other three are read
against.

**The frame, stated first, because everything below depends on it.** The screen is the specimen
frame: `RD` points right, `TD` points up, and `ND` points out of the screen towards you. That is a
right-handed triad, and it is
`pytex.core.frame_catalog.SAMPLE_RD_TD_ND_FRAME` with its default identity axes, so the
camera the viewer accumulates from your drag *is* an orientation matrix $g$ in PyTex's
crystal-to-specimen convention, $\mathbf{v}_{\text{specimen}} = g\,\mathbf{v}_{\text{crystal}}$.
Nothing new is defined for the viewer.

```{note}
Pole figures in the literature are usually drawn with RD at the *top*. This one has RD to the
right, which is the same ninety-degree difference the texture panel already carries, and it is
deliberate: the pole figure here is the same view of the same crystal as the structure beside it,
and rotating the projection would break exactly the correspondence the figure exists to show.
```

**The pole figure** plots one pole family — `{100}`, `{110}`, `{111}` on a cubic phase, the basal,
prismatic and pyramidal sets on a hexagonal one — expanded over the point group and projected
stereographically onto the upper hemisphere. Press a chip to add or remove a family; the chip
carries the colour its poles are drawn in, so the legend is the control. Any planes you superimposed
on the structure appear as labelled diamonds, because the figure should show the features the
picture shows.

**The inverse pole figure** asks the opposite question: which crystal direction currently lies along
a specimen axis. The chips choose the axis — ND by default, RD and TD available — and the point is
folded into the fundamental sector of the phase's point group, which is what makes the standard
triangle standard. Its corners are labelled with the low-index direction each is, computed rather
than assumed, so a hexagonal phase gets `[0001]`, `[2-1-10]` and `[10-10]` without anyone hard-coding
the cubic triangle.

**The fly-by** is the trail of dots behind the moving points, on *both* figures. In the inverse
pole figure it is the path one specimen axis takes; in the pole figure it is the path of a whole
family, drawn as a fading cloud rather than a single track, since a family turns rigidly and every
member of it is going somewhere at once. On the pole figure it is the plainest demonstration that
poles move on circles about the rotation axis; on the inverse figure it is the fastest way to see
that the standard triangle is a fundamental region.

The inverse figure's trail Turn the crystal and the trail draws the path
the specimen axis takes through the triangle, which is the fastest way to *see* that the standard
triangle is a fundamental region: the path jumps when the direction crosses a symmetry boundary,
because the two sides of that boundary are the same direction. Both trails are dots rather than
lines for the same reason — a line would draw a chord the crystal never took, across the triangle
in one figure and between two different poles in the other. They clear on a reset, on an axis
button, and whenever an orientation is set outright.

**The Kikuchi map** is the crystal's whole band network, projected stereographically about a zone
axis you choose — `[001]` to begin with, and editable in the figure's own caption. Each band is
drawn as its two edges, which are what a plate records, with the plane's trace dashed between them,
which is a construction rather than something visible; a band's angular width is twice its Bragg
angle, so the widest bands belong to the *finest*-spaced planes. Where bands cross, a zone axis is
marked and labelled, sized by how many bands meet there — the count that is the n-fold symmetry of
the pattern you will see on arriving.

Unlike the two figures above it, this one does not turn with the camera, and that is the point. The
pole figure and the inverse pole figure are the same view of the same crystal as the structure. The
map is the atlas: fixed to the crystal, centred where you put it, with a cross marking which
direction the current view has on the beam. Turning the crystal moves the cross across a stationary
map, which is how a map is read. It comes from `crystal.kikuchi_map`, once per phase and centre
rather than per frame, because the crystal's band network does not depend on where you happen to be
looking from.

**Setting an orientation.** The **Orientation** group in the control rail holds the angle triple,
in Bunge $(\phi_1, \Phi, \phi_2)$ or Matthies $(\alpha, \beta, \gamma)$. Type three angles and press
**Set view** and the structure turns to them. Drag the structure and the same three fields report
where you have got to, along with the rotation as an axis and angle and the crystal direction along
each specimen axis. The Bunge triple $(\phi_1, \Phi, \phi_2)$ heads the readout **whichever
convention the picker holds**, because it is the convention every EBSD file, every ODF section and
every published orientation is written in, and a reader working in Matthies still needs it in front
of them to compare with anything outside this program. The named ideal orientations below — cube, Goss, brass, copper, S and the two
rotated variants — are one press each; they are offered only for cubic phases, because that
catalogue is the rolling-texture catalogue of cubic metals and "Goss" on a hexagonal phase would
name a relationship it does not describe.

**Why the pictures are live and the numbers are not, quite.** The figures redraw at drag rate,
because the whole crystallographic content of both — the symmetry operators, the expanded families,
the fundamental sector with its bounding-plane normals — travels with the scene in the Cartesian
crystal frame, and the browser only multiplies by the camera and projects. Euler angles are a
different matter: they depend on a convention, and a convention implemented twice will eventually
disagree with itself. So the readout is a `crystal.orientation` call that fires about a fifth of a
second after the drag settles. The pictures never lag; the numbers arrive a moment later, and they
are the only Euler angles in the application.

**The layout.** On a wide window the dock is a column beside the structure, so the crystal and both
its figures are on screen together — that simultaneity is the point, and a figure that has to be
scrolled to cannot be watched. On a narrower window it becomes a strip beneath the structure and the
structure gives up part of its height to it. On a phone it starts folded away. It is a disclosure
group everywhere, so a reader who came to look at bonds can put it away entirely.

`crystal.orientation` is a service operation like any other, so the same numbers are available
without the interface:

```python
from pytex.app import REGISTRY

result = REGISTRY.call(
    "crystal.orientation",
    {
        "phase": {"builtin": "cu_fcc"},
        "euler_convention": "bunge",
        "angle1": 0.0,
        "angle2": 45.0,
        "angle3": 0.0,
    },
)
result["data"]["camera_matrix"]  # nine numbers, row-major, crystal to specimen
result["table"]["rows"]  # the crystal direction along RD, TD and ND
```

Passing `camera_matrix` instead of the angles runs the conversion the other way, which is what the
readout does. See {doc}`../examples/generated/workbench-service-layer` for the checked worked
examples: that Goss puts ND forty-five degrees from `[001]`, and that the two conversions are exact
inverses.

## The TEM Solver, Step By Step

This panel is laid out as the microscope session is, and its four numbered sections are the four
questions in order.

**1 · Open a pattern.** Three practice plates ship with the application — aluminium down [001],
ferrite down [110], zirconium down [2̄110] — each a real crystallographic calculation with the
answer attached, so the indexing workflow can be tried and *checked* without a micrograph. Or open
your own image: it never leaves the machine, and only the coordinates you click are sent. The
accelerating voltage and camera length are microscope settings shared by all three plates, and the
camera constant is computed from them rather than typed.

**2 · Calibrate and index.** Click the transmitted beam first — it is the origin every spot is
measured from, not a reflection — then the spots. **Auto-pick** places the beam and six strong,
mutually non-collinear reflections, which is what indexing needs: the brightest spots of a pattern
almost always include a Friedel pair, and a pair collinear through the beam cannot seed anything.
**Show answer** labels every simulated spot with its indices, for checking your reading against the
construction. When a practice plate is loaded, the indexed result is compared with the axis it was
built from — up to symmetry, because a bcc [110] pattern is indistinguishable from a [101] one.

As soon as two spots are picked, a **lattice fitted to them** is drawn over the pattern, with the
two basis vectors as labelled arrows from the beam to the picks that generate them. Move a spot an
arrow points at and every line in the grid turns with it, so the picks worth being careful about
are obvious. The **beam-centre tool** beside the form reports where the beam is and where the spots
say it should be; nudge it with the pad and watch the grid, or press *Refine from the spots* and
let least squares place it. That number matters more than it looks: the camera equation measures
every radius from the beam, so an error there biases every spacing at once and yields a
self-consistent answer for the wrong material.

Indexing then lists **candidates ranked by an accuracy score**, each with three bars — how well
d-spacings agree, how well angles agree, and how many spots were explained. Selecting one draws
**the pattern it predicts** over the one you measured, which is the honest way to choose between
them; *Accept this solution* is a separate act, and it is what carries the phase and axis into the
two steps below. The *Where it disagrees* card gives the evidence: the same deviation on every spot
is a camera constant, a scatter of them is an indexing error, and angles do not depend on the
calibration at all.

**3 · Where to go next.** Every zone-axis family of the phase near the one on the beam, with its
angle, its number of symmetry-equivalent members, how many reflections its pattern shows, the
rotational symmetry you will recognise on arrival, and whether the holder can reach it. The answer
is usually not the nearest axis: a two-spot zone 11° away buys less than a thirty-six-spot six-fold
zone at 35°. Choosing a row sets it as the tilt target below, so no indices are retyped.

**4 · Tilt to the target.** The plan, the alpha and beta angles, the margin against the tilt
envelope, and the tilt map showing at a glance which candidates sit comfortably inside the holder's
range and which are pressed against a stop.

### The stereogram beside the pattern

The stage carries two figures. The pattern says what is on the beam; the **stereogram** to its right
says what else is within reach and in which direction it lies. It follows the tilt step's inputs
directly — change the axis, the target, the stage reading or the holder limits and it redraws — so
it is a view of that form rather than a second set of controls.

It is drawn in **holder coordinates**, not crystal coordinates: the centre is the holder's zero-tilt
axis, α increases upwards and β to the left, so a pole's position on the drawing *is* the tilt that
reaches it. Four things are on it.

- **Every zone axis of the phase** up to the index limit, projected onto the upper hemisphere.
  Poles within the labelling limit are drawn large and named; the rest are small ticks. A pole
  filled with the accent colour can be brought onto the beam within the holder's range; a faint one
  cannot.
- **The holder envelope**, drawn as the region of poles the stage can actually reach — the image of
  the α/β range itself, not a circle approximating it.
- **The axis on the beam**, marked with a crosshair where the stage puts it, which is the centre
  only at zero tilt. After *Accept this solution* that is the indexed axis, so the drawing shows the
  solved orientation rather than an assumed one.
- **The route to the target**, as a dotted geodesic — the same great circle as the connecting
  Kikuchi band — with the low-index zones lying along it ringed as waypoints. Re-indexing at each
  waypoint is what keeps a long tilt from accumulating rotation error, so the intermediate zones are
  part of the plan rather than scenery.

Hovering anywhere on the drawing reports the stage reading that would bring **that point** onto the
beam: α, β, the angle from the holder axis, and the name of the pole if the cursor is on one.
Hovering a pole itself gives its full row, including Δα and Δβ from where the stage is now.

```{note}
The stage reading beside a pole is the *principal branch*: three other branches reach the same pole
and a real holder usually cannot set them. And where a pole sits on the drawing depends on the
rotation about the beam, which one indexed pattern does not determine — the angles between poles do
not depend on it at all.
```

```{seealso}
{mod}`pytex.plotting.tilt_stereogram` draws the *publication* form of this figure: a two-panel
matplotlib stereogram in the **crystal** frame, with the trajectory as spaced dots, the reachable
region as exact circular arcs, and every symmetry-equivalent target marked reachable or not. The two
are complementary rather than duplicates — that one is the figure for a paper or a logbook, drawn
from a complete `TiltPlanReport`; this one is the interactive map beside the pattern, drawn in the
holder frame so that position *is* tilt, and drawn whether or not a target has been chosen yet. Both
take their geometry from the same `pytex.tem.stage` forward model.
```

### Kikuchi bands on the solved pattern

Once the pattern is **indexed**, a **Kikuchi** toggle joins *Lattice* and *Calculated* on the
pattern toolbar, and draws the bands the solution predicts as fine dotted lines under the spots. It
draws from the accepted solution when one has been accepted, and otherwise from the candidate
currently selected in the list — deciding between candidates is done by looking, and the bands are
one more thing to look at, exactly as the calculated spots are.

It is the same angular space. A detector records the directions of the outgoing electrons, and both
the spots and the bands are placed in that space by the same reciprocal lattice and the same
orientation, so superimposing them mixes nothing: a plane $(hkl)$ and its normal $\mathbf{g}$ are
one crystallographic object, and the spot at $\mathbf{g}$ and the band centre line for $(hkl)$ are
pole and polar of one another.

The metrics agree too, and that is what makes the overlay checkable. A band's width is
$L\,2\theta_B \approx \lambda L / d = r_g$, so

> the band for $(hkl)$ is exactly as wide as the $000 \rightarrow \mathbf{g}$ spot distance, and
> perpendicular to it.

At an exact zone axis the band edges therefore bisect the $000 \rightarrow \mathbf{g}$ and
$000 \rightarrow -\mathbf{g}$ segments, and every band of the zone runs through the transmitted
beam. That is also why the bands are labelled *out* where they separate and never at the pole: at
000 every band of the zone crosses, which is the most crowded and least informative point of the
figure, and where the beam marker and the picks live.

**Nothing new has to be calibrated.** The overlay lives entirely in the pattern frame and is driven
by the accepted solution's `crystal_to_pattern` plus the pixel scale that already indexed the
pattern — not the diffraction rotation $\varphi_D$, not the parity, not $\lambda$ or $L$
separately. Picking two non-collinear spots measures their azimuths on the recorded image, so
`crystal_to_pattern` is fully determined by the picks, *including* the roll. What one pattern does
not determine is pattern-to-holder, and nothing here needs it.

That is the real value of the feature rather than a technicality. "Keep the (200) band aligned and
travel along it" is an instruction in the pattern frame, so it survives exactly the calibration
nobody has, where "tilt α by +12.3°" does not. This is why microscopists navigate by bands, and why
naming a **target zone axis** in the tilt form draws the connecting band distinctly and labels it
`follow (200) toward [011]`, with the low-index waypoint zones named beside it. The band comes from
{func}`pytex.tem.path.connecting_band`, which reports *no single band connects these zones* rather
than inventing one when the two axes span no low-index plane.

```{warning}
The positions and widths are exact geometry; the **contrast is not modelled at all**. Which side of
a band is excess and which deficient, how dark one band is against another, and the HOLZ lines
crossing a zone axis are dynamical. A thin foil may show strong spots and no visible bands, because
the diffuse internal source needs thickness. And the overlay is a *prediction from the accepted
solution*, not independent evidence for it — though it is checkable, since the pattern it is drawn
on was recorded before the prediction was made.
```

### Calibrating from the image

The camera equation uses one number: how much reciprocal space one pixel spans. An image that
arrives without its recorded camera length — a printed plate, a figure from a colleague — usually
still carries something whose length is known, and **Calibrate** measures against it.

Press it, click the two ends of a length you know, and say what that length is. Two kinds of answer
are accepted, and they calibrate different things:

- **A reciprocal length** (Å⁻¹ or nm⁻¹) — a scale bar, or a reflection whose spacing you already
  know. This fixes the scale directly: the coordinate units switch to *pixels with a measured
  scale*, and the **Scale** field holds the result as `1 px = … Å⁻¹`. Type into that field instead
  if the value is already known.
- **A real length on the plate** (cm or mm). This fixes the **pixel size**, and the camera constant
  goes on doing its usual job.

Either way the answer lands in the fields the indexing already reads, so nothing downstream learns a
new concept, and the cursor readout, the fitted lattice and every d-spacing change together.

```{note}
A measured scale is not an approximation of the camera-constant route: the ratio it states is the
only quantity the camera equation ever uses, so indexing through it gives the same answer.
`tests/unit/test_app_tem_calibration.py` runs one practice plate both ways and compares them.
```

## The SAED Simulator

The forward problem, where the solver does the inverse one. Choose a phase and point the crystal —
either by **zone axis** with a roll about it, which is how one thinks at the column, or by **Bunge
Euler angles**, which is how a measured orientation arrives from EBSD or from an indexed pattern —
and the panel draws the pattern that would land on the plate at your camera length and detector
pitch.

Beside the drawing it *states* the orientation rather than implying it: the zone axis on the beam,
the same orientation in Bunge angles, the roll about the beam, and — in orientation mode — how many
degrees the orientation asked for is from the zone actually drawn. That last number is never
silent, because a spot pattern exists only on a zone axis: an orientation five degrees off [011]
has no pattern of its own, and what is drawn is [011].

For a hexagonal or trigonal phase, the primary result uses four-index Miller-Bravais `[uvtw]`
notation and places the entered three-index `[uvw]` form directly below it. Thus a zirconium input
of `[2 -1 0]` appears as `[5 -4 -1 0]` with an explicit statement that both name the same crystal
direction.

**Kikuchi** superimposes the bands the same orientation predicts, fetched through the same overlay
operation the solver uses. The relation to check by eye is that the band belonging to (hkl) runs
perpendicular to the line from the transmitted beam to its own spot and is exactly as wide as that
spot is far out — both consequences of the band and the spot being pole and polar of one reciprocal
vector. Seeing it hold on a pattern whose answer is known is how one learns to check it on a plate
whose answer is not.

The plate is painted by the same drawing that paints the solver's practice patterns, so the two
look identical; they are the same calculation.

## The CBED Panel

Three views of one technique, chosen with the **View** picker.

**CBED pattern** simulates a zone-axis exposure. Every zeroth-Laue-zone reflection becomes a disc
whose angular radius is the convergence semi-angle, and the disc is filled with the diffracted
intensity at the excitation error of every incident direction in the illumination cone. Position
inside a disc is therefore *incident-beam direction*, which is what makes its fringes readable.

The convergence semi-angle is the parameter that matters, and the panel reports what it produced:

- **Kossel–Moellenstedt**, discs separated. Each disc is an independent rocking curve, and its
  fringes measure the foil thickness. This is the regime a thickness measurement requires.
- **Kossel**, discs overlapping. A disc is no longer an independent rocking curve. The overlaps are
  drawn as the sum of the contributing discs, and the result says so — the *interference* between
  the overlapping beams, which is what an experiment records there, is not modelled.

Whether the discs separate depends on the material and the zone, not on the instrument alone: the
disc diameter `2α/λ` has to fall below the closest reciprocal-lattice spacing of that zone. Silicon
down [001] separates at 3 mrad and overlaps at 6.

**Two-beam** computes each disc independently — cheap, and exactly the model the thickness
measurement inverts. It is also symmetric in the excitation error by construction, so a two-beam
pattern displays a symmetry belonging to the *method* rather than to the crystal; symmetry
determination is refused on one, rather than answered with a caveat. **Bloch wave** solves the
coupled many-beam problem, and is the only method whose relative intensities and symmetry mean
anything — and the only one that can decide whether the crystal has a centre of symmetry, which
kinematic diffraction cannot determine at all.

**Thickness from CBED fringes** inverts the two-beam minima. `(s_n/n)²` is linear in `1/n²` with
intercept `t⁻²` and slope `−ξ_g⁻²`, so one least-squares fit returns the thickness *and* the
extinction distance. The extinction distance is the check: compare it with the value the structure
predicts, because a large disagreement means the fringe orders were misassigned, which is this
measurement's usual failure. The panel draws the fit as the straight line it is, so a misassignment
shows as a point off the line rather than only as a wrong number.

**HOLZ ring radii** reports where the higher-order Laue zones fall, and the reciprocal-lattice layer
spacing `H` behind them. This is the one dimension a zone-axis pattern is blind to — every
zeroth-zone reflection is perpendicular to the zone axis — and a change in `H` is a change in the
lattice parameter along the beam, which is how CBED measures local strain and composition.

## The HRTEM Panel

**TEM Analysis → HRTEM Simulation** simulates high-resolution TEM images with PyTex's own
multislice engine, `pytex.diffraction.multislice`, which implements the algorithm of abTEM step for
step (see {doc}`../algorithms/multislice_hrtem` and {doc}`../theory/multislice_hrtem`). It has
three views, reached from the strip under the panel tabs:

| View | Operation | What it answers |
| --- | --- | --- |
| **Micrograph** | `tem.simulate_hrem` | One image at one defocus, with its power spectrum and the lens transfer function over the rotational average of that spectrum. |
| **Focal / thickness series** | `tem.hrtem_series` | Images at every defocus of a series and, with more than one thickness row, the defocus-thickness tableau used to match an experimental image; the RMS contrast of every image; and, for a crystal, the transmitted and strongest diffracted beams against thickness. |
| **Transfer function** | `tem.ctf_calculator` | The objective-lens CTF, its coherence envelopes and its azimuthal anisotropy. |

**The specimen.** A crystal (perfect or with a vacancy) is built in an exact lattice-periodic box
with the zone axis along the beam: three perpendicular *lattice* vectors, found by
`zone_axis_cell`, so that the periodic calculation has no seam at the box edge. The note under the
result names them — for silicon [110], $x \parallel [001]$, $y \parallel [1\bar10]$,
$z \parallel [110]$ — and the *Supercell size* repeats that cell across the beam. The thickness is
delivered as a whole number of periods at or above the request, and the table reports both.

**The engine controls**, under *Pixel sampling pitch*:

- *Δz* — the slice thickness; 1–2 Å is usual.
- *Simulation engine* — the PyTex multislice (default), a single phase object (every atom projected
  into one plane: only for a very thin, weak specimen), or abTEM itself where it is installed on
  the server.
- *Scattering factors* — Lobato & Van Dyck (default), Kirkland, or Mott–Bethe.
- Under **Advanced**: the focal-spread treatment (Frank's envelope, or exact focal integration),
  a beam tilt in mrad, and a frozen-phonon ensemble (number of configurations and the RMS thermal
  displacement $u_{\mathrm{th}}$).

**Reading the diagnostics.** The table reports the slices and the number of distinct slice
potentials actually built (a crystal repeats), the band limit in Å⁻¹ and as the largest scattering
angle, and the **retained intensity** at the exit surface — the fraction of the beam still inside
the band limit. Below 0.95 a note says so: the sampling is too coarse for the scattering, and fine
detail should not be trusted until the pixel is refined.

**The series view** draws the tableau as one figure in ångströms, thickness increasing downwards
and defocus to the right. Each tile is a full micrograph at its physical size, scaled to its own
grey range; hovering a tile gives its thickness, defocus and RMS contrast, and the plot frame's zoom
compares one column across the whole tableau. Beside it, the upper plate is RMS contrast through
focus for every thickness and the lower the beams against thickness — the Pendellösung exchange
that makes contrast reverse with thickness as well as with focus. Every image comes from one exit
wave, because defocusing the lens is propagation of that wave through vacuum; the series costs one
multislice run however many defoci it holds. A single thickness row is a plain focal series.

Guard rails, each with a message beside the control to change: at most 1024 × 1024 grid points,
at most $4\times10^{8}$ grid points × slices × configurations of work, at most 25 defoci and 96
images in a series, and a zone axis must admit an orthogonal periodic cell.

The examples under *Try an example* include a Cs-corrected focal series of silicon [110], a
defocus-thickness tableau with its beam plot, and a crystal tilted 10 mrad off its zone axis.

## The EBSD Workspace

One map, from four independent choices. Declaring them as parameters rather than as a dozen separate
buttons is what makes a combination like *grain boundaries superimposed on a GROD map, greyed by
confidence index* reachable — nobody would have enumerated it, and it is what a real analysis asks
for.

**Colour by** decides what a pixel's colour means. *IPF* is the standard orientation map: each pixel
is coloured by which crystal direction lies along the specimen axis you choose, folded into the
symmetry fundamental sector so symmetrically equivalent orientations share a colour. The colour key
belongs to the point group, so two maps of different symmetries are not colour-comparable, and one
direction alone does not fix an orientation — X, Y and Z together do. *Grain identity* colours each
segmented grain arbitrarily. *GROD* and *KAM* render the two misorientation fields, and the
remaining choices render the measured channels.

**Modulate by** darkens any colouring by a scalar channel while keeping its hue. This is how an IPF
map is made to show *where the indexing should be believed* without giving up the orientation it is
showing: at a boundary the diffraction pattern overlaps two lattices, so the confidence index falls
and those pixels recede. Fit is an error rather than a quality, so its scale is inverted — without
that, modulating by fit would darken exactly the pixels indexed best.

**Grain boundaries** superimposes the network on whatever is underneath, classified into low- and
high-angle. They are drawn as line geometry rather than as pixels, so they stay sharp under zoom;
each segment is one pixel face, reconstructed onto the face itself rather than smoothed through the
midpoints, which would round off the corners where three grains meet.

### The scan summary

**Acquisition** reports the sampling geometry and distinguishes source records
from retained orientations. Source records count positions listed in the input
file, including unindexed or skipped records where the file provides them.
Header grid dimensions can describe positions absent from the file, so the
summary counts the file records instead. Retained orientations are the points
available for analysis after import.

**Indexing quality** reports statistics for each available channel. The
confidence-threshold fraction divides the number of retained orientations
with confidence index (CI) at or above the cut-off by the number with finite CI.
For example, if six of eight source records are retained, four have finite
CI, and two pass, the result is two of four (50%). CI zero is a finite value
and passes a cut-off of zero. The fraction is unavailable when none have finite
CI. Grain calculations use all retained orientations.

**Phases** shows the count and fraction of retained orientations assigned to
each phase. **Microstructure** shows grain count, equivalent diameters where
the sampling steps are known, mean grain orientation spread and the
high-angle boundary fraction.

In the JSON export, `data.acquisition` gives the source, retained, omitted
and skipped counts where available. `data.confidence_filter` gives
`eligible_point_count`, `passing_point_count` and `fraction`.
The fraction is `null` when its denominator is zero. The existing
`data.acquisition.point_count` and `data.indexed_fraction` fields retain their
meanings as aliases for the retained count and the confidence-threshold fraction.

### Distributions

One quantity at a time, histogrammed, with its statistics under the figure. The grain quantities —
equivalent diameter, area, aspect ratio — have one entry per grain, so they are *number-weighted*:
a microstructure of a few large grains and many small ones looks small-grained here and
large-grained in a micrograph, and neither is wrong. The **misorientation-angle** distribution is
per boundary segment and weighted by segment length, which makes it a distribution of boundary
rather than of pixels; a peak at 60° in a cubic material is annealing twins. Drawn over it is the
same measurement on randomly paired points **of the same scan** — the reference a departure is
judged against, computed from this material rather than from the texture-free formula, because a
textured material has a random-pair distribution of its own and comparing against the formula would
report its texture as a boundary preference.

### Discrete pole figures

The scatter a contoured figure is an estimate of: every point is one measured orientation's pole,
projected stereographically, with no kernel and therefore no width that somebody had to choose. It
is the right figure when the count is small — a few hundred grains rather than a million pixels —
and when looking for structure rather than intensity: variant clusters, a fibre that is a line of
points rather than a smear, the handful of outliers a contour smooths away entirely. Markers are
small and semi-transparent on purpose, so overlap shows density without anyone estimating it. The
subset drawn is random over measurement points, seeded, and its size is stated.

**Grain threshold** is what counts as one grain, and it changes the grain table, GROD and the
boundary network together. The KAM threshold is separate and does a different job: it excludes
neighbour pairs above it from the average, which is the standard way to keep grain boundaries out of
an intragranular KAM.

### Taking two grains to the Variants workspace

Every row of the grain table carries the grain's **mean orientation** as Bunge angles (phi1, Phi,
phi2) and its **phase**. Those are exactly what the two measured-pair views of the Variants
workspace take, so reading a relationship between two grains is a matter of copying two rows rather
than converting anything.

The mean is the symmetry-aware average over the grain's points — not the reference orientation GROD
is measured against, which is a single measured point chosen as representative. Averaging is the
right operation for handing a grain to a relationship calculation; the reference is the right one
for measuring deviation *within* the grain.

**Read the GOS column beside it.** A mean has no scatter of its own, so a relationship computed from
two means reports a residual of zero however noisy the two grains are. The grain orientation spread
is the only honest measure of what that zero conceals, and it sits in the same row for that reason.

#### Picking the two grains on the map

Copying rows is not necessary: **click a grain on the map to pick it, and a second for the other
side of the relationship.** The click resolves through the segmentation's own per-pixel labels
rather than through colour — two grains of one orientation are the same colour exactly, and matching
by colour would join them silently — so what is outlined is the grain the segmentation found. The
card under the map names both, with each grain's mean orientation, its phase as the scan names it,
and its spread.

**Send the pair to Variants** opens the Variants workspace with the six angles already in the form
and the relationship computed. What arrives with them is stated at the top of the result: which map
they came from, at which segmentation threshold, and both spreads — because the pair's own residual
is zero by construction and the spread is the only measure of what that zero conceals. The card
stays for as long as the pair is the input, including after changing the index bound or switching to
the composite view, so the qualification cannot scroll away from the answer it qualifies.

**The phases do not always travel, and the panel says so rather than guessing.** A scan names its
phases; it does not describe them. Where a name matches a built-in phase — and where the two grains
are of *different* phases — both are set and the answer is computed on arrival. Where it does not,
which includes every single-phase practice dataset, the angles are seeded and nothing is run: an
orientation relationship is defined between two distinct phases, and computing under the panel's
own defaults would report a relationship between two phases the measurement never claimed. Choose
the parent and child phases, then press **Show variants**.

Parent and child are not interchangeable — the parent is the phase that transformed — so the card
offers **Swap**. A third click on the map starts a new pair rather than replacing one of the two
silently, and changing the segmentation threshold releases the picks, because the same grain number
means a different region under a different threshold.

### GROD and KAM are not the same picture

The `bicrystal_gradient` dataset exists to make this concrete. Its right-hand grain carries a linear
orientation gradient, and the same microstructure looks completely different in the two maps:

- **KAM is flat** across the whole gradient, at *half* the per-step rotation. Half, because the
  four-neighbour kernel averages two neighbours a full step along the gradient with two across it
  that are identical to the centre point. A KAM is an average over a kernel, not a gradient
  magnitude.
- **GROD is strongly graded**, and is a *deviation* rather than a ramp: it falls to zero at the
  grain's own reference orientation and rises on both sides of it.

### The practice datasets

Each is a construction whose answer is fixed before the calculation runs, and the answer travels
with the result rather than living only in the documentation:

| Dataset | Known by construction |
| --- | --- |
| **Bicrystal with a deformation gradient** | Boundary misorientation exactly 40° about [001]; KAM exactly half the per-step rotation; GROD reaching 7°. |
| **Annealing twins in a cubic metal** | Every boundary segment a Σ3 twin at exactly 60° about [111], so the misorientation histogram is a single spike. |
| **Equiaxed polycrystal** | Twelve grains, so a segmentation below the smallest boundary misorientation must find twelve. |

They are constructions, not measurements: no detector geometry, no indexing step, and no noise model
beyond the stated spread.

**One dataset serves the whole workspace, and it is the equiaxed polycrystal by default.** The EBSD
workspace is six views of one thing — the map, GROD, KAM, the summary, the distributions, the
discrete figures — so there is one *Dataset* control, beside *Open a scan*, and choosing there moves
every view. Two views of "the same" scan reporting different microstructures is the worst answer
available, and one picker per panel made it reachable in two clicks.

The default is the polycrystal because it is the realistic case: twelve grains, a spread within
each, and quality channels that fall at the boundaries. The bicrystal and the twinned matrix are
built to isolate one teaching point each, and each is one choice away.

An example that names a dataset — several do, because they exist to teach one construction — moves
the workspace onto it when you *click* it. A panel opening itself on its first example does not: it
runs that example's settings on whatever dataset the workspace is already on.

A script calling the API is under no such rule. `dataset` is an ordinary parameter of
`ebsd.map`, `ebsd.scan_summary`, `ebsd.distribution` and `ebsd.discrete_figure`, and a caller names
whichever map it means.

## Using Your Own Material

Every phase control offers the built-in catalogue — NaCl, austenite, ferrite, beta-bcc and
alpha-hcp zirconium, nickel and the rest, all with cited parameters and full atomic bases — or six
cell parameters and a point group typed in directly. It also offers **Load a CIF crystal
structure** beside the catalogue. Choose a `.cif`, then run the operation normally: the Workbench
imports the file's lattice, point group, space group and atomic sites through
{meth}`pytex.core.lattice.Phase.from_cif_string` and sends the resulting canonical phase into the
active calculation. The filename and CIF origin travel into the result's phase input, so an export
records which structure was analysed rather than only its reduced formula.

This is one shared control, not a feature implemented separately in each panel. It is therefore
available wherever the Workbench asks for a standalone phase: the Crystal Viewer; the TEM, CBED
and composite-diffraction tools; XRD; the EBSD Kikuchi and ECCI tools; Variants; Texture; and the
Calculator. The six scan-based EBSD views are the exception for a scientific reason: their
phase definitions belong to the scan header and are imported with the scan, so replacing them with
an unrelated standalone CIF would discard measurement semantics.

CIF parsing is pymatgen's job, and pymatgen is a required dependency as of 0.5.0, so a plain
`pip install pytex` gives every Workbench the CIF route. Parser diagnostics are recorded in the
Workbench message log; an unreadable file is refused against the phase control.

For the Burgers orientation relationship, choose the built-in example in Calculator, Composite SAED
or Variants. All three use the same explicit `Zirconium (bcc, beta at 863 °C)` parent and
`Zirconium (hcp, alpha)` child. The beta phase uses `Im-3m`, `a = 3.6090 Å`, and a two-Zr-atom
conventional basis; the examples therefore exercise zirconium scattering, spacings and provenance,
not merely the cubic symmetry of an iron stand-in.

```{note}
An edited phase is renamed "(edited)" and its space group is cleared when the crystal system changes.
Both matter: an edited cell that kept the original name would put the wrong material on every title
and every export, and a space group from another crystal system would apply centring conditions that
delete reflection families the edited cell actually has.
```

## Using Your Own Data Files

Three workspaces read measurements as well as models. In every case the file goes through the same
library importer a script would call — {func}`pytex.adapters.read_scan`, which dispatches to
{func}`pytex.adapters.read_ang`, {func}`pytex.adapters.read_ctf` or
{func}`pytex.adapters.read_oh5`, and {func}`pytex.adapters.read_xrdml_pole_figure` — so phases,
symmetry, grid topology and quality channels come from the file's own header rather than from
anything the application assumes. The contents travel as an ordinary request parameter — as text
for a text format, base64-encoded for an HDF5 one — and are written to a temporary path only for as
long as the reader has it open; nothing is retained between requests. See {mod}`pytex.app.uploads`.

**EBSD — `.ang`, `.ctf`, `.oh5` and `.h5`.** *Open a scan* in the EBSD rail takes an EDAX/TSL
`.ang`, an Oxford/HKL `.ctf`, or an EDAX OIM HDF5 scan under either of its two extensions, `.oh5`
and `.h5` (one format, two names). While one is open it replaces the practice dataset in every view
of the workspace — the *Dataset* picker greys out and says so — and every
control means exactly what it means for a practice map: the colouring, the scalar modulation, the
boundary overlay and the grain threshold all act on the imported map. Hexagonal scans — which EDAX
writes by default — have no rectangular shape, so they are drawn on a half-step raster: every
measurement lands on its own cell, the cells between them are drawn empty rather than filled in, and
nothing is interpolated.

For an ANG upload, choose **JSON** on the map result to save the observed
crystal map, including its phase assignments and the source and dropped-point
provenance. See {doc}`ebsd_import_normalization` for the reload path and the
contents of the figure and table downloads.

The HDF5 formats carry more than their text export does: every per-point scalar channel in the file
is read, not only the columns an `.ang` row has room for, so a channel a processing tool wrote back
into the scan is available to colour or modulate the map. One practical note: a scan saved *with its diffraction patterns* is far larger
than a request can carry, which is a property of the file and not of the transport: export it
without the patterns, or read it with {func}`pytex.adapters.read_scan` in a script.

```{warning}
An imported map has **no known answer**, and the panel says so where a practice dataset states one.
The practice datasets are checkable because they were constructed; a measurement is only as good as
the scan behind it. Read the confidence-index or fit channel beside the orientation map before
believing a feature in it.
```

**Texture — `.xrdml` pole figures.** The **Measured pole figures** view opens one or more Panalytical
XRDML files, one per measured reflection or one per sample, and draws them either in **tabs** — full
size, one at a time — or as a **plate**, every figure at once. Give the plane of each file in the
order the files were opened: XRDML records the diffraction angle, not the reflection, so the
assignment cannot be read from the file.

Three controls decide whether the set can be read as a set:

- **One scale for every figure** puts them all on the same intensity range. Two pole figures of one
  specimen drawn on separate scales cannot be compared, and comparing them is the reason to measure
  more than one. Turn it off only to inspect a weak figure alone.
- **Contour levels** are a reading decision, not a property of the data. Type them — `1, 2, 4, 7, 10`
  is the sequence most of the texture literature uses — or leave the field empty for evenly spaced
  ones. Whatever is chosen applies to every figure in the set.
- **Measured layout**, under *Contour properties*, chooses between the two. Tabs give one figure the
  whole stage; **All together, one scale** draws every opened figure as a plate at the shared levels,
  with each disc carrying its own sample identifier — the sample name from the file when that
  distinguishes the figures, and the file name when it does not. Reading a difference between
  samples by clicking between tabs is not a comparison; the plate is the view that makes it one.

**Reconstruct the ODF** inverts the opened set into an orientation distribution and adds it as a
further tab, sliced at φ₂ = 0°, 45° and 65°. This is the classical inverse problem of quantitative
texture analysis and it is **ill-posed**: pole figures are projections and lose the odd-order
information, so the answer depends on the route, the kernel and the regularization. One pole
figure cannot constrain it at all and three from different planes is the usual minimum. The residual
is printed beside the sections; read it before the peaks.

Two advanced settings decide *which* inverse problem is solved.

- **Inversion route.** *Non-negative dictionary* fits weights on a cloud of orientations; it cannot
  return a negative density because it is not allowed to, and it has no explicit odd part.
  *Harmonic series (Bunge)* fits symmetry-projected coefficients, and is the only route on which
  ghost correction is defined, because it is the only one that separates the even part a pole figure
  determines from the odd part it cannot see.
- **Ghost correction**, on the harmonic route: *Positivity* adds the smallest odd part that makes the
  density non-negative; *Zero range* additionally holds the density at zero wherever the measurement
  says the specimen has no such orientations. The panel reports the size of the odd part against the
  even one, because that odd part is an **inference from positivity, not a measurement** — no
  pole-figure experiment can confirm or refute it.

  Whether it can act at all depends on the symmetry and the bandlimit. A symmetry admits odd terms
  only where it has an odd-degree invariant, and for a cubic material the first one is at **degree
  9**; asking for correction on a cubic ODF expanded to degree 6 or 8 gets a statement that there
  was no ghost part to correct rather than a correction of size zero dressed up as one.

  When the harmonic fit has fewer measured intensities than coefficients — easy to arrange by
  raising the bandlimit — the result says so: the regularization, not the specimen, is then deciding
  the part of the answer the data leave free.

Normalisation decides what the numbers mean at all. A measured figure arrives in detector counts,
which depend on the counting time and the instrument; **m.r.d.** rescales it so a texture-free
specimen reads 1 everywhere, which is the only form in which two instruments' figures mean the same
thing. Defocusing and absorption corrections are *not* applied, so the outer rim of an uncorrected
figure is the part to distrust.

**TEM — any image.** Covered above: the micrograph never leaves the browser, and **Calibrate**
measures its scale from a length you know.

## Scripting The Same Operations

The service layer is JSON-in, JSON-out and knows nothing about HTTP, so every operation the interface
offers is callable directly:

```{code-block} python
from pytex.app import REGISTRY

result = REGISTRY.call(
    "variants.intervariant_misorientations",
    {
        "phase": {"builtin": "austenite_fcc"},
        "child_phase": {"builtin": "fe_bcc"},
        "relationship": "kurdjumov_sachs",
        "packet_plane": [1, 1, 1],
        "merge_equal_angles": True,
    },
)
print(result["summary"])
for row in result["table"]["rows"]:
    print(row["angle_deg"], row["pairs"])
```

`REGISTRY.manifest()` describes every operation, parameter, default and example, which is the same
description the interface builds itself from.

## Where It Runs

The application is designed for an offline intranet host and has **zero mandatory runtime
dependencies** beyond the library: standard-library `http.server`, hand-written ES modules, no
bundler, no CDN. Two things are optional and degrade gracefully:

- **`pywebview`** — without it, `desktop` opens the default browser instead of a native window.
- **`matplotlib`** — without it, every calculation still runs and every data export still works;
  only the publication-figure buttons report a missing dependency, naming it.

## See Also

- {doc}`../architecture/application_platform` — the design record and the six decisions
- {doc}`composite_or_diffraction` — the composite two-phase pattern the Composite SAED panel simulates
- {doc}`tem_pattern_indexing` — the full TEM Solver workflow, from a plate to the next zone axis
- {doc}`saed_pattern_solving` — the indexing the TEM Solver performs
- {doc}`crystal_visualization` — the renderer behind the Crystal Viewer's figures
- {doc}`stereographic_projections` — the projections the Variants and Texture panels use
- {doc}`../theory/pole_figure_arithmetic_and_mrd` — why the mean of a pole figure is 1 m.r.d.
