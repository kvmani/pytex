import { readFileSync } from 'node:fs';

import { expect, test } from '@playwright/test';

/*
 * How long a stage may take to fill.
 *
 * Playwright's five-second default is a budget for a render. Filling a
 * workbench stage is a calculation on the server, and the first one a freshly
 * started server serves also pays for importing pymatgen, orix and matplotlib.
 * A Linux CI runner with one worker and no warm page cache has been seen to
 * need well over five seconds for that, which is slow but not wrong.
 */
const STAGE_TIMEOUT_MS = 60_000;

const WORKSPACES = [
  'Crystal Viewer',
  'TEM Analysis',
  'XRD',
  'EBSD',
  'Variants',
  'Texture',
  'Calculator',
];

/*
 * Every panel, and the tab path that reaches it.
 *
 * The four transmission-electron panels live under one workspace tab, so naming
 * a panel is no longer the same as naming a tab. One table states the
 * difference; `openPanel` walks it.
 */
const PANEL_PATH = {
  'IPF map': ['EBSD', 'IPF map'],
  GROD: ['EBSD', 'GROD'],
  KAM: ['EBSD', 'KAM'],
  'Scan summary': ['EBSD', 'Scan summary'],
  Distributions: ['EBSD', 'Distributions'],
  'Pole figures': ['EBSD', 'Pole figures'],
  'Kikuchi simulator': ['EBSD', 'Kikuchi simulator'],
  'ECCI workflow': ['EBSD', 'ECCI workflow'],
  'OR from grains': ['EBSD', 'OR from grains'],
  'FIB lamella': ['EBSD', 'FIB lamella'],
  'Measured texture': ['Texture', 'Measured texture'],
  Texture: ['Texture', 'Texture'],
  'Kearns parameter': ['Texture', 'Kearns parameter'],
  'SAED Simulator': ['TEM Analysis', 'SAED Simulator'],
  'TEM Solver': ['TEM Analysis', 'TEM Solver'],
  CBED: ['TEM Analysis', 'CBED'],
  'HRTEM Simulation': ['TEM Analysis', 'HRTEM Simulation'],
  'Composite SAED': ['TEM Analysis', 'Composite SAED'],
};

/** Panels that draw a figure, in tab order. Calculator draws none. */
const FIGURE_PANELS = [
  'Crystal Viewer',
  'Kikuchi simulator',
  'SAED Simulator',
  'TEM Solver',
  'CBED',
  'Composite SAED',
  'XRD',
  'IPF map',
  'Variants',
  'Texture',
];

/** The top-level tab bar, which sub-tabs also live in the `tab` role of. */
function workspaceTabs(page) {
  return page.locator('#tabs').getByRole('tab');
}

function workspaceTab(page, name) {
  return page.locator('#tabs').getByRole('tab', { name, exact: true });
}

/** Open a panel by name, through its workspace tab and any sub-tab. */
/**
 * The `.field` wrapper a control sits inside.
 *
 * Matched on the class *token*, not on the whole class attribute: a field
 * carries a width modifier (`field--w-index`) and often a compact or symbolic
 * one, so `@class="field"` finds nothing. `field-row` is not matched, because
 * its token is `field-row` and the padded comparison requires the whole token.
 */
function fieldOf(locator) {
  return locator.locator(
    'xpath=ancestor::div[contains(concat(" ", normalize-space(@class), " "), " field ")]',
  );
}

async function openPanel(page, name) {
  const [workspace, sub] = PANEL_PATH[name] ?? [name, null];
  await workspaceTab(page, workspace).click();
  if (sub) await page.locator('#subtabs').getByRole('tab', { name: sub, exact: true }).click();
}

/*
 * The TEM stage carries two figures — the pattern and the stereogram beside it —
 * so a bare `.plot` selector now matches both. Every TEM assertion names the
 * pattern by the label its own SVG carries.
 */
const PATTERN_SVG = '#stage svg[aria-label="Diffraction pattern"]';
const PATTERN_PLOT = '#stage .plot:has(svg[aria-label="Diffraction pattern"])';

/** The pattern figure's own copy of a frame control (zoom, cursor, overlay). */
function patternControl(page, selector) {
  return page.locator(PATTERN_PLOT).locator(selector);
}

/** A toolbar button of the pattern figure. Zoom, pan and Fit exist on both. */
function patternButton(page, name) {
  return page.locator(PATTERN_PLOT).getByRole('button', { name, exact: true });
}

/**
 * Fill a Miller-index control, which is a grid of boxes rather than a text field.
 *
 * `rows` is a list of index rows: `[[1, 1, 1], [2, 0, 0]]`. Rows are added with
 * the control's own button when the parameter starts with fewer than are
 * wanted, so the helper drives the control the way a user does rather than
 * reaching past it.
 */
async function fillIndices(control, rows) {
  const existing = await control.locator('.indices__row').count();
  for (let extra = existing; extra < rows.length; extra += 1) {
    await control.getByRole('button', { name: '+ Add row' }).click();
  }
  for (const [rowIndex, indices] of rows.entries()) {
    const boxes = control.locator('.indices__row').nth(rowIndex).locator('.indices__box');
    for (const [boxIndex, value] of indices.entries()) {
      await boxes.nth(boxIndex).fill(String(value));
    }
  }
}

async function openWorkbench(page) {
  const browserErrors = [];
  page.on('pageerror', (error) => browserErrors.push(`page: ${error.message}`));
  page.on('console', (message) => {
    if (message.type() === 'error') browserErrors.push(`console: ${message.text()}`);
  });

  await page.goto('/');
  await expect(page).toHaveTitle('PyTex Workbench');
  await expect(workspaceTabs(page)).toHaveCount(WORKSPACES.length);
  await expect(page.locator('#tabs').getByRole('tab', { selected: true })).toHaveText(
    'Crystal Viewer',
  );
  await dismissTour(page);
  return browserErrors;
}

/*
 * Get past the welcome, which every test meets because Playwright gives each one
 * a fresh profile and the tour is remembered per browser.
 *
 * Skipping it here rather than disabling it in the fixture is deliberate: it
 * means every test in this file re-proves the property that actually matters
 * about a greeting — that one click removes it and the application underneath is
 * immediately usable. A tour that ever failed to get out of the way would fail
 * the whole suite rather than one test nobody runs.
 */
async function dismissTour(page) {
  const tour = page.locator('.tour');
  if (!(await tour.isVisible().catch(() => false))) return;
  await page.locator('.tour__skip').click();
  await expect(tour).toBeHidden();
}

/** Open the message console, which is collapsed on load. */
async function openConsole(page) {
  const toggle = page.locator('#console-toggle');
  if ((await toggle.getAttribute('aria-expanded')) !== 'true') await toggle.click();
  await expect(page.locator('#console-panel')).toBeVisible();
}

async function expectNewCompletedCalculation(page, action) {
  await openConsole(page);
  const completed = page.locator('.console__entry--success');
  const before = await completed.count();
  await action();
  await expect.poll(() => completed.count(), { timeout: 20_000 }).toBeGreaterThan(before);
  await expect(page.locator('.console__entry--error')).toHaveCount(0);
}

test('greets a first-time visitor and gets out of the way in one click', async ({ page }) => {
  const browserErrors = [];
  page.on('pageerror', (error) => browserErrors.push(`page: ${error.message}`));
  page.on('console', (message) => {
    if (message.type() === 'error') browserErrors.push(`console: ${message.text()}`);
  });

  await page.goto('/');
  const tour = page.locator('.tour');
  await expect(tour).toBeVisible();
  await expect(page.locator('.tour__title')).toHaveText('Welcome to the PyTex Workbench');
  await expect(page.locator('.tour__progress')).toHaveText('Step 1 of 7');

  // Each step points at something that is really on the page. A step whose
  // target had gone missing would be a tour explaining furniture that is not
  // there, which is worse than no tour.
  const targets = [];
  for (let step = 2; step <= 7; step += 1) {
    await page.locator('.tour__actions .button--primary').click();
    await expect(page.locator('.tour__progress')).toHaveText(`Step ${step} of 7`);
    await expect(page.locator('.tour-target')).toHaveCount(1);
    targets.push(await page.locator('.tour-target').getAttribute('id'));
  }
  expect(targets).toEqual(['tabs', 'rail', 'stage', 'open-palette', 'console', 'open-feedback']);

  await page.locator('.tour__actions .button--primary').click();
  await expect(tour).toBeHidden();

  // Seen once, not on every load: the greeting is a first-visit event.
  await page.reload();
  await expect(workspaceTabs(page)).toHaveCount(WORKSPACES.length);
  await expect(tour).toBeHidden();

  // And still reachable on purpose, from the help panel, which is what makes
  // remembering it safe rather than final.
  await page.getByRole('button', { name: 'Help' }).click();
  await page.getByRole('button', { name: 'Show the welcome tour again' }).click();
  await expect(tour).toBeVisible();
  await page.locator('.tour__skip').click();
  await expect(tour).toBeHidden();

  expect(browserErrors).toEqual([]);
});

test('the tour can be skipped from the first step and never returns', async ({ page }) => {
  await page.goto('/');
  await expect(page.locator('.tour')).toBeVisible();
  await page.locator('.tour__skip').click();
  await expect(page.locator('.tour')).toBeHidden();

  // The application underneath must be immediately usable, not merely visible.
  await workspaceTab(page, 'Calculator').click();
  await expect(workspaceTab(page, 'Calculator')).toHaveAttribute('aria-selected', 'true');

  await page.reload();
  await expect(workspaceTabs(page)).toHaveCount(WORKSPACES.length);
  await expect(page.locator('.tour')).toBeHidden();
});

test('sends a feature request and says what became of it', async ({ page }) => {
  const browserErrors = await openWorkbench(page);

  await page.getByRole('button', { name: 'Feedback' }).click();
  const drawer = page.locator('#feedback-drawer');
  await expect(drawer).toBeVisible();
  await expect(drawer.getByRole('heading', { level: 2 })).toHaveText(
    'Tell us what would make PyTex better',
  );

  // An empty note is refused here rather than sent for the server to refuse,
  // and the refusal is an encouragement rather than a validation error.
  await drawer.getByRole('button', { name: 'Send it' }).click();
  await expect(drawer.locator('.field__error')).toContainText('even one line is useful');

  await drawer.locator('#feedback-category').selectOption('feature');
  await drawer
    .locator('#feedback-message')
    .fill('An inverse pole figure of the sample normal would save me an afternoon.');
  await drawer.locator('#feedback-name').fill('A Researcher');
  await drawer.locator('#feedback-email').fill('someone@example.invalid');
  await drawer.locator('#feedback-rating').selectOption('4');
  await drawer.getByRole('button', { name: 'Send it' }).click();

  await expect(drawer.getByRole('heading', { level: 2 })).toHaveText(
    'Thank you — it is on its way',
  );
  // The receipt distinguishes "filed here" from "filed and e-mailed" rather
  // than showing one cheerful message for both.
  await expect(drawer.locator('.field__help')).toContainText('filed locally');
  await expect(drawer.getByRole('button', { name: 'Send another' })).toBeVisible();

  expect(browserErrors).toEqual([]);
});

test('a half-written note survives closing the form', async ({ page }) => {
  await openWorkbench(page);
  const drawer = page.locator('#feedback-drawer');

  await page.getByRole('button', { name: 'Feedback' }).click();
  await drawer.locator('#feedback-message').fill('The legend on the pole figure is');
  await drawer.getByRole('button', { name: 'Not now' }).click();
  await expect(drawer).toBeHidden();

  // People start a note, go back to look at the thing they are describing, and
  // come back. Losing the text at that point loses the report: nobody types it
  // twice.
  await page.getByRole('button', { name: 'Feedback' }).click();
  await expect(drawer.locator('#feedback-message')).toHaveValue(
    'The legend on the pole figure is',
  );
});

test('Miller indices are typed one index to a box', async ({ page }) => {
  const browserErrors = await openWorkbench(page);

  const planes = page.locator('#rail-body .indices--multi').first();
  await expect(planes).toHaveAttribute('aria-label', 'Planes to superimpose (hkl)');

  // Three boxes, each named for the index it holds. Three unlabelled fields
  // would be the same ambiguity in another form.
  const firstRow = planes.locator('.indices__row').first();
  await expect(firstRow.locator('.indices__box')).toHaveCount(3);
  await expect(firstRow.locator('.indices__box').nth(0)).toHaveAttribute('placeholder', 'h');
  await expect(firstRow.locator('.indices__box').nth(1)).toHaveAttribute('placeholder', 'k');
  await expect(firstRow.locator('.indices__box').nth(2)).toHaveAttribute('placeholder', 'l');

  // There is nowhere on the page to put a run of digits: a box takes one index.
  const rowsBefore = await planes.locator('.indices__row').count();
  await planes.getByRole('button', { name: '+ Add row' }).click();
  await expect(planes.locator('.indices__row')).toHaveCount(rowsBefore + 1);

  const added = planes.locator('.indices__row').nth(rowsBefore);
  await added.locator('.indices__box').nth(0).fill('2');
  // A row started and not finished is named for the indices still missing,
  // which the server cannot phrase as well: by then it is one list with a hole.
  //
  // The ancestor is matched on the `field` class *token* rather than on the
  // whole class attribute: a field also carries a width modifier, and matching
  // the attribute exactly made this assertion fail the moment one was added.
  await expect(fieldOf(planes).locator('.field__error')).toContainText('k, l are still empty');

  await added.locator('.indices__box').nth(1).fill('0');
  await added.locator('.indices__box').nth(2).fill('0');
  await expect(fieldOf(planes).locator('.field__error')).toBeHidden();

  await expectNewCompletedCalculation(page, () =>
    page.locator('#rail-body').getByRole('button', { name: 'Build structure' }).click(),
  );

  expect(browserErrors).toEqual([]);
});

test('a direction parameter names its boxes u, v and w', async ({ page }) => {
  await openWorkbench(page);
  const directions = page.locator('#rail-body .indices[aria-label*="[uvw]"]').first();
  const row = directions.locator('.indices__row').first();
  await expect(row.locator('.indices__box').nth(0)).toHaveAttribute('placeholder', 'u');
  await expect(row.locator('.indices__box').nth(1)).toHaveAttribute('placeholder', 'v');
  await expect(row.locator('.indices__box').nth(2)).toHaveAttribute('placeholder', 'w');
});

test('all three index boxes fit inside the rail', async ({ page }) => {
  await openWorkbench(page);
  const directions = page.locator('#rail-body .indices[aria-label*="[uvw]"]').first();
  const row = directions.locator('.indices__row').first();
  const boxes = row.locator('.indices__box');
  await expect(boxes).toHaveCount(3);

  // The base rule for a text input is `width: 100%`, and an attribute selector
  // outweighs a bare class: when that rule wins, the first box fills the rail
  // and the other two are pushed off the edge of the screen, unreachable. Each
  // box is therefore narrow, and the third one ends inside the rail.
  const rail = await page.locator('#rail-body').boundingBox();
  for (let index = 0; index < 3; index += 1) {
    const box = await boxes.nth(index).boundingBox();
    expect(box.width).toBeLessThan(72);
    expect(box.x + box.width).toBeLessThanOrEqual(rail.x + rail.width);
  }

  // Four characters - three digits and a sign - fit without scrolling.
  await boxes.nth(0).fill('-100');
  const overflow = await boxes.nth(0).evaluate((node) => node.scrollWidth - node.clientWidth);
  expect(overflow).toBeLessThanOrEqual(1);
});

test('the three Bunge angles are one row of symbol-labelled boxes', async ({ page }) => {
  await openWorkbench(page);
  await openPanel(page, 'Kikuchi simulator');

  const row = page.locator('#rail-body .field-row[aria-label="Orientation (Bunge)"]');
  await expect(row).toHaveCount(1);
  const fields = row.locator('> .field');
  await expect(fields).toHaveCount(3);

  // The point of the whole surface: one line, not three. Measured rather than
  // asserted through a class, because the class can be present while the row
  // wraps -- which is exactly what happened when the fields kept their inline
  // labels and each one measured 167 px in a 271 px rail.
  const tops = [];
  for (let index = 0; index < 3; index += 1) {
    const box = await fields.nth(index).boundingBox();
    tops.push(Math.round(box.y));
  }
  expect(new Set(tops).size).toBe(1);

  // Shown as symbols, and still named. A symbol buys the width; losing the
  // words would spend it on a form nobody new can read, and on a control a
  // screen reader announces as a glyph.
  await expect(fields.nth(0).locator('.field__symbol')).toHaveText('\u03c6\u2081');
  await expect(fields.nth(1).locator('.field__symbol')).toHaveText('\u03a6');
  await expect(fields.nth(2).locator('.field__symbol')).toHaveText('\u03c6\u2082');
  await expect(fields.nth(0).locator('.field__label')).toHaveAttribute(
    'aria-label',
    'First Bunge angle',
  );

  // And they are still the operation's inputs, not decoration.
  const inputs = row.locator('input');
  await inputs.nth(0).fill('35');
  await inputs.nth(1).fill('48');
  await inputs.nth(2).fill('12');
  await page.getByRole('button', { name: 'Simulate the pattern' }).click();
  // The geometry readout, not the message log: the log says a simulation
  // finished whatever it was given, so it would pass on the defaults too.
  await expect(page.getByText('35.0, 48.0, 12.0', { exact: false }).first()).toBeVisible({
    timeout: 30000,
  });
});

test('the lattice cell editor labels its boxes with the lattice symbols', async ({ page }) => {
  await openWorkbench(page);

  // This control is built by the frontend, not from a parameter declaration,
  // so it is the one that would drift if the symbol table were not served with
  // the manifest. It labelled these boxes "alpha", "beta", "gamma".
  await page.locator('#rail-body summary', { hasText: 'Cell parameters' }).first().click();
  const cells = page.locator('#rail-body .cell-row label.cell-cell');
  await expect(cells.nth(3).locator('span')).toHaveText('\u03b1');
  await expect(cells.nth(4).locator('span')).toHaveText('\u03b2');
  await expect(cells.nth(5).locator('span')).toHaveText('\u03b3');
  // The word stays as the accessible name of the box itself.
  await expect(cells.nth(3).locator('input')).toHaveAttribute('aria-label', 'alpha');
});

test('loads every scientific workspace without browser errors', async ({ page }) => {
  // Every workspace and every panel of the grouped one, each filling its
  // stage from a calculation on the server. The default five-second
  // assertion budget is a render budget; these are round trips, and the
  // first one a cold server serves also pays for importing the scientific
  // stack behind it.
  test.setTimeout(300_000);
  const browserErrors = await openWorkbench(page);
  await expect(workspaceTabs(page)).toHaveText(WORKSPACES);

  for (const workspace of WORKSPACES) {
    await workspaceTab(page, workspace).click();
    await expect(workspaceTab(page, workspace)).toHaveAttribute('aria-selected', 'true');
    await expect(page.locator('#stage')).not.toBeEmpty({ timeout: STAGE_TIMEOUT_MS });
    await expect(page.locator('#rail-body')).not.toBeEmpty({ timeout: STAGE_TIMEOUT_MS });
  }

  // And every panel of the grouped workspace, which the tab bar no longer names.
  for (const panel of Object.keys(PANEL_PATH)) {
    await openPanel(page, panel);
    await expect(page.locator('#subtabs').getByRole('tab', { name: panel, exact: true })).toHaveAttribute(
      'aria-selected',
      'true',
    );
    await expect(page.locator('#stage')).not.toBeEmpty({ timeout: STAGE_TIMEOUT_MS });
  }

  expect(browserErrors).toEqual([]);
});

test('offers the shared CIF phase loader in every structure-aware workspace', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  const structurePanels = [
    'Crystal Viewer',
    'SAED Simulator',
    'XRD',
    'Kikuchi simulator',
    'ECCI workflow',
    'Variants',
    'Texture',
    'Kearns parameter',
    'Calculator',
  ];

  for (const panel of structurePanels) {
    await openPanel(page, panel);
    await expect(page.getByLabel('Load a CIF crystal structure').first()).toBeVisible();
  }
  expect(browserErrors).toEqual([]);

  // The browser carries the file as phase input; Python owns extension checks
  // and CIF parsing. This deliberately bypasses the file dialog's accept hint
  // to prove that server-side validation still guards every shared picker.
  await openPanel(page, 'XRD');
  await page.getByLabel('Load a CIF crystal structure').setInputFiles({
    name: 'not-a-structure.txt',
    mimeType: 'text/plain',
    buffer: Buffer.from('this is not CIF'),
  });
  await expect(page.locator('.phase-cif')).toContainText('not-a-structure.txt loaded');
  await page.getByRole('button', { name: 'Simulate XRD pattern', exact: true }).click();
  await expect(page.locator('#rail-body .field__error:visible')).toContainText('extension is .txt');

});

test('every XRD analysis view runs and reports what it found', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'XRD');
  // The views are sub-tabs in the shell's strip, not a dropdown in the rail: a
  // control naming one destination and hiding the rest made the workspace's own
  // operations undiscoverable. Selecting one is therefore a click on a tab.
  const view = (id) => page.locator(`#subtabs .viewtab[data-view="${id}"]`).click();
  const status = page.locator('#stage .plot__status').first();

  // Every registered view must be reachable from the strip, so a view added to
  // the panel without a tab -- which is a view no user can open -- fails here.
  await expect(page.locator('#subtabs .viewtab')).toHaveCount(7);
  await expect(
    page.locator('#subtabs .viewtab[aria-selected="true"]'),
  ).toHaveText('Powder XRD pattern');

  // Each view is checked on its own status line rather than on a success count,
  // because a count only proves that *something* finished. The status carries
  // the number the view exists to produce, so a view wired to the wrong
  // operation fails here instead of passing quietly.
  await expectNewCompletedCalculation(page, () =>
    view('xrd.background').then(() =>
      page.getByRole('button', { name: 'Estimate background', exact: true }).click(),
    ),
  );
  await expect(status).toContainText('not a measurement');
  await expect(status).toContainText('of the signal assigned to background');

  // The determination view has to prove two different things: that it reaches
  // the precision it claims, and that the picture it draws matches the method
  // that ran. A cubic cell gets the classical extrapolation plot; the whole
  // pattern fit gets a difference curve, because it never measures a single
  // peak position and must not draw a residual that implies it did.
  await expectNewCompletedCalculation(page, () =>
    view('xrd.lattice_parameters').then(() =>
      page.getByRole('button', { name: 'Determine lattice parameters', exact: true }).click(),
    ),
  );
  await expect(status).toContainText('a = 3.53');
  await expect(status).toContainText('σ/a');
  await expect(status).toContainText('nelson_riley');
  await expect(
    page.locator('#stage svg[aria-label="Lattice parameter extrapolated against the '
      + 'systematic-error function"]'),
  ).toBeVisible();
  // The report reads result, derivation, evidence, diagnostics, method, audit:
  // the cell first, then how it was calculated (five typeset steps), then every
  // step that produced it, so a wrong answer can be traced to the stage where it
  // went wrong without wading through it first.
  const stages = page.locator('#stage .stages details.stage');
  await expect(stages).toHaveCount(14);
  await expect(stages.first()).toHaveAttribute('data-stage', 'cell');
  await expect(stages.nth(1)).toHaveAttribute('data-stage', 'derivation-peak-fit');
  await expect(stages.last()).toHaveAttribute('data-stage', 'passes');
  await expect(page.locator('#stage .report-section')).toHaveCount(6);
  await expect(page.locator('#stage .report-section--derivation math').first()).toBeAttached();
  await expect(page.locator('#stage .highlights')).toContainText('Lattice-fit reduced χ²');
  await expect(page.locator('#stage .result-figure[data-figure="normalized_residuals"] img'))
    .toBeVisible();
  await expect(page.locator('#stage details.stage[data-stage="least_squares"] table.result'))
    .toHaveCount(1);

  await expectNewCompletedCalculation(page, () => {
    const method = page.locator('#rail-body select').filter({ hasText: 'Cohen least squares' });
    return method.selectOption('le_bail').then(() =>
      page.getByRole('button', { name: 'Determine lattice parameters', exact: true }).click(),
    );
  });
  await expect(status).toContainText('R_wp');
  await expect(
    page.locator('#stage svg[aria-label="Observed, calculated and difference profiles of the '
      + 'whole-pattern fit"]'),
  ).toBeVisible();
  await expect(stages).toHaveCount(3);

  // The stress view draws d against sin²ψ for every azimuth and reports the
  // tensor on its status line; its report runs result, evidence, diagnostics,
  // method, with the figure the method is named for among the evidence.
  await expectNewCompletedCalculation(page, () =>
    view('xrd.residual_stress').then(() =>
      page.getByRole('button', { name: 'Determine the stress', exact: true }).click(),
    ),
  );
  await expect(
    page.locator('#stage svg[aria-label="Interplanar spacing against sin squared psi for each '
      + 'azimuth"]'),
  ).toBeVisible({ timeout: STAGE_TIMEOUT_MS });
  await expect(status).toContainText('MPa', { timeout: STAGE_TIMEOUT_MS });
  await expect(status).toContainText('χ²');
  // Ten report stages plus the four typeset steps of the sin²ψ derivation.
  await expect(stages).toHaveCount(14, { timeout: STAGE_TIMEOUT_MS });
  await expect(stages.first()).toHaveAttribute('data-stage', 'stress_tensor');
  await expect(stages.nth(2)).toHaveAttribute('data-stage', 'derivation-strain');
  await expect(page.locator('#stage .result-figure[data-figure="d_vs_sin2psi"] img'))
    .toBeVisible({ timeout: STAGE_TIMEOUT_MS });

  await expectNewCompletedCalculation(page, () =>
    view('xrd.rietveld').then(() =>
      page.getByRole('button', { name: 'Refine against the scan', exact: true }).click(),
    ),
  );
  await expect(status).toContainText('R_wp');
  await expect(status).toContainText('Durbin');
  // The residual band is what a refinement is read from, so its absence is a
  // defect even when every number on the status line is right.
  await expect(page.locator('#stage svg[aria-label="Rietveld refinement"]')).toBeVisible();

  await expectNewCompletedCalculation(page, () =>
    view('xrd.size_strain').then(() =>
      page.getByRole('button', { name: 'Separate size and strain', exact: true }).click(),
    ),
  );
  // The untouched form is built from a known 25 nm and 0.2%, so the view can be
  // checked rather than merely exercised.
  await expect(status).toContainText('D = 25.000 nm');
  await expect(status).toContainText('0.002');
  await expect(page.locator('#stage svg[aria-label="Williamson-Hall plot"]')).toBeVisible();

  // Identification is the one view not told the answer in advance, so the check
  // is that it recovers the phase the demonstration scan was generated from and
  // that it draws the runner-up as well as the winner. A ranking a reader
  // cannot check against the scan is a number to be trusted rather than read.
  await expectNewCompletedCalculation(page, () =>
    view('xrd.phase_identification').then(() =>
      page.getByRole('button', { name: 'Identify the phase', exact: true }).click(),
    ),
  );
  await expect(status).toContainText('Nickel (fcc)');
  await expect(status).toContainText('ahead of the next by');
  await expect(stages).toHaveCount(7);
  await expect(page.locator('#stage details.stage[data-stage="decision"]')).toContainText('conclusive');
  await expect(
    page.locator('#stage svg[aria-label="Measured scan with each candidate phase’s '
      + 'calculated line positions"]'),
  ).toBeVisible();

  expect(browserErrors).toEqual([]);
});

test('a stress measurement file is read into the form and analysed', async ({ page }) => {
  test.setTimeout(180_000);
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'XRD');
  await page.locator('#subtabs .viewtab[data-view="xrd.residual_stress"]').click();
  // Located peaks of a compressive stress at three azimuths: the loader must
  // recognize a peak table (one row per tilt) and say so in the form, and the
  // analysis must then return a tensor from it.
  const rows = ['# phi psi two_theta'];
  for (const phi of [0, 45, 90]) {
    for (const psi of [-45, -30, 0, 30, 45]) {
      const s2 = Math.sin((psi * Math.PI) / 180) ** 2;
      rows.push(`${phi} ${psi} ${(156.1 + (0.35 - 0.1 * phi / 90) * s2).toFixed(5)}`);
    }
  }
  await page.locator('#rail-body input[type="file"][accept*=".tsv"]').setInputFiles({
    name: 'peaks.txt',
    mimeType: 'text/plain',
    buffer: Buffer.from(rows.join('\n')),
  });
  const source = page.locator('#rail-body select').filter({ hasText: 'Measured peak positions' });
  await expect(source).toHaveValue('positions');
  await expectNewCompletedCalculation(page, () =>
    page.getByRole('button', { name: 'Determine the stress', exact: true }).click(),
  );
  await expect(page.locator('#stage .plot__status').first()).toContainText('MPa', {
    timeout: STAGE_TIMEOUT_MS,
  });
  await expect(page.locator('#stage details.stage[data-stage="measurement"]'))
    .toContainText('supplied peak positions', { timeout: STAGE_TIMEOUT_MS });
  // The report is the deliverable: it downloads as one printable page.
  const [download] = await Promise.all([
    page.waitForEvent('download'),
    page.locator('#stage .result-head__exports')
      .getByRole('button', { name: 'Printable report', exact: true }).click(),
  ]);
  expect(download.suggestedFilename()).toMatch(/^residual-stress-in-ferrite.*\.html$/);
  expect(browserErrors).toEqual([]);
});

test('a bad stress measurement is excluded by clicking it, then refitted', async ({ page }) => {
  test.setTimeout(180_000);
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'XRD');
  await page.locator('#subtabs .viewtab[data-view="xrd.residual_stress"]').click();
  // The outlier example plants one bad point; the evaluation must ring it, and
  // only it, as a suggested outlier.
  await expectNewCompletedCalculation(page, () =>
    page.getByRole('button', { name: /find and exclude a bad measurement/ }).click(),
  );
  const bad = page.locator('#stage .stress-point[data-key="45 30"]');
  await expect(bad).toHaveAttribute('data-suspect', 'true', { timeout: STAGE_TIMEOUT_MS });
  await expect(page.locator('#stage .stress-point[data-suspect="true"]')).toHaveCount(1);
  const status = page.locator('#stage .plot__status').first();
  await expect(status).toContainText('χ²ᵥ = 3');
  // Clicking marks it and arms Refit; nothing is refitted until asked.
  await bad.click();
  await expect(bad).toHaveAttribute('data-excluded', 'true');
  const refit = page.locator('[data-action="stress-refit"]');
  await expect(refit).toHaveText('Refit (1 excluded)');
  await expect(status).toContainText('press Refit');
  await expectNewCompletedCalculation(page, () => refit.click());
  await expect(status).not.toContainText('press Refit', { timeout: STAGE_TIMEOUT_MS });
  await expect(status).toContainText('σ₁₂ = 59');
  await expect(page.locator('#stage .stress-point[data-key="45 30"]'))
    .toHaveAttribute('data-excluded', 'true');
  await expect(page.locator('#stage details.stage[data-stage="excluded_measurements"]'))
    .toContainText('excluded by the analyst');
  // And back again.
  await page.locator('[data-action="stress-include-all"]').click();
  await expect(page.locator('[data-action="stress-refit"]')).toHaveText('Refit (0 excluded)');
  expect(browserErrors).toEqual([]);
});

test('a lattice parameter is determined at a synchrotron wavelength', async ({ page }) => {
  test.setTimeout(180_000);
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'XRD');
  await page.locator('#subtabs .viewtab[data-view="xrd.lattice_parameters"]').click();
  const radiation = page.locator('#rail-body select').filter({ hasText: 'Monochromatic / synchrotron' });
  await radiation.selectOption('monochromatic');
  await page.getByRole('spinbutton', { name: /Monochromatic wavelength/ }).fill('0.5');
  await expectNewCompletedCalculation(page, () =>
    page.getByRole('button', { name: 'Determine lattice parameters', exact: true }).click(),
  );
  await expect(page.locator('#stage .plot__status').first()).toContainText('a = 3.53', {
    timeout: STAGE_TIMEOUT_MS,
  });
  await expect(page.locator('#stage')).toContainText('0.5 Å');
  expect(browserErrors).toEqual([]);
});

test('completes the critical default calculations across panels', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  const journeys = [
    ['Crystal Viewer', 'Build structure'],
    ['Composite SAED', 'Simulate pattern'],
    ['XRD', 'Simulate XRD pattern'],
    ['Variants', 'Show variants'],
    ['Texture', 'Build texture'],
  ];

  for (const [workspace, action] of journeys) {
    await openPanel(page, workspace);
    await expectNewCompletedCalculation(page, () =>
      page.getByRole('button', { name: action, exact: true }).click(),
    );
  }

  await openPanel(page, 'TEM Solver');
  await page.getByRole('button', { name: 'Auto-pick', exact: true }).click();
  await expectNewCompletedCalculation(page, () =>
    page.getByRole('button', { name: 'Index the pattern', exact: true }).click(),
  );

  await workspaceTab(page, 'Calculator').click();
  await expectNewCompletedCalculation(page, () =>
    page.getByRole('button', { name: 'Calculate', exact: true }).click(),
  );

  expect(browserErrors).toEqual([]);
});

test('surfaces a service failure to both the message log and the user', async ({ page }) => {
  await openWorkbench(page);
  await page.route('**/api/call', async (route) => {
    const request = route.request().postDataJSON();
    if (request.operation?.startsWith('calc.')) {
      await route.fulfill({
        status: 400,
        contentType: 'application/json',
        body: JSON.stringify({
          ok: false,
          error: {
            code: 'browser_test.injected',
            message: 'Synthetic browser-test failure.',
            hint: 'This response is injected by the Playwright error-path test.',
          },
          // The envelope's own narration is what the console renders, so the
          // injected failure must carry one exactly as the server would.
          log: [
            {
              sequence: 90001,
              time: Date.now() / 1000,
              level: 'error',
              message: 'Synthetic browser-test failure.',
              source: request.operation,
            },
          ],
        }),
      });
      return;
    }
    await route.continue();
  });

  await workspaceTab(page, 'Calculator').click();
  await expect(page.locator('.toast')).toContainText('Synthetic browser-test failure.');
  await openConsole(page);
  await expect(page.locator('.console__entry--error')).toHaveCount(1);
  await expect(page.locator('.console__entry--error')).toContainText(
    'Synthetic browser-test failure.',
  );
});

test('the console narrates a session and filters it by severity', async ({ page }) => {
  await openWorkbench(page);

  // Collapsed, the bar still reports: a user who never opens the console must
  // still see that something happened. It shows the *newest* message, so the
  // assertion is that it is not idle rather than that it holds any one line —
  // by the time the first panel has drawn, the start-up notice is history.
  await expect(page.locator('#console-toggle')).not.toContainText('Ready');
  await expect(page.locator('#console-toggle')).toContainText('messages');

  await openConsole(page);
  const stream = page.locator('#console-stream');
  await expect(stream.locator('.console__entry')).not.toHaveCount(0);
  // The start-up notice lives in the stream, where nothing displaces it.
  await expect(stream).toContainText('ready in the web shell');

  // Every entry carries a time, a severity mark and the surface that reported
  // it, so a message can be traced back without guessing.
  const first = stream.locator('.console__entry').first();
  await expect(first.locator('.console__time')).not.toBeEmpty();
  await expect(first.locator('.console__source')).not.toBeEmpty();

  await workspaceTab(page, 'Calculator').click();
  await expect(stream).toContainText('Opened the Calculator workspace.');

  // Errors only: the panel-switch note is info, so it must disappear.
  await page.locator('#console-threshold').selectOption('40');
  await expect(stream).not.toContainText('Opened the Calculator workspace.');
  await page.locator('#console-threshold').selectOption('0');
  await expect(stream).toContainText('Opened the Calculator workspace.');

  // The text filter is what makes a long session searchable.
  await page.locator('#console-search').fill('workspace');
  await expect(stream.locator('.console__entry')).not.toHaveCount(0);
  await page.locator('#console-search').fill('no message says this');
  await expect(stream.locator('.console__entry')).toHaveCount(0);
  await expect(page.locator('.console__empty')).toContainText('No message matches this filter.');
});

/*
 * The figure has to be whole on arrival.
 *
 * The failure this guards against is silent: an SVG with a square viewBox on a
 * wide stage takes its width as its height, so the card grows past the bottom
 * of the window and the first thing a user does on every panel is scroll. It
 * looks fine in a screenshot of the top of the page, which is why it survived.
 */
/*
 * The HRTEM workspace, which the browser lane did not reach until now.
 *
 * Two things are checked that no unit test can. The panel must actually run:
 * it was written against a mount context it does not have -- `form.read`,
 * `context.spin`, a two-argument `renderResult` -- so every button on it threw,
 * and a manifest test cannot see that. And a lens carrying a residual non-round
 * aberration must say so on the figure: a reader who is shown one radial cut of
 * an astigmatic lens, with nothing marking it as one direction out of many,
 * will read a directional number as the resolution of the instrument.
 */
test('the HRTEM workspace images a crystal and shows what a residual aberration costs', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1400, height: 900 });
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'HRTEM Simulation');

  const view = (id) => page.locator(`#subtabs .viewtab[data-view="${id}"]`).click();

  // Every view must be reachable from the shell's strip: a view without a tab
  // is a view no user can open.
  await expect(page.locator('#subtabs .viewtab')).toHaveCount(3);
  await expect(page.locator('#subtabs .viewtab[aria-selected="true"]')).toHaveText('Micrograph');

  // The micrograph is an SVG image in angstroms, not an <img>: the plot frame's
  // zoom, pan and cursor attach only to SVG, and as an <img> the picture could
  // not be zoomed at all. Its status carries the field of view, which is the
  // number that proves a simulation ran rather than a placeholder appearing.
  const micrograph = page.locator('#stage .hrem-sim-stage svg.hrem-figure').first();
  await expect(micrograph.locator('image')).toHaveCount(1, { timeout: 60_000 });
  await expect(micrograph).toBeVisible();
  await expect(page.locator('#stage .hrem-sim-stage')).toContainText('Field of view');
  await expect(page.locator('#stage .hrem-sim-stage')).toContainText('thick');
  await expect(page.locator('#stage .hrem-sim-stage')).toContainText('point resolution');

  // Zoom is proved by the frame's own readout moving off 100% under the wheel,
  // and the cursor by reading a position in angstroms rather than in pixels.
  const microFrame = page.locator('#stage .hrem-sim-stage > .plot').first();
  const box = await micrograph.boundingBox();
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.wheel(0, -600);
  await expect(microFrame.locator('.plot__zoom')).not.toHaveText('100%');
  await page.mouse.move(box.x + box.width / 3, box.y + box.height / 3);
  await expect(microFrame.locator('.plot__cursor')).toContainText('Å');
  await microFrame.getByRole('button', { name: 'Fit', exact: true }).click();
  await expect(microFrame.locator('.plot__zoom')).toHaveText('100%');

  // Both figures must fit the stage: they share its height rather than each
  // claiming it, which is what the figure-layout rule asks of anything drawn
  // on the stage.
  const fits = await page.evaluate(() => {
    const stage = document.getElementById('stage');
    const cards = [...stage.querySelectorAll('.hrem-sim-stage > .plot')];
    const bottom = (node) => Math.round(node.getBoundingClientRect().bottom);
    return {
      cards: cards.map(bottom),
      count: cards.length,
      stage: Math.round(stage.getBoundingClientRect().bottom),
      drawing: Math.round(
        stage.querySelector('.hrem-sim-stage svg.hrem-figure')?.getBoundingClientRect().height ?? 0,
      ),
    };
  });
  expect(fits.count).toBe(2);
  for (const cardBottom of fits.cards) expect(cardBottom).toBeLessThanOrEqual(fits.stage);
  expect(fits.drawing).toBeGreaterThan(150);

  // The series view: one multislice run imaged at every defocus of the series,
  // drawn as one tableau in angstroms beside the contrast and beam plate. The
  // default series is seven defoci, so the status names a seven-column tableau.
  await view('tem.hrtem_series');
  await expectNewCompletedCalculation(page, () =>
    page.getByRole('button', { name: 'Run series', exact: true }).click(),
  );
  const seriesStage = page.locator('#stage .hrem-series-stage');
  await expect(seriesStage.locator('svg.hrem-figure image').first()).toBeVisible({
    timeout: 60_000,
  });
  await expect(seriesStage).toContainText('× 7 images');
  await expect(seriesStage).toContainText('from one multislice run');
  await expect(seriesStage.locator('svg.hrem-series-chart polyline').first()).toBeVisible();
  await view('tem.simulate_hrem');

  // An .xyz structure opened in the rail becomes the specimen: the result names
  // the file and reports its atom count rather than the built-in crystal's.
  const cluster = ['3', 'Lattice="10 0 0 0 10 0 0 0 10" cluster',
    'Au 5 5 5', 'Au 7.9 5 5', 'Au 5 7.9 5'].join('\n');
  await expectNewCompletedCalculation(page, () =>
    page.locator('.rail .hrem-structure input[type="file"]').setInputFiles({
      name: 'cluster.xyz',
      mimeType: 'text/plain',
      buffer: Buffer.from(`${cluster}\n`),
    }),
  );
  await expect(page.locator('.rail .hrem-structure')).toContainText('cluster.xyz: 3 atoms');
  await expect(page.locator('#stage .summary')).toContainText('3-atom structure read from cluster.xyz');

  // The transfer view, on a round lens first: nothing about azimuth to say.
  await view('tem.ctf_calculator');
  await expectNewCompletedCalculation(page, () =>
    page.getByRole('button', { name: 'Calculate CTF', exact: true }).click(),
  );
  const chart = page.locator('#stage svg.hrem-ctf-chart');
  await expect(chart).toBeVisible();
  await expect(page.locator('#stage .hrem-ctf-stage .plot__status')).toContainText('every azimuth');
  await expect(page.locator('#stage .hrem-legend')).toContainText('Damped transfer');

  // Now the same lens with 20 A of two-fold astigmatism at 30 degrees. The
  // expectation is algebraic rather than recorded: the term enters chi as a
  // cosine of twice the azimuth, so the coarsest direction is 90 degrees from
  // its axis, and the cut taken along the axis is a round lens at defocus
  // Df + C12. The figure must gain a band, and the reading must say which
  // direction the quoted resolution belongs to.
  // Both forms stay mounted so the panel keeps one rail; only the current view's
  // is shown. The visible one is the one to type into. Within it the numeric
  // boxes run voltage, defocus, Cs, C5, then the astigmatism pair.
  const ctfNumber = (index) =>
    page.locator('.rail .hrem-form:not([hidden]) input[type="number"]').nth(index);
  await ctfNumber(4).fill('20');
  await ctfNumber(5).fill('30');
  await expectNewCompletedCalculation(page, () =>
    page.getByRole('button', { name: 'Calculate CTF', exact: true }).click(),
  );
  await expect(page.locator('#stage .hrem-ctf-stage .plot__status')).toContainText('shaded band');
  await expect(chart.locator('polygon')).toHaveCount(1);
  await expect(page.locator('#stage .hrem-legend')).toContainText('Transfer over all azimuths');
  await expect(page.locator('#stage .hrem-legend')).toContainText('C12 = 20.0');
  await expect(page.locator('#stage .summary')).toContainText('not the whole lens');

  expect(browserErrors).toEqual([]);
});

/*
 * The progress bar, which is the whole shell's answer to "how long is this
 * going to take".
 *
 * Checked in two halves, because the interesting chain crosses the wire and a
 * test that samples a bar mid-run is really measuring how fast the runner is.
 * First: a real operation emits progress ticks that arrive at the client, which
 * proves the reporting path from the loop through the sink, the log record and
 * the envelope. Second: a tick renders as a measured percentage with both
 * times, which proves the presentation. Neither depends on the clock.
 */
/** Width and height of a PNG, read from its IHDR chunk. */
function pngSize(bytes) {
  expect([...bytes.subarray(0, 8)]).toEqual([137, 80, 78, 71, 13, 10, 26, 10]);
  return { width: bytes.readUInt32BE(16), height: bytes.readUInt32BE(20) };
}

/** Open a frame's Save menu, choose an item, and return the downloaded bytes. */
async function saveFromMenu(page, frame, item) {
  await frame.locator('.export-menu > summary').click();
  const download = page.waitForEvent('download');
  await frame
    .getByRole('menuitem', typeof item === 'string' ? { name: item, exact: true } : { name: item })
    .click();
  const file = await download;
  return { name: file.suggestedFilename(), bytes: readFileSync(await file.path()) };
}

/*
 * The HRTEM picture is the simulation output, and a copy of it that has been
 * redrawn is a resampled copy. The frame therefore offers the PNG byte for
 * byte, at exactly the simulated pixel count, and does so through a download:
 * the clipboard needs a permission a browser grants only to a secure origin,
 * so a copy button alone left intranet users with no way to get the image.
 */
test('the HRTEM micrograph downloads at the resolution it was simulated at', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1400, height: 900 });
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'HRTEM Simulation');
  const micrograph = page.locator('#stage .hrem-sim-stage svg.hrem-figure').first();
  await expect(micrograph.locator('image')).toHaveCount(1, { timeout: 60_000 });
  const frame = page.locator('#stage .hrem-sim-stage > .plot').first();
  const href = await micrograph.locator('image').getAttribute('href');
  const expected = pngSize(Buffer.from(href.split(',')[1], 'base64'));

  const native = await saveFromMenu(page, frame, /simulation, \d+ × \d+ px/);
  expect(native.name).toBe(`pytex-hrtem-micrograph-${expected.width}x${expected.height}px.png`);
  expect(pngSize(native.bytes)).toEqual(expected);
  // Byte for byte: the file is the simulation's own PNG, not a redrawing of it.
  expect(native.bytes.equals(Buffer.from(href.split(',')[1], 'base64'))).toBe(true);

  // The figure as drawn, at print resolution, never coarser than the data.
  const drawn = await saveFromMenu(page, frame, 'Download PNG');
  const size = pngSize(drawn.bytes);
  expect(size.width).toBeGreaterThanOrEqual(Math.max(1200, expected.width));

  const spectrum = page.locator('#stage .hrem-sim-stage > .plot').nth(1);
  const power = await saveFromMenu(page, spectrum, /spectrum, \d+ × \d+ px/);
  expect(power.name).toMatch(/^pytex-hrtem-power-spectrum-\d+x\d+px\.png$/);

  // The computed numbers themselves: 32-bit float TIFFs at the simulated size.
  const intensity = await saveFromMenu(page, frame, /Download TIFF \(micrograph/);
  expect(intensity.name).toBe(
    `pytex-hrtem-micrograph-${expected.width}x${expected.height}px-float32.tif`,
  );
  expect(intensity.bytes.subarray(0, 4).toString('latin1')).toBe('II*\u0000');
  const powerTiff = await saveFromMenu(page, spectrum, /Download TIFF \(power spectrum/);
  expect(powerTiff.name).toMatch(/^pytex-hrtem-power-spectrum-\d+x\d+px-float32\.tif$/);
  expect(browserErrors).toEqual([]);
});

/*
 * Every computed raster the workbench draws can be saved at its own pixels, not
 * only as a redrawing of the figure: the HRTEM series as a native montage and as
 * a ZIP of every image, a CBED pattern, and an EBSD map with one pixel per
 * measurement.
 */
test('every computed image downloads at its native resolution', async ({ page }) => {
  await page.setViewportSize({ width: 1400, height: 900 });
  const browserErrors = await openWorkbench(page);

  await openPanel(page, 'HRTEM Simulation');
  await page.locator('#subtabs .viewtab[data-view="tem.hrtem_series"]').click();
  await expectNewCompletedCalculation(page, () =>
    page.getByRole('button', { name: 'Run series', exact: true }).click(),
  );
  const series = page.locator('#stage .hrem-series-stage > .plot').first();
  await expect(series.locator('svg.hrem-figure image').first()).toBeVisible({ timeout: 60_000 });
  const tableau = await saveFromMenu(page, series, /tableau at native pixels/);
  expect(tableau.name).toMatch(/^pytex-hrtem-tableau-\d+x\d+px\.png$/);
  const bundle = await saveFromMenu(page, series, /Download ZIP/);
  expect(bundle.name).toMatch(/^pytex-hrtem-series-\d+x\d+-images\.zip$/);
  expect(bundle.bytes.subarray(0, 2).toString('latin1')).toBe('PK');

  await openPanel(page, 'CBED');
  const cbed = page.locator('#stage .plot').first();
  await expect(cbed.locator('svg image').first()).toBeVisible({ timeout: 60_000 });
  const pattern = await saveFromMenu(page, cbed, /pattern as shown/);
  const shown = pngSize(pattern.bytes);
  expect(pattern.name).toBe(`pytex-cbed-pattern-${shown.width}x${shown.height}px.png`);
  const linear = await saveFromMenu(page, cbed, /linear intensity/);
  expect(pngSize(linear.bytes)).toEqual(shown);

  await openPanel(page, 'IPF map');
  const map = page.locator('#stage .plot').first();
  await expect(map.locator('svg image').first()).toBeVisible({ timeout: 60_000 });
  const measured = await saveFromMenu(page, map, /one pixel per measurement/);
  const mapSize = pngSize(measured.bytes);
  expect(measured.name).toBe(`pytex-ebsd-map-${mapSize.width}x${mapSize.height}px.png`);
  expect(browserErrors).toEqual([]);
});

test('a server-drawn figure downloads as PNG and SVG from its own card', async ({ page }) => {
  test.setTimeout(180_000);
  await page.setViewportSize({ width: 1400, height: 900 });
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'XRD');
  await expectNewCompletedCalculation(page, () =>
    page.locator('#subtabs .viewtab[data-view="xrd.lattice_parameters"]').click().then(() =>
      page.getByRole('button', { name: 'Determine lattice parameters', exact: true }).click(),
    ),
  );
  const card = page.locator('#stage .result-figure[data-figure="normalized_residuals"]');
  // Selecting the sub-workspace runs it once on its own, so the success
  // entry the helper counted is that run, not the button's. The button's
  // determination - six peak fits, a Le Bail decomposition and half a dozen
  // server-drawn figures - is still in flight when this line is reached.
  await expect(card.locator('img')).toBeVisible({ timeout: STAGE_TIMEOUT_MS });
  const png = await saveFromMenu(page, card, 'Download PNG');
  expect(png.name).toBe('pytex-normalized-residuals.png');
  // 300 dpi at the figure's drawn width of 6.4 inches.
  expect(pngSize(png.bytes).width).toBe(1920);
  const svgFile = await saveFromMenu(page, card, 'Download SVG');
  expect(svgFile.bytes.toString('utf-8')).toMatch(/^<svg/);

  // A plot drawn in the page itself exports too, through the same menu.
  const plot = page.locator('#stage > .plot, #stage .plot').first();
  const plotPng = await saveFromMenu(page, plot, 'Download PNG');
  expect(pngSize(plotPng.bytes).width).toBeGreaterThan(1000);
  expect(browserErrors).toEqual([]);
});

/*
 * Every workspace that draws a figure lets it be saved at full resolution.
 *
 * The Save menu is mounted by the one plot frame every panel uses, so this
 * walks every panel, waits for a drawing, and takes a real PNG download from
 * it: a panel whose stage composes several drawings, or one that draws on a
 * canvas, must export as reliably as a single SVG does.
 */
test('every drawn figure in every workspace downloads as a full-resolution PNG', async ({
  page,
}) => {
  test.setTimeout(600_000);
  await page.setViewportSize({ width: 1400, height: 900 });
  const browserErrors = await openWorkbench(page);
  const saved = [];
  const panels = [
    ...WORKSPACES.filter((name) => !Object.values(PANEL_PATH).some(([ws]) => ws === name)),
    ...Object.keys(PANEL_PATH),
  ];
  for (const panel of panels) {
    await openPanel(page, panel);
    const frame = page
      .locator('#stage .plot')
      .filter({ has: page.locator('.plot__canvas svg, .plot__canvas canvas') })
      .first();
    const drawn = await frame
      .waitFor({ state: 'visible', timeout: 45_000 })
      .then(() => true)
      .catch(() => false);
    if (!drawn) continue;
    const { name, bytes } = await saveFromMenu(page, frame, 'Download PNG');
    const size = pngSize(bytes);
    expect(name).toMatch(/^pytex-.*\.png$/);
    expect(Math.max(size.width, size.height)).toBeGreaterThanOrEqual(2400);
    saved.push(panel);
  }
  for (const panel of FIGURE_PANELS) expect(saved).toContain(panel);
  expect(browserErrors).toEqual([]);
});

test('a long operation reports progress that reaches the browser', async ({ page }) => {
  const browserErrors = await openWorkbench(page);

  const ticks = await page.evaluate(async () => {
    const api = await import('/js/core/api.js');
    await api.call('xrd.phase_identification', {
      candidates: {
        phases: [
          { phase: { builtin: 'ni_fcc' } },
          { phase: { builtin: 'cu_fcc' } },
          { phase: { builtin: 'fe_bcc' } },
          { phase: { builtin: 'al_fcc' } },
        ],
      },
    });
    const log = await import('/js/core/logbook.js');
    return log
      .entries()
      .filter((entry) => entry.level === 'progress' && entry.source === 'xrd.phase_identification')
      .map((entry) => ({ progress: entry.progress, message: entry.message }));
  });

  // The console collapses the ticks of one task onto one entry, so what is
  // asserted here is that the operation reported at all, and that what arrived
  // is a real fraction with the stage the operation named.
  expect(ticks.length).toBeGreaterThan(0);
  expect(ticks[ticks.length - 1].progress).toBeCloseTo(1, 6);
  expect(ticks.some((tick) => /Scoring candidate phases/.test(tick.message))).toBe(true);

  expect(browserErrors).toEqual([]);
});

test('the bar states the percentage, the time spent and the time left', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  const bar = page.locator('.progress');

  // Nothing is running, so there is nothing to say.
  await expect(bar).toBeHidden();

  const shown = await page.evaluate(async () => {
    const log = await import('/js/core/logbook.js');
    const estimates = await import('/js/core/estimates.js');
    estimates.forgetDurations();
    const read = () => ({
      hidden: document.querySelector('.progress').hidden,
      kind: document.querySelector('.progress').dataset.kind,
      valuenow: document.querySelector('.progress').getAttribute('aria-valuenow'),
      width: document.querySelector('.progress__fill').style.width,
      label: document.querySelector('.progress__label').textContent,
      times: document.querySelector('.progress__times').textContent,
    });

    // A first run of something that cannot count its own work: elapsed time
    // only, and no percentage, because none is known.
    log.beginCall('spec', 'A slow operation', 'spec.operation');
    const unknown = read();

    // The same run once it reports a measured fraction of its own work.
    log.ingest([
      {
        sequence: 900001,
        time: Date.now() / 1000,
        level: 'progress',
        message: 'Scoring candidate phases: 40% complete.',
        source: 'spec.operation',
        task: 'spec.operation',
        progress: 0.4,
        eta_seconds: 18,
        detail: { stage: 'Scoring candidate phases' },
      },
    ]);
    const measured = read();

    // A tick replayed from the buffer after an earlier run of the same
    // operation must not move this run's bar to where that one ended.
    log.ingest([
      {
        sequence: 900002,
        time: Date.now() / 1000 - 600,
        level: 'progress',
        message: 'stale',
        source: 'spec.operation',
        task: 'spec.operation',
        progress: 0.99,
        detail: { stage: 'stale' },
      },
    ]);
    const afterStale = read();
    log.endCall('spec');
    const afterEnd = read();

    // And the third state: no ticks, but this operation has run here before.
    estimates.recordDuration('spec.operation', 8000);
    estimates.recordDuration('spec.operation', 8000);
    log.beginCall('spec2', 'A slow operation', 'spec.operation');
    const estimated = read();
    log.endCall('spec2');
    estimates.forgetDurations();

    return { unknown, measured, afterStale, afterEnd, estimated };
  });

  expect(shown.unknown.hidden).toBe(false);
  expect(shown.unknown.kind).toBe('unknown');
  expect(shown.unknown.valuenow).toBe('');
  expect(shown.unknown.times).toContain('elapsed');
  expect(shown.unknown.times).toContain('unknown');

  expect(shown.measured.kind).toBe('measured');
  expect(shown.measured.valuenow).toBe('40');
  expect(shown.measured.width).toBe('40%');
  expect(shown.measured.label).toContain('Scoring candidate phases');
  expect(shown.measured.label).toContain('40%');
  expect(shown.measured.times).toContain('elapsed');
  expect(shown.measured.times).toContain('left');

  // The stale tick left the bar exactly where the live one put it.
  expect(shown.afterStale.valuenow).toBe('40');

  // The bar goes away when the work does, rather than sitting at 100%.
  expect(shown.afterEnd.hidden).toBe(true);

  expect(shown.estimated.kind).toBe('estimated');
  expect(shown.estimated.label).toContain('about');
  expect(shown.estimated.times).toContain('estimated from 2 previous runs');

  expect(browserErrors).toEqual([]);
});

/*
 * The bar must not cost the stage any height.
 *
 * The first version of it was a row above the message bar, and that row took
 * its height from the stage: the crystal viewer's orientation dock stopped
 * fitting beside the structure. The stage is the one thing on this page allowed
 * to claim space, so this pins the bar's own cost at zero.
 */
test('the progress bar takes no height from the stage', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await openWorkbench(page);

  const heights = await page.evaluate(async () => {
    const stageBefore = document.getElementById('stage').getBoundingClientRect().height;
    const log = await import('/js/core/logbook.js');
    log.beginCall('spec', 'A slow operation', 'spec.operation');
    const stageDuring = document.getElementById('stage').getBoundingClientRect().height;
    const barHeight = document.querySelector('.progress').getBoundingClientRect().height;
    log.endCall('spec');
    return { stageBefore, stageDuring, barHeight };
  });

  expect(heights.stageDuring).toBeCloseTo(heights.stageBefore, 1);
  // Drawn, but out of flow: it overlays the edge of the message bar.
  expect(heights.barHeight).toBeGreaterThan(0);
  expect(heights.barHeight).toBeLessThan(8);
});

test('shows every figure and its controls without scrolling the stage', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 720 });
  const browserErrors = await openWorkbench(page);

  for (const workspace of FIGURE_PANELS) {
    await openPanel(page, workspace);
    const plot = page.locator('#stage .plot').first();
    await expect(plot).toBeVisible();
    // Every panel runs its first example on mount; the card is only worth
    // measuring once that drawing has arrived in it.
    await expect(plot.locator('svg').first()).toBeVisible({ timeout: 20_000 });
    const fits = await page.evaluate(() => {
      const stage = document.getElementById('stage');
      const card = stage.querySelector('.plot');
      const controls = card.querySelector('.plot__controls');
      const visible = controls && getComputedStyle(controls).display !== 'none';
      const bottom = (node) => Math.round(node.getBoundingClientRect().bottom);
      return {
        card: bottom(card),
        controls: visible ? bottom(controls) : null,
        stage: Math.round(stage.getBoundingClientRect().bottom),
        drawing: Math.round(card.querySelector('svg')?.getBoundingClientRect().height ?? 0),
      };
    });
    expect(fits.card).toBeLessThanOrEqual(fits.stage);
    if (fits.controls !== null) expect(fits.controls).toBeLessThanOrEqual(fits.stage);
    // A card that fits because the drawing collapsed is not a pass.
    expect(fits.drawing).toBeGreaterThan(150);
  }

  expect(browserErrors).toEqual([]);
});

/*
 * The EBSD workspace's forward problem: the pattern behind every indexed point.
 *
 * Three things are worth pinning in a browser. The panel must draw a pattern
 * without a scan, because it is the one view here that needs none. Every band's
 * name must sit *on the screen* — the traces arrive clipped to a generous
 * margin so that a Kossel conic keeps its shape, and a name placed by a
 * fraction along the whole trace would be eaten by the clip without a trace of
 * its own. And the names must run along their bands, the convention every
 * Kikuchi figure in the application shares.
 */
test('the EBSD workspace simulates a Kikuchi pattern and names its bands along them', async ({
  page,
}) => {
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'Kikuchi simulator');

  const pattern = page.locator('svg[aria-label="Simulated EBSD Kikuchi pattern"]');
  await expect(pattern).toBeVisible({ timeout: 30_000 });
  await expect.poll(() => pattern.locator('polyline').count()).toBeGreaterThan(10);

  const status = page.locator('#stage .plot__status');
  await expect(status).toContainText('band(s)');
  await expect(status).toContainText('intensities kinematic');

  const labels = await page.evaluate(() => {
    const svg = document.querySelector('svg[aria-label="Simulated EBSD Kikuchi pattern"]');
    const box = svg.viewBox.baseVal;
    return [...svg.querySelectorAll('text')]
      .filter((node) => /^\(/.test(node.textContent ?? ''))
      .map((node) => ({
        x: Number(node.getAttribute('x')),
        y: Number(node.getAttribute('y')),
        angle: Number(/rotate\(([-\d.]+)/.exec(node.getAttribute('transform') ?? '')?.[1]),
        width: box.width,
        height: box.height,
      }));
  });

  expect(labels.length).toBeGreaterThan(3);
  for (const label of labels) {
    expect(label.x).toBeGreaterThan(0);
    expect(label.x).toBeLessThan(label.width);
    expect(label.y).toBeGreaterThan(0);
    expect(label.y).toBeLessThan(label.height);
    expect(Number.isFinite(label.angle)).toBe(true);
  }
  // A cube-oriented crystal on a tilted stage gives bands at several slopes, so
  // labels that were all upright would mean the rotation was not applied.
  expect(labels.some((label) => Math.abs(label.angle) > 5)).toBe(true);

  // The geometry is stated beside the picture, including the one number that
  // checks the whole convention.
  const readout = page.locator('#stage .plot__readout-panel');
  await expect(readout).toContainText('Specimen normal at');
  await expect(readout).toContainText('0.364');

  // Turning the names off takes them away rather than leaving them stale.
  await page.locator('#stage').getByRole('button', { name: 'Indices', exact: true }).click();
  await expect
    .poll(() =>
      page.evaluate(() => {
        const svg = document.querySelector('svg[aria-label="Simulated EBSD Kikuchi pattern"]');
        return [...svg.querySelectorAll('text')].filter((node) =>
          /^\(/.test(node.textContent ?? ''),
        ).length;
      }),
    )
    .toBe(0);

  expect(browserErrors).toEqual([]);
});

test('zooms below 100% and pans with the pan tool', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await workspaceTab(page, 'Variants').click();
  // The pole figure, explicitly: the panel opens on the variant wall, which is
  // a grid of thirteen small scenes rather than one drawing, and zoom and pan
  // are properties of a single figure's frame.
  await expectNewCompletedCalculation(page, () =>
    page.locator('#rail-body').getByLabel('View').selectOption('variants.pole_figure'),
  );
  await expect(page.locator('#stage .plot svg').first()).toBeVisible({ timeout: 20_000 });
  const zoom = page.locator('.plot__zoom');
  await expect(zoom).toHaveText('100%');

  const box = () => page.locator('#stage .plot svg').getAttribute('viewBox');
  const fitted = await box();

  const zoomOut = page.getByRole('button', { name: 'Zoom out', exact: true });
  for (let click = 0; click < 3; click += 1) await zoomOut.click();
  // Zoom out used to stop at Fit; it now runs below it.
  const percent = Number((await zoom.textContent()).replace('%', ''));
  expect(percent).toBeLessThan(100);

  const before = await box();
  const pan = page.getByRole('button', { name: 'Pan tool', exact: true });
  await pan.click();
  await expect(pan).toHaveAttribute('aria-pressed', 'true');
  const surface = page.locator('#stage .plot svg');
  const rect = await surface.boundingBox();
  await page.mouse.move(rect.x + rect.width / 2, rect.y + rect.height / 2);
  await page.mouse.down();
  await page.mouse.move(rect.x + rect.width / 2 + 90, rect.y + rect.height / 2 + 50, { steps: 6 });
  await page.mouse.up();
  expect(await box()).not.toBe(before);

  await page.getByRole('button', { name: 'Fit', exact: true }).click();
  await expect(zoom).toHaveText('100%');
  // Fit is the whole drawing again, whatever the zoom and pan did in between.
  expect(await box()).toBe(fitted);

  expect(browserErrors).toEqual([]);
});

test('reads the picked spots off the TEM pattern itself', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'TEM Solver');

  /*
   * The numbers are read *while* the plate is worked on, so they are under the
   * drawing rather than over it.
   *
   * They used to be a card pinned to the top-left corner of the figure, painted
   * beneath it so the pattern masked it and a hover raised it. That is right for
   * a picture that is looked at and wrong for one that is picked on: the corner
   * it covered is a corner of the data, and the measurement was hidden behind
   * the very spots it measures. The readout bar can never overlap the drawing,
   * which is the property this asserts.
   */
  const readout = patternControl(page, '.plot__readout');
  await expect(readout).toBeVisible();
  await expect(readout).toContainText('Measured picks');
  // The live cursor lives there too, resting on a dash until the pointer moves.
  await expect(patternControl(page, '.plot__cursor')).toHaveText('—');

  await page.getByRole('button', { name: 'Auto-pick', exact: true }).click();
  await expect(readout.locator('tbody tr').first()).toBeVisible();
  const rows = await readout.locator('tbody tr').count();
  expect(rows).toBeGreaterThan(1);

  // #, R/px, |g|, d, ratio, angle — the three numbers a plate is identified by,
  // plus the two radii they come from.
  await expect(readout.locator('thead th')).toHaveText(['#', 'R / px', '|g| / Å⁻¹', 'd / Å', 'd1/d', '∠ / °']);

  const first = readout.locator('tbody tr').first();
  // The reference spot: its ratio to itself is 1 and it has no angle to itself.
  await expect(first.locator('td').nth(4)).toHaveText('1.000');
  await expect(first.locator('td').nth(5)).toHaveText('—');

  const second = readout.locator('tbody tr').nth(1);
  const g = Number(await second.locator('td').nth(2).innerText());
  const d = Number(await second.locator('td').nth(3).innerText());
  const ratio = Number(await second.locator('td').nth(4).innerText());
  const angle = Number(await second.locator('td').nth(5).innerText());
  expect(g).toBeGreaterThan(0);
  // |g| and d are the same measurement stated two ways, and must agree.
  expect(Math.abs(g * d - 1)).toBeLessThan(0.01);
  expect(ratio).toBeGreaterThan(0);
  expect(angle).toBeGreaterThanOrEqual(0);
  expect(angle).toBeLessThanOrEqual(180);

  // Nothing in the bar overlaps the drawing, at any pick count.
  const clear = await page.evaluate(() => {
    const plot = document
      .querySelector('svg[aria-label="Diffraction pattern"]')
      .closest('.plot');
    const drawing = plot.querySelector('.plot__stage').getBoundingClientRect();
    const bar = plot.querySelector('.plot__readout').getBoundingClientRect();
    const stage = document.getElementById('stage').getBoundingClientRect();
    return {
      below: bar.top >= drawing.bottom - 1,
      drawingHeight: drawing.height,
      insideStage: bar.bottom <= stage.bottom + 1,
    };
  });
  expect(clear.below).toBe(true);
  expect(clear.insideStage).toBe(true);
  // The figure still has room to be a figure.
  expect(clear.drawingHeight).toBeGreaterThan(150);

  // The cursor reports the radius from the beam and the |g| it corresponds to,
  // which is the reading taken while hovering rather than after clicking.
  const cursorText = await page.evaluate(() => {
    const svg = document.querySelector('svg[aria-label="Diffraction pattern"]');
    const box = svg.getBoundingClientRect();
    svg.dispatchEvent(
      new PointerEvent('pointermove', {
        bubbles: true,
        clientX: box.left + box.width * 0.7,
        clientY: box.top + box.height * 0.5,
      }),
    );
    return svg.closest('.plot').querySelector('.plot__cursor').textContent;
  });
  expect(cursorText).toContain('px from beam');
  expect(cursorText).toContain('|g|');

  // It reports the picks, so clearing them returns it to its waiting state.
  await page.getByRole('button', { name: 'Clear picks', exact: true }).click();
  await expect(readout).toContainText('Click the transmitted beam');

  expect(browserErrors).toEqual([]);
});

/* ------------------------------------------------ picking the TEM pattern
 *
 * Three failures these pin, all of them things a user saw on screen and could
 * not have diagnosed:
 *
 * 1. A pick made after zooming or panning landed off by the camera offset,
 *    because the panel converted the pointer itself instead of asking the frame
 *    that owns the viewBox.
 * 2. Two picks produced a lattice through neither of them, because a
 *    rank-deficient least squares answered anyway.
 * 3. A typed coordinate reverted, because focusing the field rebuilt the table
 *    the field was in.
 */

/** Open a practice plate and return a screen<->image coordinate converter. */
async function openPlate(page) {
  await openPanel(page, 'TEM Solver');
  const surface = page.locator(PATTERN_SVG);
  await expect(surface).toBeVisible({ timeout: 20_000 });
  await expect(patternControl(page, '.plot__zoom')).toHaveText('100%');
  return async (x, y) => {
    const geometry = await page.evaluate(() => {
      const svg = document.querySelector('svg[aria-label="Diffraction pattern"]');
      const box = svg.viewBox.baseVal;
      const rect = svg.getBoundingClientRect();
      const scale = Math.min(rect.width / box.width, rect.height / box.height);
      return {
        left: rect.left,
        top: rect.top,
        box: { x: box.x, y: box.y, width: box.width, height: box.height },
        scale,
        offsetX: (rect.width - box.width * scale) / 2,
        offsetY: (rect.height - box.height * scale) / 2,
      };
    });
    return {
      x: geometry.left + geometry.offsetX + (x - geometry.box.x) * geometry.scale,
      y: geometry.top + geometry.offsetY + (y - geometry.box.y) * geometry.scale,
    };
  };
}

/** Every coordinate the pick table is showing, beam first. */
async function pickedCoordinates(page) {
  return page.evaluate(() =>
    [...document.querySelectorAll('.picks__row')].map((row) =>
      [...row.querySelectorAll('.picks__input')].map((input) => Number(input.value)),
    ),
  );
}

test('a pick lands where the pointer is, after zooming and panning', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  const toScreen = await openPlate(page);

  // Move the camera first, then pick. At the fitted view every conversion
  // agrees; the offset is what separates a correct one from a plausible one.
  await patternButton(page, 'Zoom in').click();
  await patternButton(page, 'Zoom in').click();
  const pan = patternButton(page, 'Pan tool');
  await pan.click();
  const rect = await page.locator(PATTERN_SVG).boundingBox();
  await page.mouse.move(rect.x + rect.width / 2, rect.y + rect.height / 2);
  await page.mouse.down();
  await page.mouse.move(rect.x + rect.width / 2 - 70, rect.y + rect.height / 2 + 40, { steps: 6 });
  await page.mouse.up();
  await pan.click();
  await expect(pan).toHaveAttribute('aria-pressed', 'false');

  const target = { x: 512, y: 512 };
  const point = await toScreen(target.x, target.y);
  await page.mouse.click(point.x, point.y);
  await expect(page.locator('.picks__row')).toHaveCount(1);

  const [beam] = await pickedCoordinates(page);
  expect(beam[0]).toBeCloseTo(target.x, 0);
  expect(beam[1]).toBeCloseTo(target.y, 0);

  expect(browserErrors).toEqual([]);
});

test('the view stays where it was put while picking', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  const toScreen = await openPlate(page);
  await patternButton(page, 'Zoom in').click();
  const zoomed = await patternControl(page, '.plot__zoom').textContent();
  expect(Number(zoomed.replace('%', ''))).toBeGreaterThan(100);

  const point = await toScreen(512, 512);
  await page.mouse.click(point.x, point.y);
  await expect(page.locator('.picks__row')).toHaveCount(1);
  // The redraw that follows a pick used to snap the camera back to Fit, which
  // made zooming in to place a spot precisely impossible.
  await expect(patternControl(page, '.plot__zoom')).toHaveText(zoomed);

  expect(browserErrors).toEqual([]);
});

test('two picks lay the lattice through the two picks', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  const toScreen = await openPlate(page);

  // A beam and two reflections of this plate, clicked as a user would.
  const clicks = [
    [512, 512],
    [452.48, 709.3],
    [313.59, 452.73],
  ];
  for (const [x, y] of clicks) {
    const point = await toScreen(x, y);
    await page.mouse.click(point.x, point.y);
  }
  await expect(page.locator('.picks__row')).toHaveCount(3);
  const coordinates = await pickedCoordinates(page);
  for (const [index, [x, y]] of clicks.entries()) {
    expect(coordinates[index][0]).toBeCloseTo(x, 0);
    expect(coordinates[index][1]).toBeCloseTo(y, 0);
  }

  // The beam is where it was clicked and says so, rather than being quietly
  // replaced by a centre that two spots cannot determine.
  const rail = page.locator('.centre-tool');
  await expect(rail).toContainText('held where it was picked', { timeout: 10_000 });
  await expect(rail).toContainText('at least 4 spots');
  await expect(rail.getByRole('button', { name: 'Refine beam from the spots' })).toBeDisabled();
  // Both basis arrows are on picked spots, not on empty nodes.
  await expect(rail).toContainText('a (spot 1');
  await expect(rail).toContainText('b (spot 2');
  await expect(rail).not.toContainText('no pick sits on this node');

  expect(browserErrors).toEqual([]);
});

/*
 * The overlay stops at the edge of the picture.
 *
 * The fitted lattice is generated by walking node indices outwards until the
 * grid certainly covers the image diagonal, so it always overshoots. A viewBox
 * does not contain that overshoot — with `meet` the drawing is letterboxed and
 * anything outside the box is painted over the margins — so the grid ran across
 * blank page beside the pattern, asserting lattice where there is no image.
 *
 * Asserted structurally, because that is where a regression would actually
 * appear: a later overlay appended to the outer element instead of to the
 * clipped group. The lines' own coordinates are checked to still run past the
 * image, so the test cannot pass by the overshoot quietly disappearing and
 * leaving the clip untested.
 */
test('the lattice overlay is clipped to the image', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await openPlate(page);
  await page.getByRole('button', { name: 'Auto-pick', exact: true }).click();
  // The lattice is on by default, so the grid follows the fit without a press.
  // The fit is a round trip, so it arrives after the picks. A handful of lines
  // is the beam crosshair alone; the grid is dozens.
  await expect
    .poll(() => page.locator(`${PATTERN_SVG} line`).count(), { timeout: 20_000 })
    .toBeGreaterThan(20);

  const geometry = await page.evaluate(() => {
    const svg = document.querySelector('svg[aria-label="Diffraction pattern"]');
    const box = svg.viewBox.baseVal;
    const clip = svg.querySelector('clipPath rect');
    let widest = 0;
    for (const line of svg.querySelectorAll('line')) {
      for (const attribute of ['x1', 'x2']) {
        const value = Number(line.getAttribute(attribute));
        widest = Math.max(widest, Math.abs(value - box.width / 2));
      }
    }
    return {
      box: { width: box.width, height: box.height },
      clip: clip && {
        x: Number(clip.getAttribute('x')),
        y: Number(clip.getAttribute('y')),
        width: Number(clip.getAttribute('width')),
        height: Number(clip.getAttribute('height')),
      },
      unclipped: [...svg.children]
        .filter((child) => child.tagName !== 'defs')
        .filter((child) => !child.getAttribute('clip-path'))
        .map((child) => child.tagName),
      widest,
    };
  });

  expect(geometry.clip).toEqual({ x: 0, y: 0, ...geometry.box });
  expect(geometry.unclipped).toEqual([]);
  // The grid really does run past the frame; the clip is what stops it.
  expect(geometry.widest).toBeGreaterThan(geometry.box.width / 2);

  expect(browserErrors).toEqual([]);
});

test('a coordinate typed into the table moves the pick', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await openPlate(page);
  await page.getByRole('button', { name: 'Auto-pick', exact: true }).click();
  await expect(page.locator('.picks__row').first()).toBeVisible();

  const beamX = page.locator('.picks__input').first();
  await expect(beamX).toHaveValue('512.00');
  await beamX.click();
  await beamX.press('Control+a');
  await beamX.type('460');
  await beamX.press('Enter');

  // It must survive the fit that lands a moment later, which used to rebuild
  // the table and put the old value back.
  await expect(beamX).toHaveValue('460.00');
  await page.waitForTimeout(800);
  await expect(beamX).toHaveValue('460.00');
  // With the beam moved off the spots, the fit says so and offers its own.
  await expect(page.locator('.centre-tool')).toContainText('fit says');

  // And the nudge pad moves the same pick, by the step it advertises.
  await page.getByRole('button', { name: 'Move the selected pick right' }).click();
  await expect(beamX).toHaveValue('461.00');

  expect(browserErrors).toEqual([]);
});

test('a pick can be renumbered, promoted and removed from the table', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await openPlate(page);
  await page.getByRole('button', { name: 'Auto-pick', exact: true }).click();
  await expect(page.locator('.picks__row')).toHaveCount(7);

  const before = await pickedCoordinates(page);
  await page.getByRole('button', { name: 'Make spot 1 the transmitted beam' }).click();
  const after = await pickedCoordinates(page);
  // A swap, not a move: the old beam is still a pick, in the row vacated.
  expect(after[0]).toEqual(before[1]);
  expect(after[1]).toEqual(before[0]);

  await page.getByRole('button', { name: 'Remove spot 1' }).click();
  await expect(page.locator('.picks__row')).toHaveCount(6);

  expect(browserErrors).toEqual([]);
});

test('picks can be set from typed coordinates alone', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await openPlate(page);
  await page.getByRole('button', { name: 'Auto-pick', exact: true }).click();
  await expect(page.locator('.picks__row').first()).toBeVisible();

  await page.locator('.picks__io summary').click();
  const area = page.locator('.picks__text');
  await area.fill('512, 512\n452.48, 709.30\n313.59, 452.73');
  await page.getByRole('button', { name: 'Apply these coordinates' }).click();

  await expect(page.locator('.picks__row')).toHaveCount(3);
  expect(await pickedCoordinates(page)).toEqual([
    [512, 512],
    [452.48, 709.3],
    [313.59, 452.73],
  ]);

  expect(browserErrors).toEqual([]);
});

test('a click on an uploaded micrograph snaps to the spot centroid', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await openPlate(page);

  // The micrograph is drawn in the page and handed to the file input as a real
  // File, so this exercises the upload path — including the pixel read that the
  // centroid needs — without a binary fixture in the repository.
  const truth = await page.evaluate(async () => {
    const size = 600;
    const centre = [300, 300];
    const basis = [
      [120, 20],
      [-20, 120],
    ];
    const canvas = document.createElement('canvas');
    canvas.width = size;
    canvas.height = size;
    const context = canvas.getContext('2d');
    context.fillStyle = '#080808';
    context.fillRect(0, 0, size, size);
    for (let m = -3; m <= 3; m += 1) {
      for (let n = -3; n <= 3; n += 1) {
        const x = centre[0] + m * basis[0][0] + n * basis[1][0];
        const y = centre[1] + m * basis[0][1] + n * basis[1][1];
        if (x < 0 || x >= size || y < 0 || y >= size) continue;
        const radius = m === 0 && n === 0 ? 16 : 10;
        const gradient = context.createRadialGradient(x, y, 0, x, y, radius);
        gradient.addColorStop(0, 'rgba(255,255,255,1)');
        gradient.addColorStop(1, 'rgba(255,255,255,0)');
        context.fillStyle = gradient;
        context.beginPath();
        context.arc(x, y, radius, 0, 2 * Math.PI);
        context.fill();
      }
    }
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));
    const transfer = new DataTransfer();
    transfer.items.add(new File([blob], 'plate.png', { type: 'image/png' }));
    const input = document.querySelector('input[type=file]');
    input.files = transfer.files;
    input.dispatchEvent(new Event('change', { bubbles: true }));
    return { centre, spot: [centre[0] + basis[0][0], centre[1] + basis[0][1]] };
  });
  await expect(page.locator(`${PATTERN_SVG} image`)).toBeVisible();

  const toScreen = async (x, y) =>
    page.evaluate(
      ([px, py]) => {
        const svg = document.querySelector('svg[aria-label="Diffraction pattern"]');
        const box = svg.viewBox.baseVal;
        const rect = svg.getBoundingClientRect();
        const scale = Math.min(rect.width / box.width, rect.height / box.height);
        return {
          x: rect.left + (rect.width - box.width * scale) / 2 + (px - box.x) * scale,
          y: rect.top + (rect.height - box.height * scale) / 2 + (py - box.y) * scale,
        };
      },
      [x, y],
    );

  // Deliberately four pixels off the spot, the way a click actually lands.
  const aimed = await toScreen(truth.spot[0] + 4, truth.spot[1] - 4);
  await page.mouse.click(aimed.x, aimed.y);
  await expect(page.locator('.picks__row')).toHaveCount(1);

  const [beam] = await pickedCoordinates(page);
  // One pass of centre-of-mass lands back near the click, because the window is
  // centred on the click rather than on the spot; the iteration is what makes
  // this assertion pass.
  expect(Math.hypot(beam[0] - truth.spot[0], beam[1] - truth.spot[1])).toBeLessThan(1.5);

  expect(browserErrors).toEqual([]);
});

/*
 * A pattern opened from disk is shown, whatever the frame was doing before.
 *
 * The camera is preserved across a redraw so that picking while zoomed in is
 * possible at all. Preserving it across an *open* is a different thing, and it
 * hid the file: at 448% on a 1024 px plate, a freshly opened 400 px micrograph
 * arrived as an 89 px crop of itself. The assertion is that opening refits.
 */
test('an opened micrograph is fitted rather than inheriting the last view', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await openPlate(page);

  await patternButton(page, 'Zoom in').click();
  await patternButton(page, 'Zoom in').click();
  await expect(patternControl(page, '.plot__zoom')).not.toHaveText('100%');

  const size = await page.evaluate(async () => {
    const side = 400;
    const canvas = document.createElement('canvas');
    canvas.width = side;
    canvas.height = side;
    const context = canvas.getContext('2d');
    context.fillStyle = '#0a0a0a';
    context.fillRect(0, 0, side, side);
    context.fillStyle = '#ffffff';
    context.beginPath();
    context.arc(side / 2, side / 2, 12, 0, 2 * Math.PI);
    context.fill();
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));
    const transfer = new DataTransfer();
    transfer.items.add(new File([blob], 'opened-plate.png', { type: 'image/png' }));
    const input = document.querySelector('input[type=file]');
    input.files = transfer.files;
    input.dispatchEvent(new Event('change', { bubbles: true }));
    return side;
  });

  await expect(page.locator(`${PATTERN_SVG} image`)).toBeVisible();
  await expect(patternControl(page, '.plot__zoom')).toHaveText('100%');
  // The whole micrograph, not a crop of it: the viewBox is the image itself.
  await expect
    .poll(async () =>
      page.locator(PATTERN_SVG).evaluate((node) => {
        const box = node.viewBox.baseVal;
        return [box.x, box.y, box.width, box.height].join(' ');
      }),
    )
    .toBe(`0 0 ${size} ${size}`);

  // And a redraw of that same pattern still keeps whatever view it is given,
  // because picking a spot precisely means picking it zoomed in.
  await patternButton(page, 'Zoom in').click();
  const zoomed = await patternControl(page, '.plot__zoom').textContent();
  // The element's centre, which is inside the image at any letterboxing: a
  // click in the margin beside a non-square drawing is refused as outside it.
  await page.locator(PATTERN_SVG).click();
  await expect(page.locator('.picks__row')).toHaveCount(1);
  await expect(patternControl(page, '.plot__zoom')).toHaveText(zoomed);

  expect(browserErrors).toEqual([]);
});

/*
 * The simulator: the forward pattern, its stated orientation, and its bands.
 *
 * Three claims, each of which would be invisible in a screenshot. The plate is
 * drawn with the shared drawing, so it looks like the solver's practice plates.
 * The orientation is *stated* beside it rather than implied — and when the
 * orientation asked for is not a zone axis, the deviation is on screen, because
 * a pattern drawn five degrees off [011] is a picture of [011]. And the Kikuchi
 * bands come from the same orientation the spots did, so the band for a plane
 * is as wide as its own spot is far from the beam, which is the relation the
 * overlay exists to teach.
 */
test('the SAED simulator states the orientation it drew and can band it', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'SAED Simulator');

  const drawing = page.locator('#stage svg[aria-label="Simulated diffraction pattern"]');
  await expect(drawing).toBeVisible({ timeout: 20_000 });

  // The first example: zirconium down the basal axis, exactly on the zone.
  const readout = page.locator('#stage .plot__readout');
  await expect(readout).toContainText('Orientation on the beam');
  await expect(readout).toContainText('[0001]');
  await expect(readout).not.toContainText('Off that axis by');
  await expect(page.locator('#stage .plot__status')).toContainText('Zirconium');

  // Hexagonal input uses three boxes, while literature-facing output uses four-index
  // Miller-Bravais notation. The panel must state that conversion rather than making the
  // equivalent indices look like a different zone axis.
  const zoneBoxes = page.locator('#rail-body .indices[aria-label*="Zone axis [uvw]"] input');
  await zoneBoxes.nth(0).fill('2');
  await zoneBoxes.nth(1).fill('-1');
  await zoneBoxes.nth(2).fill('0');
  await page.getByRole('button', { name: 'Simulate the pattern' }).click();
  await expect(readout).toContainText('Zone axis [uvtw] (Miller-Bravais)');
  await expect(readout).toContainText('[5 -4 -1 0]');
  await expect(readout).toContainText('Entered [uvw]');
  await expect(readout).toContainText('[2 -1 0]');
  await expect(readout).toContainText('same crystal direction');

  // Bands on request, fetched for the orientation the pattern was drawn from.
  const spotsBefore = await drawing.locator('circle').count();
  await page.locator('#stage').getByRole('button', { name: 'Kikuchi', exact: true }).click();
  await expect(page.locator('#stage .plot__status')).toContainText('Kikuchi band(s)', {
    timeout: 30_000,
  });
  expect(await drawing.locator('polyline').count()).toBeGreaterThan(0);
  // The bands are an addition to the pattern, not a replacement for it.
  expect(await drawing.locator('circle').count()).toBe(spotsBefore);

  // An orientation that is not a zone axis says how far off it is.
  await page.locator('#rail-body summary').filter({ hasText: 'Try an example' }).click();
  await page
    .locator('#rail-body .example')
    .filter({ hasText: 'A measured orientation' })
    .click();
  await expect(readout).toContainText('Off that axis by', { timeout: 30_000 });
  await expect(readout).toContainText('[011]');
  const deviation = await readout.locator('tr', { hasText: 'Off that axis by' }).locator('td').innerText();
  // Thirty, fifty, zero in Bunge is five degrees from [011]: an angle from the
  // Euler convention, not from this program.
  expect(Number(deviation.replace('°', ''))).toBeCloseTo(5.0, 1);

  // And the cursor reports the radius from 000 and the |g| it corresponds to.
  const cursorText = await page.evaluate(() => {
    const svg = document.querySelector('svg[aria-label="Simulated diffraction pattern"]');
    const box = svg.getBoundingClientRect();
    svg.dispatchEvent(
      new PointerEvent('pointermove', {
        bubbles: true,
        clientX: box.left + box.width * 0.72,
        clientY: box.top + box.height * 0.5,
      }),
    );
    return svg.closest('.plot').querySelector('.plot__cursor').textContent;
  });
  expect(cursorText).toContain('px from 000');
  expect(cursorText).toContain('|g|');

  expect(browserErrors).toEqual([]);
});

/*
 * The ECCI stage console: the controls have to actually drive the pictures.
 *
 * The unit tests pin the geometry the console draws. What they cannot see is
 * whether the panel is wired to it, and that is exactly where this panel was
 * broken: the live re-simulation forwarded a parameter the operation rejects,
 * so every control move returned 400 and was swallowed, and the panel's own
 * examples never loaded because its id did not match the one its operations are
 * registered under. Both failures are invisible to a screenshot and to Python.
 *
 * So this asserts the wiring end to end — the panel populates itself, a control
 * move changes what is drawn, and the solved move reaches the two-beam
 * condition — plus the layout complaint that prompted the console: the two
 * views must fill the stage rather than sitting at their minimum height with
 * the rest of a tall window empty below them.
 */
test('the ECCI console drives both views and fills the stage', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'ECCI workflow');

  // It populates itself from its own example, without anyone pressing Solve.
  const deviation = page.locator('.ecci-console__deviation');
  await expect(deviation).toContainText('off the beam', { timeout: 30_000 });
  // Attached rather than visible: they live in a collapsed disclosure, and what
  // matters is that the panel found its own examples at all — it did not, while
  // its id disagreed with the one they are registered under.
  await expect(page.locator('#rail-body .example').first()).toBeAttached();

  // The stage is not mostly empty: the two views take the height that is there.
  const filled = await page.evaluate(() => {
    const stage = document.getElementById('stage');
    const views = stage.querySelector('.ecci__views');
    return views.getBoundingClientRect().height / stage.getBoundingClientRect().height;
  });
  expect(filled).toBeGreaterThan(0.35);

  // Both diagrams are drawn, and the tracker carries a guide arrow per control.
  const tracker = page.locator('.ecci-console__svg').nth(1);
  await expect(tracker.locator('polygon')).toHaveCount(2);
  // Counted rather than checked for visibility: Playwright's visibility test
  // does not apply cleanly to individual SVG shapes, and what is being asserted
  // is that the schematic was drawn at all.
  expect(
    await page.locator('.ecci-console__svg').first().locator('line').count(),
  ).toBeGreaterThan(3);

  // Moving a control re-simulates: the deviation changes, and so does the
  // on-axis view's own reading of where the beam is.
  const before = await deviation.textContent();
  const onAxisStatus = page.locator('.ecci__views .plot__status').nth(1);
  const statusBefore = await onAxisStatus.textContent();
  await page.locator('.ecci-control__box').first().fill('30');
  await expect(deviation).not.toHaveText(before, { timeout: 30_000 });
  await expect(onAxisStatus).not.toHaveText(statusBefore);
  // A silent failure is the bug this panel had; the readout must never be one.
  await expect(deviation).not.toContainText('Could not re-simulate');

  // And the solved move reaches the condition it was solved for.
  await page.getByRole('button', { name: 'Solve the ECCI tilt' }).click();
  await page.getByRole('button', { name: 'Go to solved tilt/rotation' }).click();
  await expect(deviation).toContainText('on the beam', { timeout: 30_000 });
  await expect(tracker.locator('text', { hasText: 'on axis' })).toHaveCount(1);
  await expect(page.locator('.ecci-console__bar-fill')).toHaveAttribute('style', /width:\s*0%/);

  // The stage state has one home. The rail must not also offer boxes for it.
  const stageGroupHidden = await page.evaluate(() => {
    const group = Array.from(document.querySelectorAll('#rail-body details')).find(
      (node) => node.querySelector('summary')?.textContent.trim() === 'Stage (current)',
    );
    return group ? group.hidden : null;
  });
  expect(stageGroupHidden).toBe(true);

  expect(browserErrors).toEqual([]);
});

/*
 * Double diffraction, switched on in the panel a user switches it on in.
 *
 * The unit tests already pin the crystallography — which reflections the rule
 * reaches, and that a centring absence is never among them. What they cannot
 * check is the thing the toggle exists for: that a user who turns it on can
 * *see* which spots are not lattice reflections. So this asserts the visual
 * distinction and the explanation beside it, on silicon down [011], where the
 * forbidden {200} is the textbook case.
 */
test('the SAED simulator can show double diffraction and marks what it added', async ({
  page,
}) => {
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'SAED Simulator');

  const drawing = page.locator('#stage svg[aria-label="Simulated diffraction pattern"]');
  await expect(drawing).toBeVisible({ timeout: 20_000 });

  await page.locator('#rail-body select').first().selectOption('si_diamond');
  const zoneBoxes = page.locator('#rail-body .indices[aria-label*="Zone axis [uvw]"] input');
  await zoneBoxes.nth(0).fill('0');
  await zoneBoxes.nth(1).fill('1');
  await zoneBoxes.nth(2).fill('-1');
  await page.getByRole('button', { name: 'Simulate the pattern' }).click();

  // Off by default: nothing is ringed, and the plate carries no key.
  await expect(drawing.locator('circle[stroke-dasharray]')).toHaveCount(0);
  const kinematicSpots = await drawing.locator('circle').count();

  await page.locator('#rail-body .checkbox').filter({ hasText: 'Include double diffraction' })
    .locator('input[type="checkbox"]')
    .check();
  await page.getByRole('button', { name: 'Simulate the pattern' }).click();

  // On: the added reflections are ringed, and the plate says what the ring means
  // so a reader is never left to invent a reason for the difference.
  await expect(drawing.locator('circle[stroke-dasharray]').first()).toBeVisible({
    timeout: 20_000,
  });
  expect(await drawing.locator('circle').count()).toBeGreaterThan(kinematicSpots);
  await expect(drawing.locator('text', { hasText: 'do not index' })).toHaveCount(1);

  // And the table names the two reflections that produced each one, so the spot
  // on the plate and the row under it tell the same story.
  const origins = await page.evaluate(() => {
    const head = Array.from(document.querySelectorAll('#stage table thead th'))
      .map((cell) => cell.textContent.trim());
    const column = head.indexOf('Origin');
    return Array.from(document.querySelectorAll('#stage table tbody tr'))
      .map((row) => row.children[column]?.textContent.trim())
      .filter((value) => value && value !== 'Kinematic');
  });
  expect(origins.length).toBeGreaterThan(0);
  expect(origins).toContain('(1 -1 -1) + (111)');

  expect(browserErrors).toEqual([]);
});

/*
 * The whole from-disk path, on a pattern whose answer is known.
 *
 * Everything else in this file starts from the gallery, where the plate arrives
 * as coordinates and is drawn as vectors. That never exercises what a user
 * actually does with their own data: choose a file, see it appear, set the
 * calibration for that exposure, click spots on pixels, and index. The tracked
 * fixture makes that testable — it is a simulated zirconium [0001] plate written
 * as a PNG, with a JSON sidecar carrying the answer, so the test can click where
 * the reflections are and require the zone axis back.
 */
test('a pattern file opened from disk is displayed, picked on, and indexed', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await openPlate(page);

  const truth = JSON.parse(readFileSync('fixtures/tem/zr_hcp_basal_saed.json', 'utf-8'));
  await page.setInputFiles('#rail-body input[type="file"]', 'fixtures/tem/zr_hcp_basal_saed.png');

  // It is on screen, whole, and it is the file that was opened.
  const drawn = page.locator(`${PATTERN_SVG} image`);
  await expect(drawn).toBeVisible();
  await expect(drawn).toHaveAttribute('width', String(truth.width_px));
  await expect(patternControl(page, '.plot__zoom')).toHaveText('100%');

  const toScreen = async (x, y) =>
    page.evaluate(
      ([px, py]) => {
        const svg = document.querySelector('svg[aria-label="Diffraction pattern"]');
        const box = svg.viewBox.baseVal;
        const rect = svg.getBoundingClientRect();
        const scale = Math.min(rect.width / box.width, rect.height / box.height);
        return {
          x: rect.left + (rect.width - box.width * scale) / 2 + (px - box.x) * scale,
          y: rect.top + (rect.height - box.height * scale) / 2 + (py - box.y) * scale,
        };
      },
      [x, y],
    );

  // The transmitted beam first, then three independent reflections — the picks
  // the sidecar names, which are the ones a user would choose for the same
  // reason: strong, and not collinear through the beam.
  const clicks = [truth.centre_px, ...truth.seed_spots.map((spot) => [spot.x, spot.y])];
  for (const [x, y] of clicks) {
    const point = await toScreen(x, y);
    await page.mouse.click(point.x, point.y);
  }
  await expect(page.locator('.picks__row')).toHaveCount(clicks.length);

  // The measurements are readable beside the picture rather than under it, and
  // the ratio of the two inner rings is the sqrt(3) of the hexagonal net.
  const readout = patternControl(page, '.plot__readout');
  await expect(readout).toContainText('Measured picks');

  // This exposure's phase and calibration, neither of which the practice plate's
  // are: the fields still hold the gallery's aluminium and its camera constant,
  // and indexing on those returns no solution at all — which is the honest
  // failure, and the reason the panel warns when a file is opened over a plate.
  // Three forms carry a phase picker — index, atlas, tilt — so this names the
  // one belonging to the step that indexes.
  const indexStep = page.locator('#rail-body details.step').filter({
    has: page.getByRole('button', { name: 'Index the pattern', exact: true }),
  });
  await indexStep.locator('[id^="ctl-phase-"]').selectOption('zr_hcp');
  await page
    .locator('[id^="ctl-camera_constant_mm_angstrom-"]')
    .fill(String(truth.camera_constant_mm_angstrom));
  await page.locator('[id^="ctl-pixel_size_mm-"]').fill(String(truth.pixel_size_mm));

  await page.getByRole('button', { name: 'Index the pattern', exact: true }).click();
  // Zirconium down [0001], which is what the file was built from — the answer
  // the sidecar states, reached by opening a picture and clicking on it.
  await expect(page.locator('#stage')).toContainText('Zirconium (hcp, alpha) down [0001]', {
    timeout: 30_000,
  });
  await expect(page.locator('#stage')).toContainText('3 of 3 picked spots were indexed');

  expect(browserErrors).toEqual([]);
});

/*
 * Measured pole figures, in tabs, on one scale.
 *
 * The reason to measure more than one pole figure is to compare them, and two
 * figures on two scales cannot be compared. So the assertions are that both
 * files arrive, that each gets a tab, that the tab switches the drawing, and
 * that the contour levels typed into the form are the ones the figure reports.
 */
test('XRDML pole figures open into tabs on one shared scale', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'Texture');

  const text = readFileSync('fixtures/xrdml/synthetic_random_standard.xrdml', 'utf-8');
  await page.locator('#rail-body select[aria-label="View"]').selectOption({
    label: 'Measured pole figures',
  });
  await expect(page.locator('#stage')).toContainText('Open one or more XRDML');

  await page.setInputFiles('#texture-files input[type="file"]', [
    { name: 'ni-111.xrdml', mimeType: 'application/xml', buffer: Buffer.from(text, 'utf-8') },
    { name: 'ni-200.xrdml', mimeType: 'application/xml', buffer: Buffer.from(text, 'utf-8') },
  ]);
  await expect(page.locator('#rail-body')).toContainText('2 file(s) open');

  // Two planes, one per file, then redraw. Each index goes in its own box.
  const poles = page.locator('.indices--multi').filter({ has: page.locator('[id^="ctl-poles-"]') });
  await fillIndices(poles, [
    [1, 1, 1],
    [2, 0, 0],
  ]);
  await page.locator('[id^="ctl-contour_levels-"]').fill('0.8, 1, 1.2, 1.4');
  await page.getByRole('button', { name: 'Build texture', exact: true }).click();

  const tabs = page.locator('.figure-tab');
  await expect(tabs).toHaveCount(2, { timeout: 30_000 });
  await expect(tabs.nth(0)).toHaveText('{111}');
  await expect(tabs.nth(1)).toHaveText('{200}');
  await expect(tabs.nth(0)).toHaveAttribute('aria-selected', 'true');

  const status = page.locator('#stage .plot__status').first();
  await expect(status).toContainText('{111} from ni-111.xrdml');
  await expect(status).toContainText('one scale across every figure');
  await expect(status).toContainText('contours at 0.80, 1.00, 1.20, 1.40');

  await tabs.nth(1).click();
  await expect(status).toContainText('{200} from ni-200.xrdml');
  // The shared scale is the point: the second figure reports the same range.
  await expect(tabs.nth(1)).toHaveAttribute('aria-selected', 'true');

  // The reconstructed ODF is a further tab, after the figures it came from.
  await page.locator('[id^="ctl-reconstruct_odf-"]').check();
  await page.getByRole('button', { name: 'Build texture', exact: true }).click();
  await expect(tabs).toHaveCount(3, { timeout: 60_000 });
  await expect(tabs.nth(2)).toHaveText('ODF');
  await tabs.nth(2).click();
  await expect(status).toContainText('ODF from 2 measured figure(s)');
  // The inversion is ill-posed, and the figure has to say so where it is read.
  await expect(status).toContainText('residual');
  await expect(status).toContainText('ill-posed');

  expect(browserErrors).toEqual([]);
});

/*
 * The comparison plate: every measured figure at once, on one scale, labelled.
 *
 * Tabs make a reader hold one figure in their head while looking at another,
 * which is not a comparison. The plate draws all of them together at the shared
 * levels with the sample identifier on each disc. The assertions are that the
 * layout control produces one drawing holding every figure, that each panel
 * carries its own identifier, and that the tabs collapse because there is
 * nothing left to switch between.
 */
test('measured pole figures can be drawn as one labelled comparison plate', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'Texture');

  const text = readFileSync('fixtures/xrdml/synthetic_random_standard.xrdml', 'utf-8');
  await page.locator('#rail-body select[aria-label="View"]').selectOption({
    label: 'Measured pole figures',
  });
  await page.setInputFiles('#texture-files input[type="file"]', [
    { name: 'sample-A.xrdml', mimeType: 'application/xml', buffer: Buffer.from(text, 'utf-8') },
    { name: 'sample-B.xrdml', mimeType: 'application/xml', buffer: Buffer.from(text, 'utf-8') },
    { name: 'sample-C.xrdml', mimeType: 'application/xml', buffer: Buffer.from(text, 'utf-8') },
  ]);
  await expect(page.locator('#rail-body')).toContainText('3 file(s) open');
  const poles = page.locator('.indices--multi').filter({ has: page.locator('[id^="ctl-poles-"]') });
  await fillIndices(poles, [
    [1, 1, 1],
    [2, 0, 0],
    [2, 2, 0],
  ]);
  await page.getByRole('button', { name: 'Build texture', exact: true }).click();
  await expect(page.locator('.figure-tab')).toHaveCount(3, { timeout: 30_000 });

  // Switch the layout. The plate is one drawing holding every figure, so the
  // assertion is on the drawing rather than on the status line.
  await page.getByText('Contour properties', { exact: true }).click();
  await page.getByLabel('Measured layout').selectOption('plate');
  const plate = page.locator('#stage svg[data-plate-panels]');
  await expect(plate).toHaveAttribute('data-plate-panels', '3', { timeout: 30_000 });

  const panels = page.locator('#stage [data-plate-panel]');
  await expect(panels).toHaveCount(3);
  // Each disc names its own sample, so a panel can be attributed without
  // counting rows against a caption.
  await expect(plate).toContainText('{111}');
  await expect(plate).toContainText('{220}');

  const status = page.locator('#stage .plot__status').first();
  await expect(status).toContainText('3 figures on one plate');
  await expect(status).toContainText('one scale');

  // With every figure on screen there is nothing left to switch between.
  await expect(page.locator('.figure-tab')).toHaveCount(0);

  // And back: the layout is a presentation choice, not a different result.
  await page.getByLabel('Measured layout').selectOption('tabs');
  await expect(page.locator('.figure-tab')).toHaveCount(3);
  await expect(page.locator('#stage svg[data-plate-panels]')).toHaveCount(0);

  expect(browserErrors).toEqual([]);
});

/*
 * The measured texture: the inputs once, every reading in tabs.
 *
 * The defect this panel removes is having to restate the files, the crystal and
 * the sample symmetry for every view. So the assertions are that one analysis
 * fills all three tabs, that choosing other ODF sections redraws without the
 * rail being touched, and that files opened here are the files the Kearns panel
 * sees.
 */
test('measured texture: one set of inputs, every reading in tabs', async ({ page }) => {
  // Four inversions in one test - the demonstration figures, the LaboTeX
  // section set, the phi-1 sections and the opened XRDML files - each of
  // which the assertions below already allow sixty seconds for. Without a
  // matching test budget the default thirty seconds ends the test while the
  // last of them is still being awaited.
  test.setTimeout(300_000);
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'Measured texture');

  const plate = page.locator('#stage svg[data-plate-rows]');
  await expect(plate).toHaveAttribute('data-plate-rows', '3', { timeout: 60_000 });
  // Orthorhombic symmetry adds the symmetrized column to measured, recalculated
  // and difference.
  await expect(plate).toHaveAttribute('data-plate-columns', '4');
  const status = page.locator('#stage .plot__status').first();
  await expect(status).toContainText('to the inverted figures');

  await page.locator('#stage [data-tab="odf"]').click();
  const sections = page.locator('#stage svg[data-odf-sections]');
  await expect(sections).toHaveAttribute('data-odf-sections', '3');
  await page.locator('#stage select[aria-label="Which sections"]').selectOption('labotex');
  await expect(sections).toHaveAttribute('data-odf-sections', '19', { timeout: 60_000 });
  await page.locator('#stage select[aria-label="Section kind"]').selectOption('phi1');
  await expect(sections).toHaveAttribute('data-section-kind', 'phi1', { timeout: 60_000 });

  await page.locator('#stage [data-tab="fractions"]').click();
  await expect(page.locator('#stage svg[data-fraction-rows]')).toHaveAttribute(
    'data-fraction-rows',
    '7',
  );

  // Opened files replace the demonstration, and are the Kearns panel's files too.
  const text = readFileSync('fixtures/xrdml/synthetic_random_standard.xrdml', 'utf-8');
  await page.locator('#stage [data-tab="figures"]').click();
  await page.setInputFiles('#texture-analysis-files input[type="file"]', [
    { name: 'ni-111.xrdml', mimeType: 'application/xml', buffer: Buffer.from(text, 'utf-8') },
    { name: 'ni-200.xrdml', mimeType: 'application/xml', buffer: Buffer.from(text, 'utf-8') },
    { name: 'ni-220.xrdml', mimeType: 'application/xml', buffer: Buffer.from(text, 'utf-8') },
  ]);
  await expect(page.locator('#rail-body')).toContainText('3 file(s) open');
  await expect(page.locator('#stage p.summary').first()).toContainText('3 XRDML file(s)', {
    timeout: 60_000,
  });

  await openPanel(page, 'Kearns parameter');
  await page.locator('#rail-body select[aria-label="Route"]').selectOption('kearns.from_pole_figure');
  await expect(page.locator('#kearns-files')).toContainText('3 file(s) open');

  expect(browserErrors).toEqual([]);
});

/*
 * Opening a real EBSD scan.
 *
 * The panel's practice datasets are constructions with known answers, which is
 * what makes them checkable; the point of this path is that a *file* reaches
 * exactly the same analysis. The scan below is four points, three of one
 * orientation and one 60 degrees away, so the answer — two grains — is worked
 * out by hand rather than read off the program.
 */
test('an EBSD scan file is opened and analysed like a practice map', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await workspaceTab(page, 'EBSD').click();
  await expect(page.locator('#stage svg')).toBeVisible({ timeout: 30_000 });

  const scan = [
    '# Phase 1',
    '# MaterialName  \tNickel',
    '# Symmetry              43',
    '# LatticeConstants      3.520 3.520 3.520  90.000  90.000  90.000',
    '# GRID: SqrGrid',
    '# XSTEP: 1.000000',
    '# YSTEP: 1.000000',
    '# NCOLS_ODD: 2',
    '# NCOLS_EVEN: 2',
    '# NROWS: 2',
    '#',
    '   0.00000   0.00000   0.00000      0.00000      0.00000  60.0  0.950  0  1  0.500',
    '   0.00000   0.00000   0.00000      1.00000      0.00000  55.0  0.900  0  1  0.600',
    '   0.00000   0.00000   0.00000      0.00000      1.00000  50.0  0.850  0  1  0.700',
    '   1.04720   0.00000   0.00000      1.00000      1.00000  45.0  0.800  0  1  0.800',
    '',
  ].join('\n');

  await page.setInputFiles('#rail-body input[type="file"]', {
    name: 'bicrystal.ang',
    mimeType: 'text/plain',
    buffer: Buffer.from(scan, 'utf-8'),
  });

  await expect(page.locator('#rail-body')).toContainText('bicrystal.ang');
  // The figure is of the file, and the analysis is the real one.
  await expect(page.locator('#stage')).toContainText('bicrystal.ang', { timeout: 30_000 });
  await expect(page.locator('#stage')).toContainText('2 grains');
  // And it refuses to claim the guarantee a constructed dataset carries.
  await expect(page.locator('#stage')).toContainText('measurement, not a construction');

  // Closing it goes back to the practice dataset rather than to an empty stage.
  await page.getByRole('button', { name: 'Close the scan', exact: true }).click();
  await expect(page.locator('#stage')).not.toContainText('bicrystal.ang', { timeout: 30_000 });

  expect(browserErrors).toEqual([]);
});

test('multiphase EBSD boundaries use the phase angle and inclusive cutoff', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await workspaceTab(page, 'EBSD').click();
  await expect(page.locator('#stage svg')).toBeVisible({ timeout: 30_000 });
  await page.setInputFiles('#rail-body input[type="file"]', 'fixtures/ebsd/synthetic_phase_boundary.ctf');
  const stage = page.locator('#stage');
  await expect(stage).toContainText('synthetic_phase_boundary.ctf', { timeout: 30_000 });
  await expect(stage.locator('svg line[stroke="#e03131"]')).toHaveCount(1);
  await expect(stage.locator('svg line[stroke="#111111"]')).toHaveCount(3);
  expect(browserErrors).toEqual([]);
});

for (const [variant, masked, multiphase] of [
  ['complete', false, false],
  ['masked', true, false],
  ['masked-multiphase', true, true],
]) {
  test(`the workbench exports an ANG map with ${variant} staggered rows`, async ({ page }) => {
    const browserErrors = await openWorkbench(page);
    await openPanel(page, 'IPF map');

    const lines = readFileSync('fixtures/ebsd/synthetic_hex_grid.ang', 'utf8').trim().split('\n');
    const header = lines.filter((line) => line.startsWith('#'));
    if (multiphase) header.push('# Phase 2', '# MaterialName: Zirconium', '# Symmetry: 62');
    const rows = lines.filter((line) => !line.startsWith('#')).map((line, index) => {
      const columns = line.trim().split(/\s+/);
      columns[3] = String(Number(columns[3]) + 10);
      columns[4] = String(Number(columns[4]) - 2);
      if (multiphase) columns[7] = index === 7 ? '2' : '1';
      if (masked) {
        if (index === 3) columns[6] = '-1';
        if (index === 4) columns[6] = '-2';
      }
      return columns.join(' ');
    });
    const name = `${variant}-hex.ang`;
    await page.setInputFiles('#rail-body input[type="file"]', {
      name, mimeType: 'text/plain', buffer: Buffer.from([...header, ...rows].join('\n')),
    });
    await expect(page.locator('#stage .result-head')).toContainText(name, {
      timeout: STAGE_TIMEOUT_MS,
    });
    const frame = page.locator('#stage .plot').first();
    await expect(frame).toContainText(`${masked ? 6 : 8} measured points`);
    const image = frame.locator('svg image').first();
    const map = image.locator('..');
    const width = Number(await image.getAttribute('width'));
    const height = Number(await image.getAttribute('height'));
    expect(width / height).toBeCloseTo(2.5 / (3 * Math.sqrt(3) / 2));
    expect(Number(await map.locator('line').first().getAttribute('x1')) / width).toBeCloseTo(0.3);

    const [download] = await Promise.all([
      page.waitForEvent('download'),
      page.locator('#stage .result-head__exports')
        .getByRole('button', { name: 'JSON', exact: true }).click(),
    ]);
    const { data } = JSON.parse(readFileSync(await download.path(), 'utf8'));
    expect(data.point_count).toBe(masked ? 6 : 8);
    expect(data.grain_count).toBe(multiphase ? 5 : masked ? 4 : 2);
    expect(data.boundaries).toHaveLength(masked ? 2 : 4);
    expect(data.crystal_map.grid_kind).toBe('hexagonal');
    expect(data.crystal_map.row_lengths).toEqual(masked ? null : [3, 2, 3]);
    expect(data.crystal_map.coordinates[0]).toEqual([10, -2]);
    expect(data.crystal_map.coordinates).toHaveLength(data.point_count);
    expect(data.crystal_map.phase_entries.map((phase) => phase.name))
      .toEqual(multiphase ? ['Nickel', 'Zirconium'] : ['Nickel']);
    expect(data.crystal_map.phase_ids)
      .toEqual(multiphase ? [1, 1, 1, 1, 1, 2] : Array(data.point_count).fill(1));
    const source = data.crystal_map.provenance;
    expect(source.source_identifier).toBe(name);
    expect(source.source_path).toBeNull();
    expect(source.metadata.dropped_unindexed_points).toBe(masked ? '2' : '0');
    expect(source.metadata.dropped_skipped_points).toBe(masked ? '1' : '0');
    const labels = Buffer.from(data.grain_ids.data, 'base64');
    const middleRow = Array.from({ length: 5 }, (_, col) => labels.readInt32LE((5 + col) * 4));
    expect(middleRow.map((id) => id >= 0)).toEqual(
      masked ? [false, false, false, false, false] : [false, true, false, true, false],
    );
    const figure = await saveFromMenu(page, frame, /map, 5 × 3 px, includes empty cells/);
    expect(pngSize(figure.bytes)).toEqual({ width: 5, height: 3 });
    expect(browserErrors).toEqual([]);
  });
}

/*
 * Opening an HDF5 scan.
 *
 * An EDAX OIM scan is `.oh5` or `.h5` — one HDF5 container under two
 * extensions — so it cannot ride the request as text the way a `.ang` does; the
 * browser base64-encodes it into the same field instead. Building a real HDF5
 * file here would mean committing a binary blob nobody can review, so what is
 * checked is the part that is this file's to check: that the bytes survive the
 * trip. A file that is *not* HDF5, sent under an `.oh5` name, must come back
 * with the reader's own complaint about its contents — which it can only do if
 * the bytes were encoded, decoded, written to a temporary file and handed to
 * `read_oh5`. Silence, or a complaint about the extension, would mean the
 * transport broke before the reader ever saw it.
 */
test('an HDF5 scan travels as bytes and is read as one', async ({ page }) => {
  await openWorkbench(page);
  await workspaceTab(page, 'EBSD').click();
  await expect(page.locator('#stage svg')).toBeVisible({ timeout: 30_000 });

  await page.setInputFiles('#rail-body input[type="file"]', {
    name: 'not-really.oh5',
    mimeType: 'application/x-hdf5',
    buffer: Buffer.from([0x00, 0x01, 0x02, 0xff, 0xfe, 0x89, 0x48, 0x44]),
  });

  await expect(page.locator('#rail-body')).toContainText('not-really.oh5', { timeout: 30_000 });
  await expect(page.locator('#rail-body')).toContainText('could not be read as a .oh5 scan', {
    timeout: 30_000,
  });
});

/*
 * Calibrating from the image itself.
 *
 * An image that arrives by email has a scale bar and no recorded camera length.
 * Drawing a line across a length that *is* known measures the one number the
 * camera equation uses. The test does the whole loop on a practice plate whose
 * answer is known: measure beam-to-(200), say what that reflection's |g| is,
 * index, and require the zone axis back. Anything less than the full loop would
 * check that a number reached a field, not that the number is right.
 */
test('a line of known length calibrates the pattern well enough to index it', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  const toScreen = await openPlate(page);

  await patternButton(page, 'Calibrate').click();
  // The beam and the (200) reflection of the aluminium plate. Aluminium's
  // a = 4.0495 A, so d(200) = 2.02475 A and |g| = 0.493886 1/A — a number from
  // the lattice parameter, not from this program.
  for (const [x, y] of [
    [512, 512],
    [452.48, 709.3],
  ]) {
    const point = await toScreen(x, y);
    await page.mouse.click(point.x, point.y);
  }
  const strip = page.locator('.calibrate');
  await expect(strip).toContainText('px');
  await strip.locator('input').fill(String(1 / 2.02475));
  await strip.locator('select').selectOption('inv_angstrom');
  await strip.getByRole('button', { name: 'Use this scale', exact: true }).click();

  // The measured scale, in the units the form now works in.
  await expect(page.locator('#stage .plot__status').first()).toContainText('1 px =');
  const units = page.locator('#rail-body select').filter({ hasText: 'measured scale' });
  await expect(units).toHaveValue('px_scale');
  const scale = Number(
    await page.locator('[id^="ctl-reciprocal_per_px_angstrom-"]').inputValue(),
  );
  // The plate was built at 0.024 mm per pixel and a camera constant of
  // 10.0317 mm.A, so the true scale is 0.0023924 1/A per pixel. Measuring one
  // reflection recovers it to better than a percent.
  expect(Math.abs(scale - 0.0023924) / 0.0023924).toBeLessThan(0.01);

  // And it is a calibration, not a display setting: the pattern indexes on it.
  await page.getByRole('button', { name: 'Auto-pick', exact: true }).click();
  await page.getByRole('button', { name: 'Index the pattern', exact: true }).click();
  await expect(page.locator('#stage')).toContainText('[001]', { timeout: 30_000 });

  expect(browserErrors).toEqual([]);
});

/*
 * The stereogram beside the pattern.
 *
 * Two things are worth pinning. That it is *beside* the pattern rather than
 * under it — the geometry that recovered half a laptop window. And that the
 * cursor readout is right: the panel inlines the stage closed form so it can
 * answer while the pointer moves, and an inlined formula that drifts from the
 * server's is exactly the kind of defect nobody notices, because it stays
 * plausible. So the readout is compared against the server's own numbers at the
 * poles the server placed.
 */
test('the stereogram sits beside the pattern and reads out the tilt under the cursor', async ({
  page,
}) => {
  await page.setViewportSize({ width: 1600, height: 900 });
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'TEM Solver');

  const stereogram = page.locator('#stage svg[aria-label="Stereogram"]');
  await expect(stereogram).toBeVisible({ timeout: 20_000 });

  // Side by side, each taking about half the stage, not stacked.
  const geometry = await page.evaluate(() => {
    const figures = [...document.querySelectorAll('.tem-stage > .plot')];
    return figures.map((figure) => {
      const rect = figure.getBoundingClientRect();
      return { x: rect.x, y: rect.y, width: rect.width };
    });
  });
  expect(geometry).toHaveLength(2);
  expect(geometry[1].x).toBeGreaterThan(geometry[0].x + geometry[0].width - 2);
  expect(Math.abs(geometry[0].y - geometry[1].y)).toBeLessThan(2);

  // The poles the server placed, straight from the service.
  const axes = await page.evaluate(async () => {
    const response = await fetch('/api/call', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        operation: 'tem.stereogram',
        params: { phase: { builtin: 'al_fcc' }, zone_axis: [0, 0, 1] },
      }),
    });
    const body = await response.json();
    return body.result.data.axes;
  });
  const wanted = ['[001]', '[011]', '[111]', '[112]'];
  const poles = wanted.map((label) => {
    const found = axes.find((entry) => entry.label === label);
    expect(found, `the service placed no pole ${label}`).toBeTruthy();
    return found;
  });

  for (const pole of poles) {
    const readout = await page.evaluate((entry) => {
      const svg = document.querySelector('#stage svg[aria-label="Stereogram"]');
      const box = svg.viewBox.baseVal;
      const rect = svg.getBoundingClientRect();
      const scale = Math.min(rect.width / box.width, rect.height / box.height);
      const offsetX = (rect.width - box.width * scale) / 2;
      const offsetY = (rect.height - box.height * scale) / 2;
      svg.dispatchEvent(
        new PointerEvent('pointermove', {
          bubbles: true,
          clientX: rect.left + offsetX + (entry.x - box.x) * scale,
          // The drawing's y runs up; the SVG's runs down.
          clientY: rect.top + offsetY + (-entry.y - box.y) * scale,
        }),
      );
      return svg.closest('.plot').querySelector('.plot__cursor').textContent;
    }, pole);

    const numbers = [...readout.matchAll(/-?\d+\.\d+/g)].map(Number);
    expect(numbers.length, `readout without numbers: ${readout}`).toBeGreaterThanOrEqual(3);
    // Within a tenth of a degree, which is what the readout prints.
    expect(Math.abs(numbers[0] - pole.alpha_deg)).toBeLessThan(0.11);
    expect(Math.abs(numbers[1] - pole.beta_deg)).toBeLessThan(0.11);
    expect(Math.abs(numbers[2] - pole.angle_from_beam_deg)).toBeLessThan(0.11);
    expect(readout).toContain(pole.label);
  }

  expect(browserErrors).toEqual([]);
});

/*
 * The Kikuchi bands appear with the indexing, which is what supplies an
 * orientation to draw them from.
 *
 * Three things are worth pinning in a browser rather than in Python. The toggle
 * must not exist before the pattern is indexed, because before that there is no
 * orientation and a control that draws nothing reads as a broken one; it must
 * appear as soon as there is one, without waiting for an acceptance, since
 * every candidate carries its own. And the bands must go inside the clipped
 * group with everything else: a band centre line is generated from a lattice
 * plane and runs the whole width of the pattern, so an overlay appended to the
 * outer element would paint across the margins beside the picture.
 */
test('the indexed solution draws its Kikuchi bands inside the clip', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await openPlate(page);

  const kikuchi = patternButton(page, 'Kikuchi');
  await expect(kikuchi).toBeHidden();

  await page.getByRole('button', { name: 'Auto-pick', exact: true }).click();
  await expect(page.locator('.picks__row')).toHaveCount(7, { timeout: 20_000 });
  // Picks alone are not an orientation, so there is still nothing to draw.
  await expect(kikuchi).toBeHidden();

  await page.getByRole('button', { name: 'Index the pattern', exact: true }).click();

  // It arrives with the indexing, before any acceptance.
  await expect(kikuchi).toBeVisible({ timeout: 20_000 });
  await expect(kikuchi).toHaveAttribute('aria-pressed', 'false');
  await kikuchi.click();
  await expect(kikuchi).toHaveAttribute('aria-pressed', 'true');

  const drawn = await expect
    .poll(
      async () =>
        page.evaluate(() => {
          const svg = document.querySelector('svg[aria-label="Diffraction pattern"]');
          return svg.querySelectorAll('polyline').length;
        }),
      { timeout: 20_000 },
    )
    .toBeGreaterThan(0);
  void drawn;

  const geometry = await page.evaluate(() => {
    const svg = document.querySelector('svg[aria-label="Diffraction pattern"]');
    const labels = [...svg.querySelectorAll('text')].map((node) => node.textContent);
    const box = svg.viewBox.baseVal;
    let farthest = 0;
    for (const polyline of svg.querySelectorAll('polyline')) {
      for (const pair of polyline.getAttribute('points').split(' ')) {
        const [x, y] = pair.split(',').map(Number);
        farthest = Math.max(farthest, Math.abs(x - box.width / 2), Math.abs(y - box.height / 2));
      }
    }
    return {
      labels,
      farthest,
      halfWidth: box.width / 2,
      unclipped: [...svg.children]
        .filter((child) => child.tagName !== 'defs')
        .filter((child) => !child.getAttribute('clip-path'))
        .map((child) => child.tagName),
    };
  });

  // Nothing new escaped the clip, and the band edges really do run past the
  // frame — so the case cannot pass by the overlay quietly drawing nothing.
  expect(geometry.unclipped).toEqual([]);
  expect(geometry.farthest).toBeGreaterThan(geometry.halfWidth);
  // Bands are named as planes, and the route to the target names the band to
  // follow rather than a tilt nobody can dial without the holder calibration.
  expect(geometry.labels.some((label) => /^\(\d/.test(label ?? ''))).toBe(true);
  expect(geometry.labels.some((label) => /^follow \(.*\) toward \[/.test(label ?? ''))).toBe(true);

  /*
   * Every band's name runs along that band.
   *
   * On a zone-axis plate a dozen bands cross within a few tens of pixels, and a
   * horizontal caption beside a steeply running band belongs to whichever line
   * happens to be nearest the text. The pairing here is by drawing order rather
   * than by proximity — each band appends its centre line, then its edges, then
   * its name — so the assertion is about the band the label was drawn for, not
   * about the band that ended up closest to it.
   */
  const slopes = await page.evaluate(() => {
    const svg = document.querySelector('svg[aria-label="Diffraction pattern"]');
    const fold = (angle) => (angle > 90 ? angle - 180 : angle <= -90 ? angle + 180 : angle);
    const pairs = [];
    let line = null;
    for (const node of svg.querySelectorAll('line, text')) {
      if (node.tagName === 'line') {
        line = node;
        continue;
      }
      const transform = node.getAttribute('transform') ?? '';
      const match = /rotate\(([-\d.]+)/.exec(transform);
      if (!match || !line) continue;
      const dx = Number(line.getAttribute('x2')) - Number(line.getAttribute('x1'));
      const dy = Number(line.getAttribute('y2')) - Number(line.getAttribute('y1'));
      pairs.push({
        label: Number(match[1]),
        band: fold((Math.atan2(dy, dx) * 180) / Math.PI),
      });
    }
    return pairs;
  });

  expect(slopes.length).toBeGreaterThan(0);
  for (const { label, band } of slopes) expect(Math.abs(label - band)).toBeLessThan(0.6);
  // And the plate really does carry sloping bands, so the case cannot pass by
  // every band happening to be horizontal.
  expect(slopes.some(({ band }) => Math.abs(band) > 5)).toBe(true);

  // The status line says what the overlay is and what it is not.
  const status = await patternControl(page, '.plot__status').textContent();
  expect(status).toContain('000');
  expect(status).toMatch(/not modelled/);

  // Accepting a solution settles which orientation the bands come from; it
  // neither removes the toggle nor turns it off.
  await page
    .getByRole('button', { name: 'Accept this solution', exact: true })
    .click({ timeout: 20_000 });
  await expect(kikuchi).toBeVisible();
  await expect(kikuchi).toHaveAttribute('aria-pressed', 'true');
  await expect
    .poll(() =>
      page.evaluate(() => {
        const svg = document.querySelector('svg[aria-label="Diffraction pattern"]');
        return svg.querySelectorAll('polyline').length;
      }),
    )
    .toBeGreaterThan(0);

  // Turning it off takes the bands away rather than leaving them stale.
  await kikuchi.click();
  await expect
    .poll(() =>
      page.evaluate(() => {
        const svg = document.querySelector('svg[aria-label="Diffraction pattern"]');
        return svg.querySelectorAll('polyline').length;
      }),
    )
    .toBe(0);

  expect(browserErrors).toEqual([]);
});

/*
 * About is a legal surface as much as a courtesy one: the GPL asks an
 * interactive program to display its warranty disclaimer, and a user filing a
 * bug needs the build number. The assertion is therefore on the content, not
 * merely on the drawer opening.
 */
/*
 * The third figure in the dock: the crystal's own Kikuchi map.
 *
 * Unlike the two beside it, this one does *not* turn with the camera, and that
 * is the claim being tested. The pole figure and the inverse pole figure are the
 * same view of the same crystal as the structure; the map is the atlas — fixed
 * to the crystal, centred where the user says — and what moves across it is the
 * marker showing which direction the current view has on the beam. Both halves
 * of that are asserted, because a map that quietly rotated with the camera would
 * look plausible and mean something else entirely.
 */
test('the crystal viewer maps the Kikuchi bands about an axis the user chooses', async ({
  page,
}) => {
  const browserErrors = await openWorkbench(page);
  const map = page.locator('svg[aria-label="Kikuchi map of the crystal"]');
  await expect(map).toBeVisible({ timeout: 30_000 });
  // Bands are drawn as their two edges with the plane trace between them.
  await expect.poll(() => map.locator('polyline').count()).toBeGreaterThan(10);

  const status = page.locator('.orient__cell').filter({ hasText: 'Kikuchi map' }).locator('.field__hint');
  await expect(status).toContainText('zone axes within 60° of [001]');
  // Nickel down [001]: the axes a standard cubic projection carries.
  await expect(map).toContainText('[001]');
  await expect(map).toContainText('[011]');

  // Re-centring is the user's, and it re-computes rather than re-drawing.
  await page.locator('input.orient__axis').fill('1 1 1');
  await page.locator('input.orient__axis').press('Enter');
  await expect(status).toContainText('of [111]', { timeout: 30_000 });
  await expect(map).toContainText('[111]');

  // Something that is not a direction is refused in place, without a toast and
  // without taking the map away.
  await page.locator('input.orient__axis').fill('oops');
  await page.locator('input.orient__axis').press('Enter');
  await expect(status).toContainText('Three whole numbers');
  await expect(map.locator('polyline').first()).toBeVisible();

  expect(browserErrors).toEqual([]);
});

/*
 * The map is examined, not merely displayed.
 *
 * A Kikuchi band at 200 kV is a fraction of a degree wide on a map spanning
 * sixty, so a whole-hemisphere drawing shows the *network* and not the indices:
 * the names of the bands are unreadable at the size the figure occupies in a
 * dock. Magnifying it is therefore not a convenience, it is what makes the
 * figure an atlas — and the names have to be written along their own bands, for
 * the same reason they are on the plate.
 */
test('the crystal viewer magnifies its Kikuchi map and names the bands along them', async ({
  page,
}) => {
  const browserErrors = await openWorkbench(page);
  const map = page.locator('svg[aria-label="Kikuchi map of the crystal"]');
  await expect(map).toBeVisible({ timeout: 30_000 });
  await expect.poll(() => map.locator('polyline').count()).toBeGreaterThan(10);

  // A plane is named as a plane, and its name is turned to the slope of the
  // band it belongs to. Nickel down [001] has bands at every slope, so a
  // network whose labels were all upright would fail this.
  const bandAngles = () =>
    page.evaluate(() => {
      const svg = document.querySelector('svg[aria-label="Kikuchi map of the crystal"]');
      return [...svg.querySelectorAll('text')]
        .filter((node) => /^\(/.test(node.textContent ?? ''))
        .map((node) =>
          Number(/rotate\(([-\d.]+)/.exec(node.getAttribute('transform') ?? '')?.[1]),
        );
    });
  await expect.poll(async () => (await bandAngles()).length).toBeGreaterThan(0);
  const named = await bandAngles();
  expect(named.every((angle) => Number.isFinite(angle))).toBe(true);
  expect(named.some((angle) => Math.abs(angle) > 5)).toBe(true);

  const viewWindow = () =>
    map.evaluate((node) => {
      const box = node.viewBox.baseVal;
      return { width: box.width, x: box.x, y: box.y };
    });
  const fitted = await viewWindow();

  // The wheel magnifies about the pointer: the window narrows, and it does not
  // stay centred on the middle of the map when the pointer is not there.
  const figure = page.locator('.orient__canvas--zoomable');
  // Scrolled into view first: `boundingBox` reports page coordinates, and a
  // pointer aimed below the fold lands on nothing at all, so the wheel would be
  // delivered to the page instead of to the map.
  await figure.scrollIntoViewIfNeeded();
  const box = await figure.boundingBox();
  await page.mouse.move(box.x + box.width * 0.3, box.y + box.height * 0.35);
  for (let notch = 0; notch < 8; notch += 1) await page.mouse.wheel(0, -120);
  await expect.poll(async () => (await viewWindow()).width).toBeLessThan(fitted.width * 0.9);
  const zoomed = await viewWindow();
  expect(Math.hypot(zoomed.x - fitted.x, zoomed.y - fitted.y)).toBeGreaterThan(0);

  // Magnification buys room, and room buys names: no band loses its name for
  // being looked at more closely.
  expect((await bandAngles()).length).toBeGreaterThanOrEqual(named.length);

  // Double-click fits the whole map again, whatever state the view was left in.
  await figure.dblclick();
  await expect.poll(async () => (await viewWindow()).width).toBeCloseTo(fitted.width, 3);

  expect(browserErrors).toEqual([]);
});

/*
 * The pole figure's fly-by, and the Bunge angles of whatever is on screen.
 *
 * The inverse pole figure has had a trail since the dock was built; the pole
 * figure had none, so the one figure that shows *where the poles go* showed no
 * history of them going anywhere. And the angle fields follow the convention
 * picker, which means a reader who switched to Matthies had no Bunge triple in
 * front of them — the convention every EBSD file and every published orientation
 * is written in.
 */
test('the pole figure leaves a fly-by trail and the view states its Bunge angles', async ({
  page,
}) => {
  const browserErrors = await openWorkbench(page);
  const poleFigure = page.locator('svg[aria-label="Pole figure of the current view"]');
  await expect(poleFigure).toBeVisible({ timeout: 30_000 });

  // One moment is recorded as soon as the figure is drawn — the trail starts
  // where the crystal is — so what a fly-by adds is measured against that.
  const trailDots = poleFigure.locator('circle[r="1.5"]');
  const atRest = await trailDots.count();

  // Turn the crystal by dragging the structure, which is what a fly-by is.
  const scene = page.locator('#stage svg').first();
  const box = await scene.boundingBox();
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  for (let step = 1; step <= 12; step += 1) {
    await page.mouse.move(
      box.x + box.width / 2 + step * 8,
      box.y + box.height / 2 + step * 4,
      { steps: 2 },
    );
  }
  await page.mouse.up();

  // The poles left a trail behind them.
  await expect.poll(() => trailDots.count()).toBeGreaterThan(atRest);

  // And the readout states Bunge angles, whichever convention the picker holds.
  const orientationReadout = page.locator('.orient__readout');
  const readout = page.locator('.orient__bunge');
  await expect(orientationReadout).not.toHaveAttribute('aria-busy', 'true');
  await expect(readout).toContainText('Bunge (φ₁, Φ, φ₂)', { timeout: 30_000 });
  const inBunge = await readout.textContent();

  await page.locator('#rail-body select[aria-label="Euler-angle convention"]').selectOption('matthies');
  await expect(orientationReadout).not.toHaveAttribute('aria-busy', 'true');
  // The same orientation, so the same Bunge triple: switching how the angles are
  // *entered* must not change what the view is.
  await expect.poll(async () => readout.textContent()).toBe(inBunge);

  expect(browserErrors).toEqual([]);
});

/*
 * The EBSD workspace: six views of one scan, then two forward tools.
 *
 * The sub-tabs are not six panels with six copies of the same logic — the three
 * map tabs are one panel opened on three colourings — and they are not six
 * independent sessions either. The scan a user opens belongs to the workspace,
 * so opening a file on the summary and then going to the map must analyse *that
 * file*. Silently reverting to the practice dataset next to somebody's own data
 * is the worst answer available, and it is the one this asserts against.
 *
 * The last three tabs are the odd ones out by design: the Kikuchi simulator and
 * the ECCI workflow take no scan because they start from a phase and a stated
 * orientation rather than from a measured map, and OR from grains takes none
 * because the grains it compares routinely come from a map the session never
 * opened — a published table, a colleague's export, two scans of one specimen.
 */
test('the EBSD workspace shows six scan views and three scanless tools', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await workspaceTab(page, 'EBSD').click();

  const subtabs = page.locator('#subtabs').getByRole('tab');
  await expect(subtabs).toHaveText([
    'IPF map',
    'GROD',
    'KAM',
    'Scan summary',
    'Distributions',
    'Pole figures',
    'Kikuchi simulator',
    'ECCI workflow',
    'OR from grains',
    'FIB lamella',
  ]);

  // The three map tabs are the same panel opened on different colourings, and
  // each says which map it drew.
  for (const [name, title] of [
    ['GROD', 'GROD map'],
    ['KAM', 'KAM map'],
    ['IPF map', 'IPF-Z map'],
  ]) {
    await openPanel(page, name);
    await expect(page.locator('#stage')).toContainText(title, { timeout: 30_000 });
  }

  // The summary is a page of numbers, sectioned, with its headline figures out
  // in front and each of them stating what it depends on.
  await openPanel(page, 'Scan summary');
  await expect(page.locator('.summary-figure').first()).toBeVisible({ timeout: 30_000 });
  await expect(page.locator('.summary-section .card__title')).toHaveText([
    'Acquisition',
    'Indexing quality',
    'Phases',
    'Microstructure',
  ]);
  await expect(page.locator('.summary-headline')).toContainText('threshold');

  // The distribution is a histogram with its statistics under it.
  await openPanel(page, 'Distributions');
  const bars = page.locator('#stage svg rect');
  await expect.poll(() => bars.count(), { timeout: 30_000 }).toBeGreaterThan(5);
  await expect(page.locator('#stage .plot__status')).toContainText('median');

  // The discrete figure is the measurement rather than a contour of it, and
  // says so along with how much of the scan it drew.
  await openPanel(page, 'Pole figures');
  await expect(page.locator('#stage .plot__status')).toContainText('not a density estimate', {
    timeout: 30_000,
  });

  expect(browserErrors).toEqual([]);
});

/**
 * FIB lamella planning: the answer, its figures, and the page for the FIB.
 *
 * The view opens on its first example, so the headline must name a grain, a
 * residual tilt with its uncertainty, and the FIB rotation with its calibration
 * status; the six figures of the specification must be on the page; and the
 * work order must download as a self-contained page that carries the
 * UNCALIBRATED caveat. The second example (a harder target) must replace the
 * answer rather than append to it, which is checked by polling the headline for
 * the new target rather than counting completions.
 */
test('the FIB lamella view plans a site and hands over its work order', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'FIB lamella');

  const headline = page.locator('[data-role="fib-headline"]');
  await expect(headline).toContainText('Residual tilt', { timeout: STAGE_TIMEOUT_MS });
  await expect(headline).toContainText('UNCALIBRATED');
  await expect(page.locator('#stage')).toContainText('Why this azimuth');
  await expect(page.locator('#stage')).toContainText('FIB lamella for <011>');
  for (const title of [
    'Plan view of the site',
    'Feasibility over the unknown mounting rotation',
    'Preparability map',
    'Predicted diffraction pattern',
  ]) {
    await expect(page.locator('#stage')).toContainText(title);
  }

  const [download] = await Promise.all([
    page.waitForEvent('download'),
    page.getByRole('button', { name: 'Download work order' }).click(),
  ]);
  expect(download.suggestedFilename()).toMatch(/^fib_work_order.*\.html$/);
  const saved = readFileSync(await download.path(), 'utf-8');
  expect(saved).toContain('<!DOCTYPE html>');
  expect(saved).toContain('UNCALIBRATED');

  await page
    .locator('#rail-body')
    .getByRole('button', { name: /A harder target/ })
    .click();
  await expect(page.locator('#stage')).toContainText('FIB lamella for <111>', {
    timeout: STAGE_TIMEOUT_MS,
  });

  expect(browserErrors).toEqual([]);
});

/**
 * One dataset for the whole EBSD workspace, and the polycrystal by default.
 *
 * Every panel's form still declares a `dataset` parameter — the manifest is the
 * source of the option list, and a script calling the API names its own map. On
 * screen, though, there is one control and one answer, because the workspace is
 * six views of one thing. Before this, each panel carried its own copy of the
 * generated picker, so the IPF map could be showing the bicrystal while the
 * summary beside it counted the polycrystal's twelve grains, with nothing
 * saying they disagreed.
 *
 * Two things are asserted, and the second is the one that was broken:
 *
 * 1. Every view opens on the equiaxed polycrystal — the realistic case, rather
 *    than a two-grain construction built to isolate one teaching point.
 * 2. Choosing another dataset anywhere moves *every* view onto it, including
 *    the three that open themselves on an example. Those examples name datasets
 *    of their own, so a panel opening on one used to drag the workspace back;
 *    the summary's grain count is what catches that, because the polycrystal has
 *    twelve grains by construction and the twin dataset does not.
 */
test('one dataset serves the whole EBSD workspace, polycrystal by default', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'IPF map');

  const picker = () => page.locator('#rail-body').getByLabel('Practice dataset');
  await expect(picker()).toHaveValue('equiaxed_polycrystal', { timeout: 30_000 });
  await expect(page.locator('#stage')).toContainText('Equiaxed polycrystal', { timeout: 30_000 });

  // Twelve grains by construction, which is the summary's own known answer.
  await openPanel(page, 'Scan summary');
  await expect(picker()).toHaveValue('equiaxed_polycrystal', { timeout: 30_000 });
  await expect(page.locator('.summary-headline')).toContainText('12', { timeout: 30_000 });

  // Chosen on the summary; every other view must follow it.
  await picker().selectOption('sigma3_twin');
  await expect(page.locator('#stage')).toContainText('Annealing twins', { timeout: 30_000 });

  for (const view of ['IPF map', 'KAM', 'Distributions', 'Pole figures']) {
    await openPanel(page, view);
    await expect(picker()).toHaveValue('sigma3_twin', { timeout: 30_000 });
  }

  // Including back on the summary, whose own first example names the
  // polycrystal — opening a panel is not choosing a dataset.
  await openPanel(page, 'Scan summary');
  await expect(picker()).toHaveValue('sigma3_twin', { timeout: 30_000 });

  expect(browserErrors).toEqual([]);
});

test('a scan opened in one EBSD view is the scan every view analyses', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'Scan summary');
  await expect(page.locator('.summary-figure').first()).toBeVisible({ timeout: 30_000 });

  // Opened on the summary, not on the map.
  await page.setInputFiles('#rail-body input[type="file"]', 'fixtures/ebsd/synthetic_hex_grid.ang');
  await expect(page.locator('#rail-body')).toContainText('synthetic_hex_grid.ang', {
    timeout: 30_000,
  });
  // The scan is hexagonal and tiny, unlike every practice dataset.
  await expect(page.locator('.summary-cards')).toContainText('hexagonal', { timeout: 30_000 });

  // The dataset picker is held while a file is open, and says why. Held rather
  // than hidden: a control that vanishes leaves a reader wondering where the
  // datasets went, and a greyed one with a reason beside it does not.
  const picker = page.locator('#rail-body').getByLabel('Practice dataset');
  await expect(picker).toBeDisabled();
  await expect(page.locator('#rail-body')).toContainText('Your own scan is open');

  // And the map, reached afterwards, is a map of that scan rather than of the
  // practice dataset its own control still names — including the picker, which
  // opens held on a panel reached *after* the file was opened rather than
  // enabled and contradicting the map beside it.
  await openPanel(page, 'IPF map');
  await expect(page.locator('#rail-body')).toContainText('synthetic_hex_grid.ang');
  await expect(page.locator('#rail-body').getByLabel('Practice dataset')).toBeDisabled();
  await expect(page.locator('#stage')).toContainText('synthetic_hex_grid.ang', {
    timeout: 30_000,
  });

  // Closing it anywhere closes it everywhere, and gives the picker back.
  await page.getByRole('button', { name: 'Close the scan', exact: true }).click();
  await expect(page.locator('#rail-body')).toContainText('No scan open', { timeout: 30_000 });
  await expect(page.locator('#rail-body').getByLabel('Practice dataset')).toBeEnabled();
  await openPanel(page, 'Distributions');
  await expect(page.locator('#rail-body')).toContainText('No scan open');
  await expect(page.locator('#rail-body').getByLabel('Practice dataset')).toBeEnabled();

  expect(browserErrors).toEqual([]);
});

test('Scan summary reports source, retained and confidence counts separately', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'Scan summary');
  await expect(page.locator('.summary-figure').first()).toBeVisible({ timeout: STAGE_TIMEOUT_MS });

  const lines = readFileSync('fixtures/ebsd/synthetic_hex_grid.ang', 'utf8').trim().split('\n');
  const header = lines.filter((line) => line.startsWith('#'));
  const rows = lines.filter((line) => !line.startsWith('#')).map((line) => line.trim().split(/\s+/));
  const confidence = ['0', '0.1', '0.9', '-1', '-2', 'nan', '0.04', 'inf'];
  const maskedRows = rows.map((row, i) => [...row.slice(0, 6), confidence[i], ...row.slice(7)]);
  const summaryResponse = page.waitForResponse((response) => {
    if (!response.url().endsWith('/api/call') || response.request().method() !== 'POST') return false;
    const request = response.request().postDataJSON();
    return request.operation === 'ebsd.scan_summary' && request.params.scan_file?.name === 'ci.ang';
  });
  await page.setInputFiles('#rail-body input[type="file"]', {
    name: 'ci.ang',
    mimeType: 'text/plain',
    buffer: Buffer.from([...header, ...maskedRows.map((row) => row.join(' '))].join('\n')),
  });
  const response = await summaryResponse;
  expect(response.ok()).toBe(true);
  const { result } = await response.json();
  expect(result.data.acquisition).toMatchObject({
    point_count: 6,
    source_point_count: 8,
    retained_point_count: 6,
    omitted_point_count: 2,
    skipped_point_count: 1,
  });
  expect(result.data.confidence_filter).toEqual({
    eligible_point_count: 4,
    passing_point_count: 2,
    fraction: 0.5,
  });
  expect(result.data.indexed_fraction).toBe(0.5);

  const cards = page.locator('.summary-headline');
  const retained = cards.getByText('Retained orientations', { exact: true }).locator('..');
  await expect(retained.locator('.summary-figure__value')).toHaveText('6');
  await expect(retained).toContainText('of 8 source scan records');
  await expect(cards).toContainText('2 of 4 finite CI values at or above CI 0.1');
  const [download] = await Promise.all([
    page.waitForEvent('download'),
    page.locator('#stage .result-head__exports').getByRole('button', { name: 'JSON', exact: true })
      .click(),
  ]);
  const exported = JSON.parse(readFileSync(await download.path(), 'utf8'));
  expect(exported.data.confidence_filter).toEqual(result.data.confidence_filter);
  expect(exported.data.acquisition).toEqual(result.data.acquisition);

  const threshold = page.getByRole('spinbutton', { name: /^Confidence threshold\b/ });
  await threshold.fill('0');
  await page.getByRole('button', { name: 'Summarise the scan', exact: true }).click();
  await expect(cards).toContainText('4 of 4 finite CI values at or above CI 0');
  await expect(retained.locator('.summary-figure__value')).toHaveText('6');

  await threshold.fill('1');
  await page.getByRole('button', { name: 'Summarise the scan', exact: true }).click();
  const ciCard = cards.getByText('CI threshold pass', { exact: true }).locator('..');
  await expect(ciCard).toContainText('0 of 4 finite CI values at or above CI 1');
  await expect(ciCard.locator('.summary-figure__value')).toHaveText('0.0 %');

  await page.setInputFiles('#rail-body input[type="file"]', {
    name: 'no-ci.ang',
    mimeType: 'text/plain',
    buffer: Buffer.from([...header, ...rows.map((row) => row.slice(0, 6).join(' '))].join('\n')),
  });
  await expect(page.locator('#stage .result-head')).toContainText('no-ci.ang');
  await expect(retained.locator('.summary-figure__value')).toHaveText('8');
  await expect(retained).toContainText('of 8 source scan records');
  await expect(ciCard.locator('.summary-figure__value')).toHaveText('Unavailable');
  await expect(ciCard).toContainText('No retained orientations have finite CI');
  expect(browserErrors).toEqual([]);
});

test('KAM exports distinguish zeroes from points without admissible neighbours', async ({ page }) => {
  test.setTimeout(90_000);
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'KAM');
  const fixture = 'fixtures/ebsd/synthetic_masked_kam.ang';
  await page.setInputFiles('#rail-body input[type="file"]', fixture);

  const stage = page.locator('#stage');
  const downloadJSON = async () => {
    const [download] = await Promise.all([
      page.waitForEvent('download'),
      stage.locator('.result-head__exports').getByRole('button', { name: 'JSON', exact: true })
        .click(),
    ]);
    return JSON.parse(readFileSync(await download.path(), 'utf8'));
  };

  await expect(stage.locator('.legend')).toContainText('3 points with undefined KAM');
  const map = await downloadJSON();
  expect(map.data.kam_coverage).toEqual({ defined_point_count: 4, undefined_point_count: 3 });
  expect(map.data.kam_values_deg.slice(0, 2)).toEqual([0, 0]);
  expect(map.data.kam_values_deg[2]).toBeCloseTo(2);
  expect(map.data.kam_values_deg[3]).toBeCloseTo(2);
  expect(map.data.kam_values_deg.slice(4)).toEqual([null, null, null]);

  await openPanel(page, 'Distributions');
  await page.getByRole('combobox', { name: /^Distribution of/ }).selectOption('kam');
  await page.getByRole('button', { name: 'Plot the distribution', exact: true }).click();
  await expect(stage.locator('.plot__status')).toContainText('3 undefined KAM points omitted');
  const histogram = await downloadJSON();
  expect(histogram.data.kam_coverage).toEqual(map.data.kam_coverage);
  expect(histogram.data.statistics.count).toBe(4);
  expect(histogram.data.statistics.mean).toBeCloseTo(1);
  expect(histogram.data.counts.filter((count) => count > 0)).toEqual([2, 2]);

  const allUndefined = readFileSync(fixture, 'utf8')
    .replace('\n0.000000000 0 0 1 0', '\n0.349065850 0 0 1 0')
    .replace('\n0.034906585 0 0 4 0', '\n0.349065850 0 0 4 0');
  await page.setInputFiles('#rail-body input[type="file"]', {
    name: 'undefined-kam.ang', mimeType: 'text/plain', buffer: Buffer.from(allUndefined),
  });
  await expect(stage.locator('.plot__status')).toContainText('7 points without admissible neighbours');
  await expect(stage.locator('svg[aria-label="Kernel average misorientation distribution"]')).toHaveCount(0);
  const emptyHistogram = await downloadJSON();
  expect(emptyHistogram.data.edges).toEqual([]);
  expect(emptyHistogram.data.counts).toEqual([]);
  expect(emptyHistogram.data.statistics.mean).toBeNull();
  expect(emptyHistogram.data.kam_coverage).toEqual({
    defined_point_count: 0, undefined_point_count: 7,
  });
  expect(browserErrors).toEqual([]);
});

test('the About panel states the build, the author and the licence', async ({ page }) => {
  const browserErrors = await openWorkbench(page);

  const version = await page.evaluate(async () => {
    const response = await fetch('/api/manifest');
    return (await response.json()).version;
  });

  await page.getByRole('button', { name: 'About' }).click();
  const drawer = page.locator('#about-drawer');
  await expect(drawer).toBeVisible();
  await expect(drawer).toContainText(`PyTex ${version}`);
  await expect(drawer).toContainText('Dr K V Mani Krishna');
  await expect(drawer).toContainText('Materials Group');
  await expect(drawer).toContainText('WITHOUT ANY WARRANTY');
  await expect(drawer.getByRole('link', { name: 'kvmani@barc.gov.in' })).toHaveAttribute(
    'href',
    'mailto:kvmani@barc.gov.in',
  );
  await expect(drawer.getByRole('link', { name: 'kvmani@gmail.com' })).toBeVisible();

  await page.keyboard.press('Escape');
  await expect(drawer).toBeHidden();
  expect(browserErrors).toEqual([]);
});

test('keeps all workspaces reachable in the narrow responsive layout', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const browserErrors = await openWorkbench(page);

  for (const workspace of WORKSPACES) {
    await expect(workspaceTab(page, workspace)).toBeVisible();
  }
  await expect(page.locator('.masthead__action-label').first()).toBeHidden();
  const overflow = await page.evaluate(() => ({
    clientWidth: document.documentElement.clientWidth,
    scrollWidth: document.documentElement.scrollWidth,
  }));
  expect(overflow.scrollWidth).toBeLessThanOrEqual(overflow.clientWidth + 1);

  await workspaceTab(page, 'Calculator').click();
  await expect(page.getByRole('button', { name: 'Calculate', exact: true })).toBeVisible();
  expect(browserErrors).toEqual([]);
});

/*
 * A long table is a preview; the export is the data.
 *
 * Both halves matter and neither is visible from the other. The card must say
 * that it is showing a subset — a table that quietly truncates is worse than one
 * that is too long, because a reader counting rows gets the wrong answer and
 * never knows — and the export must be built from the whole result rather than
 * from the rows on screen. The second half is checked the only way that settles
 * it: by taking the download and counting its lines.
 */
test('the table on screen is capped and the export carries every row', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'Texture');

  const subtitle = page.locator('.card__subtitle');
  await expect(subtitle).toContainText('Showing the first 200 of', { timeout: 30_000 });
  const caption = await subtitle.textContent();
  const total = Number(/first 200 of (\d+) rows/.exec(caption)[1]);
  expect(total).toBeGreaterThan(200);
  await expect(page.locator('.table-wrap tbody tr')).toHaveCount(200);

  const download = page.waitForEvent('download');
  await page.locator('.card__header').getByRole('button', { name: 'CSV', exact: true }).click();
  const file = await download;
  const text = readFileSync(await file.path(), 'utf-8');
  const lines = text.trim().split(/\r?\n/);
  // One header line, then every row of the result — not the two hundred drawn.
  expect(lines.length).toBe(total + 1);

  expect(browserErrors).toEqual([]);
});

/*
 * A legend button must survive being pressed.
 *
 * Both plotting panels have a legend whose buttons toggle what is drawn, and
 * both once rebuilt the whole legend as part of the redraw the click causes.
 * The button the user just pressed is then removed from the document and the
 * browser moves focus to `body`, so a keyboard user who tabs to a packet and
 * presses Enter loses their place and has to tab through the entire page to
 * reach the next one. Focus is the observable, so focus is what is asserted.
 */
test('toggling a legend entry keeps the focus on the entry', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await workspaceTab(page, 'Variants').click();
  // The pole figure, whose legend is the packet filter. The wall the panel
  // opens on has a legend too, but it is a key rather than a control: its two
  // crystals are the figure, so there is nothing there to switch off.
  await expectNewCompletedCalculation(page, () =>
    page.locator('#rail-body').getByLabel('View').selectOption('variants.pole_figure'),
  );

  const entry = page.locator('.legend__item').first();
  await expect(entry).toBeVisible({ timeout: 30_000 });
  const label = await entry.textContent();
  await entry.focus();
  await page.keyboard.press('Enter');

  const focused = await page.evaluate(() => ({
    tag: document.activeElement.tagName,
    text: document.activeElement.textContent,
    inLegend: Boolean(document.activeElement.closest('.legend')),
  }));
  expect(focused.tag).toBe('BUTTON');
  expect(focused.inLegend).toBe(true);
  expect(focused.text).toBe(label);
  // And the press did something, so the case cannot pass on a dead button.
  await expect(entry).toHaveAttribute('aria-pressed', 'false');

  expect(browserErrors).toEqual([]);
});

/*
 * The colour theme is the page's, not the launcher's.
 *
 * The same page runs in a browser tab and in the desktop shell's web view, so a
 * theme control in either launcher would exist in one and not the other. What
 * has to hold is that the choice is explicit, that it survives a reload, and
 * that `auto` is a real third state — a binary switch would leave a user who
 * follows their operating system with no way back to it.
 */
test('the colour theme is chosen in the page and survives a reload', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  const button = page.locator('#cycle-theme');
  const theme = () => page.evaluate(() => ({
    attribute: document.documentElement.getAttribute('data-theme'),
    stored: localStorage.getItem('pytex-theme'),
  }));

  const seen = [];
  for (let press = 0; press < 3; press += 1) {
    await button.click();
    const state = await theme();
    expect(state.attribute).toBe(state.stored);
    seen.push(state.attribute);
  }
  // Three states, cycled: light, dark, and back to following the system.
  expect(new Set(seen)).toEqual(new Set(['light', 'dark', 'auto']));

  await button.click();
  const before = await theme();
  await page.reload();
  await expect(page.locator('#tabs')).toBeVisible();
  expect(await theme()).toEqual(before);

  expect(browserErrors).toEqual([]);
});

/*
 * The crystal viewer's orientation dock.
 *
 * The claim under test is the one the dock exists to make: that the pole figure
 * beside the structure is a figure of *that* structure as it is *now*. It is
 * checked the only way it can be — by turning the crystal and watching the poles
 * move — because a screenshot of a correct-looking pole figure is exactly what a
 * dock that never updated would also produce.
 */

/** Marker positions in one of the dock's three figures, as a comparable string. */
async function figureMarkers(page, index) {
  return page.evaluate((which) => {
    const canvas = document.querySelectorAll('.orient__canvas')[which];
    return [...canvas.querySelectorAll('circle, polygon')]
      .map((node) => node.getAttribute('cx') ?? node.getAttribute('points'))
      .join('|');
  }, index);
}

/** Drag across the structure, in the small steps a hand would make. */
async function turnTheStructure(page) {
  const surface = page.locator('#stage .plot svg').first();
  const box = await surface.boundingBox();
  const startX = box.x + box.width / 2;
  const startY = box.y + box.height / 2;
  await page.mouse.move(startX, startY);
  await page.mouse.down();
  for (let step = 1; step <= 10; step += 1) {
    await page.mouse.move(startX + step * 9, startY + step * 4);
  }
  await page.mouse.up();
}

test('polyhedral style draws coordination faces that rotate with the crystal', async ({ page }) => {
  const errors = await openWorkbench(page);
  const style = page.getByRole('combobox', { name: /^Style\b/ });
  await page.getByRole('button', { name: /Rhenium trioxide octahedron/ }).click();
  await expect(page.locator('#stage polygon[data-polyhedron="Re"]')).toHaveCount(8);
  await expect(style).toHaveValue('polyhedral');
  const face = page.locator('#stage polygon[data-polyhedron]').first();
  await expect(face).toBeVisible();
  const initial = await face.getAttribute('points');
  await turnTheStructure(page);
  await expect(face).not.toHaveAttribute('points', initial);
  await style.selectOption('ball_and_stick');
  await page.getByRole('button', { name: 'Build structure' }).click();
  await expect(face).toHaveCount(0);
  expect(errors).toEqual([]);
});

test('turns the pole figure with the crystal', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  const dock = page.locator('.orient');
  await expect(dock).toBeVisible();
  // Three figures: the pole figure, the inverse pole figure, and the Kikuchi
  // map, which arrives a moment later because it is computed rather than drawn.
  await expect(page.locator('.orient__canvas svg')).toHaveCount(3, { timeout: 30_000 });

  const before = await figureMarkers(page, 0);
  expect(before.length).toBeGreaterThan(0);
  await turnTheStructure(page);
  const after = await figureMarkers(page, 0);

  expect(after).not.toEqual(before);
  // The fly-by leaves a trail through the standard triangle, so the inverse
  // pole figure gains markers rather than merely moving one.
  const trail = await page.evaluate(
    () => document.querySelectorAll('.orient__canvas')[1].querySelectorAll('circle').length,
  );
  expect(trail).toBeGreaterThan(4);

  expect(browserErrors).toEqual([]);
});

test('sets the view from Euler angles and reads them back', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  const angles = page.locator('.orient__angles input');
  await expect(angles).toHaveCount(3);

  // Goss, {011}<100>: the sheet normal is a <011> and the rolling direction a
  // <100>. Entering its angles must put exactly that in the readout, which is
  // the whole round trip -- angles to camera in Python, camera to figures in the
  // browser, camera back to a named direction in Python.
  await angles.nth(0).fill('0');
  await angles.nth(1).fill('45');
  await angles.nth(2).fill('0');
  await page.getByRole('button', { name: 'Set view', exact: true }).click();

  const readout = page.locator('.orient__readout');
  await expect(readout).toContainText('ND ∥ [101]');
  await expect(readout).toContainText('RD ∥ [001]');

  await turnTheStructure(page);
  // The angles follow the drag once it settles, so they no longer read as Goss.
  await expect.poll(() => angles.nth(1).inputValue(), { timeout: 10_000 }).not.toEqual('45.00');

  expect(browserErrors).toEqual([]);
});

test('offers named ideal orientations and applies one', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await page.getByRole('button', { name: 'brass', exact: true }).click();

  const angles = page.locator('.orient__angles input');
  await expect.poll(() => angles.nth(1).inputValue(), { timeout: 10_000 }).toEqual('45.00');
  await expect(angles.nth(0)).toHaveValue('35.26');
  // Brass is {011}<211>.
  await expect(page.locator('.orient__readout')).toContainText('ND ∥ [101]');
  await expect(page.locator('.orient__readout')).toContainText('RD ∥ [112]');

  expect(browserErrors).toEqual([]);
});

test('keeps the structure and both orientation figures on screen together', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  const browserErrors = await openWorkbench(page);
  await expect(page.locator('.orient__cell').last().locator('.field__hint')).toContainText('bands,');

  // The dock is a column beside the structure at this width, and both figures
  // fit in it: the point of the layout is that nothing has to be scrolled to to
  // be watched.
  const geometry = await page.evaluate(() => {
    const dock = document.querySelector('.orient');
    const dockBox = dock.getBoundingClientRect();
    const cells = [...dock.querySelectorAll('.orient__cell')].map((cell) =>
      cell.getBoundingClientRect(),
    );
    return {
      plotWidth: document.querySelector('#stage .plot').getBoundingClientRect().width,
      dockLeft: dockBox.left,
      dockRight: dockBox.right,
      dockBottom: dockBox.bottom,
      cellBottoms: cells.map((cell) => cell.bottom),
      overflows: dock.scrollHeight > dock.clientHeight + 1,
      bodyScrollWidth: document.body.scrollWidth,
      innerWidth: window.innerWidth,
    };
  });

  expect(geometry.dockLeft).toBeGreaterThan(geometry.plotWidth);
  expect(geometry.overflows).toBe(false);
  for (const bottom of geometry.cellBottoms) expect(bottom).toBeLessThanOrEqual(geometry.dockBottom);
  expect(geometry.bodyScrollWidth).toBeLessThanOrEqual(geometry.innerWidth);

  expect(browserErrors).toEqual([]);
});

test('folds the dock away on a phone without overflowing it', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const browserErrors = await openWorkbench(page);

  const dock = page.locator('.orient');
  await expect(dock).toHaveJSProperty('open', false);
  await dock.locator('summary').click();
  await expect(dock).toHaveJSProperty('open', true);
  await expect(page.locator('.orient__canvas svg')).toHaveCount(3, { timeout: 30_000 });

  const overflow = await page.evaluate(() => document.body.scrollWidth - window.innerWidth);
  expect(overflow).toBeLessThanOrEqual(1);

  expect(browserErrors).toEqual([]);
});

/*
 * The Kearns panel's whole claim, driven through the interface.
 *
 * The three routes are given inputs that describe *one* synthetic specimen, so
 * a user who runs them in turn must see the same number three times. Asserting
 * that here rather than only in the service tests is deliberate: the agreement
 * is what the panel tells the user to look for, and a wiring mistake that sent
 * one route the wrong defaults would leave every Python test green while making
 * the panel's central lesson false on screen.
 */
test('the three Kearns routes agree on one specimen', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'Kearns parameter');

  /** The f value the triad card shows for a named specimen direction. */
  async function shownValue(direction) {
    const row = page.locator('.kearns__row', { hasText: `f_${direction}` });
    await expect(row).toBeVisible();
    return Number(await row.locator('.kearns__value').innerText());
  }

  async function runRoute(operationId) {
    await page.locator('#rail-body select[aria-label="Route"]').selectOption(operationId);
    await expectNewCompletedCalculation(page, () =>
      page.getByRole('button', { name: 'Compute f', exact: true }).click(),
    );
  }

  await runRoute('kearns.from_orientations');
  const exact = await shownValue('ND');
  // The exact route reports the whole triad. It closes -- and the panel says
  // that this proves nothing, because these three values are the diagonal of
  // one unit-trace tensor and would close whatever the data were.
  await expect(page.locator('.notes--info')).toContainText('Closes by construction');
  await expect(page.locator('.notes--ok')).toHaveCount(0);
  await expect(page.locator('.kearns__row')).toHaveCount(3);

  await runRoute('kearns.from_diffractogram');
  const diffractogram = await shownValue('ND');
  // One section gives one number, and the panel must not imply a triad exists.
  await expect(page.locator('.kearns__row')).toHaveCount(1);
  await expect(page.locator('.notes--ok, .notes--warn')).toHaveCount(0);
  // The tilt profile it integrated is drawn, because f without it is unreadable.
  await expect(page.locator('#stage svg[aria-label*="volume fraction"]')).toBeVisible();

  await runRoute('kearns.from_tilt_profile');
  const profile = await shownValue('ND');

  for (const value of [exact, diffractogram, profile]) {
    expect(value).toBeGreaterThan(0.6);
    expect(value).toBeLessThan(0.7);
  }
  expect(Math.abs(diffractogram - exact)).toBeLessThan(0.01);
  expect(Math.abs(profile - exact)).toBeLessThan(0.01);

  expect(browserErrors).toEqual([]);
});

/*
 * The pole-figure route, and the lesson it exists to teach.
 *
 * The fixture is a random standard truncated at 60 degrees of tilt. Its true f
 * is 1/3 in every direction; read over the measured cap alone it comes out near
 * 0.52 — and the triad still sums to 1. The panel must therefore *not* show a
 * green pass for the closure check, and must show the coverage warning instead.
 * That distinction is the whole reason the verdict is written three ways, so it
 * is asserted on screen rather than only in the service tests.
 */
/*
 * Kearns from three measured scans, in one go.
 *
 * The route exists so a reader can follow each f back to the counts. So the
 * assertions are that one press produces the triad and one card per section,
 * that each card draws the scan with its predicted reflections marked, and that
 * the closure note reads the sum as an independent check rather than as rounding.
 */
test('Kearns from three section scans shows the triad and every scan', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'Kearns parameter');
  await page.locator('#rail-body select[aria-label="Route"]').selectOption('kearns.from_three_sections');
  await expect(page.locator('#kearns-files')).toContainText('the demonstration scans will be analysed');
  await page.getByRole('button', { name: 'Compute f', exact: true }).click();

  await expect(page.locator('#stage [data-kearns-section]')).toHaveCount(3, { timeout: 60_000 });
  await expect(page.locator('#stage p.summary').first()).toContainText('f_a = ');
  await expect(page.locator('#stage p.summary').first()).toContainText('f_t = ');
  for (const key of ['axial', 'radial', 'transverse']) {
    const card = page.locator(`#stage [data-kearns-section="${key}"]`);
    await expect(card.locator('svg[data-reflections]')).toBeVisible();
    expect(await card.locator('[data-reflection-status="used"]').count()).toBeGreaterThan(5);
    // The card is not squashed to its header by the stage's flex column.
    expect((await card.boundingBox()).height).toBeGreaterThan(300);
  }
  await expect(page.locator('#stage')).toContainText('the range Kearns found');

  expect(browserErrors).toEqual([]);
});

test('the Kearns panel refuses to call a closed triad a passed check', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'Kearns parameter');

  const text = readFileSync('fixtures/xrdml/synthetic_random_standard.xrdml', 'utf-8');
  await page.locator('#rail-body select[aria-label="Route"]').selectOption(
    'kearns.from_pole_figure',
  );
  await expect(page.locator('#kearns-files')).toBeVisible();

  await openConsole(page);
  // A workspace can finish its starting example while the uploaded figure
  // waits for the server. Synchronize with the calculation using this file.
  const uploaded = page.waitForResponse((response) => {
    const request = response.request();
    if (request.method() !== 'POST' || !new URL(response.url()).pathname.endsWith('/api/call')) {
      return false;
    }
    const { operation, params } = request.postDataJSON();
    return operation === 'kearns.from_pole_figure'
      && params?.files?.items?.some((item) => item.name === 'zr-0002.xrdml');
  }, { timeout: STAGE_TIMEOUT_MS });
  await page.setInputFiles('#kearns-files input[type="file"]', [
    { name: 'zr-0002.xrdml', mimeType: 'application/xml', buffer: Buffer.from(text, 'utf-8') },
  ]);
  const reply = await uploaded;
  expect(reply.ok()).toBe(true);
  expect((await reply.json()).ok).toBe(true);

  // Closed, and reported as proving nothing.
  await expect(page.locator('.notes--info')).toContainText('Closes by construction');
  await expect(page.locator('.notes--ok')).toHaveCount(0);
  // The diagnostic that does test this route.
  await expect(page.locator('.notes--warn')).toContainText('The figure is incomplete');
  await expect(page.locator('.notes--warn')).toContainText('50% of the hemisphere');
  await expect(page.locator('.console__entry--error')).toHaveCount(0);

  expect(browserErrors).toEqual([]);
});


test('draws both crystals of a variant, and every variant at one camera', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'Variants');

  const view = page.locator('#rail-body').getByLabel('View');

  /*
   * The one-up view.
   *
   * The claim under test is not "an SVG appeared". It is that the overlay is
   * labelled with *this* variant's indices, in *this* phase's notation, that
   * both crystal frames are drawn and told apart, and that turning the crystals
   * changes the readout saying where the parallelism now points. None of those
   * can be demonstrated by a picture alone, and all four were wrong or missing
   * in the thumbnail sheet this replaced.
   *
   * The panel defaults to the canonical case: Burgers, bcc-to-hcp, in zirconium.
   */
  await expectNewCompletedCalculation(page, () =>
    view.selectOption('variants.composite_scene'),
  );
  const plot = page.locator('#stage .plot');
  await expect(plot.locator('.plot__title')).toHaveText('Parent and one variant');
  await expect(plot.locator('svg')).toBeVisible();
  const status = plot.locator('.plot__status');
  await expect(status).toContainText('Variant 1 of 12');
  await expect(status).toContainText('from edge-on');

  // The child is hexagonal, so its indices are four-index everywhere they
  // appear -- on the overlay, in the status line and in the facts strip. A
  // three-index (001) beside a four-index (0001) for one plane would read as
  // two different planes.
  await expect(status).toContainText('(0001)');

  // Both crystal frames, each labelled in its own notation. The hexagonal
  // triad is a1 a2 c; a triad labelled a b c beside a four-index plane label
  // would contradict the notation that label uses.
  const triadLabels = await plot.locator('svg text').allTextContents();
  expect(triadLabels).toContain('a1');
  expect(triadLabels).toContain('a2');
  expect(triadLabels.some((label) => /bcc/.test(label))).toBe(true);
  expect(triadLabels.some((label) => /hcp/.test(label))).toBe(true);

  // The facts under the picture: the correspondence this variant realizes, the
  // Euler angles that placed it, its rotation named in both bases, and the
  // disorientation that is the same for every variant.
  const facts = page.locator('.orfacts');
  await expect(facts).toContainText('(0001)');
  await expect(facts).toContainText('Euler (Bunge)');
  await expect(facts).toContainText('Disorientation');

  // Colour carries the phase here, not the element -- both phases are
  // zirconium -- and the legend has to say so, or the change of meaning is
  // silent. It also has to say that the plane belongs to neither crystal.
  await expect(plot).toContainText('(parent)');
  await expect(plot).toContainText('(child)');
  await expect(plot).toContainText('Colour is the phase, not the element');
  await expect(plot).toContainText('drawn on both crystals');

  const before = await status.textContent();
  const surface = plot.locator('svg').first();
  const box = await surface.boundingBox();
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width / 2 + 90, box.y + box.height / 2 + 40, { steps: 8 });
  await page.mouse.up();
  await expect.poll(() => status.textContent()).not.toBe(before);

  /*
   * The variant wall.
   *
   * Twelve panels plus the parent, from two scenes and twelve matrices, and the
   * packet column agreeing with the plane column: six packets, six planes, two
   * variants each. That agreement is the whole scientific content of the grid.
   */
  await expectNewCompletedCalculation(page, () => view.selectOption('variants.contact_sheet'));
  await expect(plot.locator('.plot__title')).toHaveText('Parent and every variant');
  const panels = plot.locator('.panel--variant');
  await expect(panels).toHaveCount(12);
  await expect(plot.locator('.panel--parent')).toHaveCount(1);
  await expect(plot.locator('.plot__status')).toContainText('12 variants in 6 packets');
  // The one fact that is the same in every panel is stated once, where it
  // cannot be mistaken for something that distinguishes them.
  await expect(plot.locator('.plot__status')).toContainText('every variant is the same');
  // The lock was always real; saying so is what makes it usable.
  await expect(plot.locator('.wall__lock')).toContainText('one camera');

  const grouped = await panels.evaluateAll((nodes) => {
    const byPacket = {};
    for (const node of nodes) {
      const pair = node.querySelector('.panel__pair').textContent;
      (byPacket[node.dataset.packet] ??= new Set()).add(pair);
    }
    return Object.fromEntries(
      Object.entries(byPacket).map(([packet, pairs]) => [packet, [...pairs]]),
    );
  });
  expect(Object.keys(grouped)).toHaveLength(6);
  for (const pairs of Object.values(grouped)) expect(pairs).toHaveLength(1);
  expect(new Set(Object.values(grouped).map((pairs) => pairs[0])).size).toBe(6);

  // Every panel states its own arithmetic: the Euler angles that placed it and
  // the rotation named against both bases. Twelve panels, twelve different
  // captions -- a panel repeating variant 1's numbers is the failure this
  // guards against.
  const eulers = await panels.locator('.panel__euler').allTextContents();
  expect(eulers).toHaveLength(12);
  expect(new Set(eulers).size).toBeGreaterThan(6);
  await expect(panels.first().locator('.panel__axis')).toContainText('about');

  // Clicking a panel opens that variant, so the grid and the detail view are
  // one instrument rather than two.
  await expectNewCompletedCalculation(page, () =>
    panels.nth(6).getByText('V7', { exact: true }).click(),
  );
  await expect(plot.locator('.plot__title')).toHaveText('Parent and one variant');
  await expect(plot.locator('.plot__status')).toContainText('Variant 7 of 12');

  expect(browserErrors).toEqual([]);
});


test('identifies the variant of a measured child and typesets the derivation', async ({
  page,
}) => {
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'Variants');

  await expectNewCompletedCalculation(page, () =>
    page.locator('#rail-body').getByLabel('View').selectOption('variants.identify_variant'),
  );

  /*
   * The defaults are the panel's exact Burgers pair, so the answer is known:
   * variant 1 at zero misfit, assigned without ambiguity.
   */
  const head = page.locator('#stage .result-head');
  await expect(head).toContainText('variant V1 of 12');
  await expect(head).toContainText('assigned (unambiguous)');

  // Nine numbered steps, all open, every one carrying typeset MathML.
  const steps = page.locator('#stage .report-section--derivation details.stage');
  await expect(steps).toHaveCount(9);
  for (let index = 0; index < 9; index += 1) {
    await expect(steps.nth(index)).toHaveAttribute('open', '');
    await expect(steps.nth(index).locator('math').first()).toBeAttached();
  }

  // Equations are numbered once, in order, at the right margin.
  const tags = page.locator('#stage .equation__tag');
  await expect(tags.first()).toHaveText('(1)');
  const count = await tags.count();
  expect(count).toBeGreaterThanOrEqual(20);
  await expect(tags.nth(count - 1)).toHaveText(`(${count})`);

  // A matrix is a bracketed MathML table, drawn by the stylesheet.
  await expect(page.locator('#stage mtable.math-bmatrix').first()).toBeVisible();

  // The matching operators are written out in Step 7.
  const winner = steps.nth(6);
  await expect(winner).toContainText('The parent operator that generates V1');
  await expect(winner).toContainText('The child operator that brings the measured child');

  // No drawing frame: the answer is the derivation and its figure.
  await expect(page.locator('#stage .plot')).toBeHidden();

  expect(browserErrors).toEqual([]);
});

test('names the relationship between two measured grains and prices its statement', async ({
  page,
}) => {
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'Variants');

  const view = page.locator('#rail-body').getByLabel('View');
  await expectNewCompletedCalculation(page, () =>
    view.selectOption('variants.or_from_grains'),
  );

  /*
   * The defaults are an exact Burgers pair -- the panel's canonical case, a
   * beta-zirconium grain and the alpha grain its first variant produces -- so
   * the opening press demonstrates a known answer rather than producing an
   * unverifiable number.
   */
  const verdict = page.locator('#stage .verdict');
  await expect(verdict).toContainText('Burgers (conclusive)');
  await expect(verdict).toContainText('Integer statement');
  await expect(verdict).toContainText('Cost of writing it');
  await expect(verdict).toContainText('idealization');

  // The catalogue ladder is the evidence. For a hexagonal product it is the
  // bcc-to-hcp catalogue, so the runner-up is Shoji-Nishiyama rather than one
  // of the martensite relationships.
  const table = page.locator('#stage table');
  await expect(table).toContainText('Burgers');
  await expect(table).toContainText('Shoji-Nishiyama');

  // No figure for this view: it is an answer and a table, and drawing an empty
  // frame would read as a failed render.
  await expect(page.locator('#stage .plot')).toBeHidden();

  /*
   * The second example is the one that matters: an exact Greninger-Troiano pair
   * written with low indices comes out as the Kurdjumov-Sachs statement, and the
   * panel says what that costs instead of letting it read as a measurement.
   */
  /*
   * Waiting on the card's own text to *change*, not on a new success entry.
   * The card already reads "Cost of writing it" from the run before, so polling
   * for the words would pass on the previous answer's zero; and a success entry
   * is not specific enough either, because the crystal viewer's deferred
   * readout lands in the same log.
   */
  const before = (await verdict.textContent()) ?? '';
  await page.getByRole('button', { name: /What the tidy statement costs/ }).click();
  await expect
    .poll(async () => (await verdict.textContent()) ?? '', { timeout: 20_000 })
    .not.toBe(before);
  const text = (await verdict.textContent()) ?? '';
  const cost = Number(/Cost of writing it\s*([\d.]+)/.exec(text)?.[1]);
  expect(cost).toBeGreaterThan(2.3);
  expect(cost).toBeLessThan(2.5);

  expect(browserErrors).toEqual([]);
});


/*
 * The gesture M4e exists for: two grains picked on the map arrive in another
 * workspace with nothing retyped.
 *
 * The whole path is under test — the label raster the click resolves through,
 * the outlines, the offer, the navigation, and what the receiving panel does
 * with a pair whose two grains are the same phase. That last part is the point
 * of the test rather than an edge of it: every practice dataset is single-phase
 * nickel, an orientation relationship is defined between two distinct phases,
 * and a panel that filled in its own defaults and pressed on would report a
 * relationship between two phases the measurement never named.
 */
test('carries two grains picked off the map into the Variants workspace', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'IPF map');

  /*
   * This test needs the bicrystal specifically: opposite sides of the image are
   * then two different grains *by construction*, and one of them carries a real
   * spread because it holds the deformation gradient. It says so rather than
   * relying on it being what the workspace opens on — the workspace opens on
   * the polycrystal, and a test that depended on that default silently would
   * start picking two grains that merely happen to differ.
   */
  await page.locator('#rail-body').getByLabel('Practice dataset').selectOption('bicrystal_gradient');
  await expect(page.locator('#stage')).toContainText('Bicrystal with a deformation gradient', {
    timeout: 30_000,
  });

  const picks = page.locator('#stage .picks');
  await expect(picks).toContainText('Parent grain');
  const image = page.locator('#stage .plot svg image');
  const box = await image.boundingBox();
  await page.mouse.click(box.x + box.width * 0.2, box.y + box.height * 0.5);
  await page.mouse.click(box.x + box.width * 0.8, box.y + box.height * 0.5);

  await expect(picks).toContainText(/Parent grain: grain \d+/);
  await expect(picks).toContainText(/Child grain: grain \d+/);
  // Every pick carries the spread beside the mean, because the mean alone
  // cannot say how much of a grain it stands for.
  await expect(picks).toContainText(/GOS \d+\.\d+° over \d+ points/);
  // Both grains outlined on the map itself: two picks, a halo and a line each.
  await expect(page.locator('#stage svg [data-role="picks"] path')).toHaveCount(4);

  const parentAngles = /Parent grain: grain \d+([\d.,\s-]+)°/.exec(
    (await picks.textContent()) ?? '',
  );
  expect(parentAngles).not.toBeNull();

  await page.getByRole('button', { name: 'Send the pair to Variants' }).click();

  // It landed in the other workspace, on the view that answers the question.
  await expect(page.locator('#tabs').getByRole('tab', { selected: true })).toHaveText('Variants');
  await expect(page.locator('#rail-body').getByLabel('View')).toHaveValue(
    'variants.or_from_grains',
  );

  const received = page.locator('#stage .received');
  await expect(received).toContainText('Two grains picked off the map');
  await expect(received).toContainText('Bicrystal with a deformation gradient');
  await expect(received).toContainText('segmented at 5°');
  // The trap this whole path can hide, said where the answer will be.
  await expect(received).toContainText('residual is zero whatever the grains were');

  /*
   * Nothing was computed, and the card says why: both grains are nickel, and
   * the phases shown are the panel's defaults rather than the scan's.
   */
  await expect(received).toContainText('The phases were not carried across');
  await expect(received).toContainText('Nickel (fcc)');
  await expect(page.locator('#stage .verdict')).toHaveCount(0);
  // No picture either, rather than an empty pole figure that reads as a failure.
  await expect(page.locator('#stage .plot')).toBeHidden();

  /*
   * The angles did arrive, which is the transcription this milestone removes:
   * the first Euler angle on the form is the one the card reports.
   */
  const parentPhi1 = page.locator('#rail-body input#ctl-parent_angle1, #rail-body input[id^="ctl-parent_angle1"]').first();
  const seeded = Number(await parentPhi1.inputValue());
  expect(Number.isFinite(seeded)).toBe(true);
  expect((await received.textContent()) ?? '').toContain(seeded.toFixed(2));

  /*
   * Choosing the two phases is all that is left to do, and then the picked
   * orientations compute a real answer.
   */
  await expectNewCompletedCalculation(page, () =>
    page.getByRole('button', { name: 'Show variants' }).click(),
  );
  const verdict = page.locator('#stage .verdict');
  await expect(verdict).toContainText('Relationship');
  await expect(verdict).toContainText('Catalogue distance');
  // The card stays above the answer: the measurement, then what was computed
  // from it.
  await expect(page.locator('#stage .received')).toBeVisible();

  expect(browserErrors).toEqual([]);
});

test('draws two measured grains in the specimen frame, with what 2.4 degrees looks like', async ({
  page,
}) => {
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'Variants');

  const view = page.locator('#rail-body').getByLabel('View');
  await expectNewCompletedCalculation(page, () =>
    view.selectOption('variants.measured_composite'),
  );

  const plot = page.locator('#stage .plot');
  await expect(plot.locator('.plot__title')).toHaveText('The measured pair, in the specimen frame');
  await expect(plot.locator('svg')).toBeVisible();

  /*
   * The frame is the specimen frame the data arrived in, and the status line has
   * to say so: read in the parent crystal frame the catalogue views use, every
   * placement in this picture would be wrong.
   */
  const status = plot.locator('.plot__status');
  await expect(status).toContainText('Specimen frame (RD, TD, ND)');
  // The panel's defaults are an exact Burgers pair, its canonical case, so the
  // opening state names a relationship whose answer is known before the run.
  await expect(status).toContainText('Burgers');
  await expect(status).toContainText('(0001)');

  // The overlays are drawn on both sides, and the legend says why, so a doubled
  // patch reads as the point rather than as a rendering fault.
  await expect(plot).toContainText('(measured)');
  await expect(plot).toContainText('Child as the integer statement would place it');
  await expect(plot).toContainText('the gap between them is the clause deviation');

  // Turning the pair turns one rigid arrangement: the readout follows the camera.
  const before = await status.textContent();
  const surface = plot.locator('svg').first();
  const box = await surface.boundingBox();
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width / 2 + 80, box.y + box.height / 2 + 30, { steps: 6 });
  await page.mouse.up();
  await expect(plot.locator('svg')).toBeVisible();
  expect(await status.textContent()).toBe(before); // the numbers are of the pair, not the view

  /*
   * The example that makes the cost visible: an exact Greninger-Troiano pair
   * whose idealized child stands 2.40 degrees from the measured one.
   */
  const verdictBefore = (await status.textContent()) ?? '';
  await page.getByRole('button', { name: /What 2.4 degrees looks like/ }).click();
  await expect.poll(async () => (await status.textContent()) ?? '', { timeout: 20_000 })
    .not.toBe(verdictBefore);
  const text = (await status.textContent()) ?? '';
  const away = Number(/idealized child ([\d.]+)° away/.exec(text)?.[1]);
  expect(away).toBeGreaterThan(2.3);
  expect(away).toBeLessThan(2.5);

  expect(browserErrors).toEqual([]);
});


/*
 * OR determination from measured grains, and the hand-off that follows it.
 *
 * The panel's whole claim is that a table of measured orientations becomes a
 * named relationship with its evidence attached. The test therefore does the
 * thing a user does: adds a pair to the table, watches the scatter change from
 * the zero a single pair always reports, and follows the answer through to the
 * picture of it.
 */
test('OR evidence weights retain excluded pairs and malformed pastes retain all input', async ({ page }) => {
  await openWorkbench(page);
  await openPanel(page, 'OR from grains');
  await expect(page.locator('#stage .verdict')).toContainText('Burgers');
  await page.getByLabel('Pair 1 weight', { exact: true }).fill('0');
  await page.getByRole('button', { name: 'Determine the relationship', exact: true }).click();
  await expect(page.locator('#stage .verdict')).toContainText('1 excluded');
  await expect(page.locator('#stage')).toContainText('Excluded (0)');
  await expect(page.locator('.grains__row')).toHaveCount(3);

  await page.getByRole('button', { name: 'Paste rows…', exact: true }).click();
  const pasted = '30 40 10 1 2 3\n30 40 10 1 2';
  await page.getByLabel('Rows to paste').fill(pasted);
  await page.getByRole('button', { name: 'Add these rows', exact: true }).click();
  await expect(page.getByLabel('Rows to paste')).toHaveValue(pasted);
  await expect(page.locator('.grains__row')).toHaveCount(3);
  await expect(page.getByText(/Line 2 has 5 columns/).first()).toBeVisible();
});

test('names the relationship a table of measured grains shows', async ({ page }) => {
  const browserErrors = await openWorkbench(page);
  await openPanel(page, 'OR from grains');

  // The defaults are three exact Burgers pairs, so the opening state is a
  // known answer rather than an unverifiable number.
  const verdict = page.locator('#stage .verdict');
  await expect(verdict).toContainText('Burgers');
  await expect(verdict).toContainText('conclusive');
  await expect(verdict).toContainText('45.29');

  // The input is a table, because one pair is not an answer. Three rows of six.
  const rows = page.locator('.grains__row');
  await expect(rows).toHaveCount(3);
  await expect(rows.first().locator('.grains__cell')).toHaveCount(6);

  // The evidence: every catalogued relationship for *these two crystal
  // systems*, which is the bcc-to-hcp catalogue and not the martensite one.
  const ladder = page.locator('svg.ladder');
  await expect(ladder).toContainText('Burgers');
  await expect(ladder).toContainText('Shoji-Nishiyama');
  await expect(ladder).toContainText('tolerance');

  // The statement, in the notation the hexagonal phase is indexed with.
  await expect(page.locator('.statement')).toContainText('(0001)');

  // The runners-up are shown beside the winner: a chosen direction that leads
  // by a hundredth of a degree is a choice, not a finding, and only the
  // ranking can say which this is.
  const directionRows = page.locator('.coincide').nth(1).locator('tbody tr');
  expect(await directionRows.count()).toBeGreaterThan(1);

  // Each pair is assigned the variant it sits on -- three grains, three
  // variants, three distinct indices.
  const variants = await page
    .locator('.card:has-text("The pairs, and the variant") tbody tr td:nth-child(5)')
    .allTextContents();
  expect(new Set(variants).size).toBe(3);

  /*
   * Removing a row leaves one pair, whose scatter is zero *by construction*.
   * The panel has to keep saying so rather than presenting the zero as
   * agreement, which is the single most misleading number this screen can
   * show.
   */
  const before = (await verdict.textContent()) ?? '';
  await rows.nth(2).getByRole('button', { name: /Remove pair 3/ }).click();
  await rows.nth(1).getByRole('button', { name: /Remove pair 2/ }).click();
  await expectNewCompletedCalculation(page, () =>
    page.getByRole('button', { name: 'Determine the relationship' }).click(),
  );
  await expect.poll(() => verdict.textContent()).not.toBe(before);
  await expect(verdict).toContainText('over 1 included pair(s)');

  /*
   * The hand-off. Identifying a relationship and then seeing it drawn is one
   * gesture, and what crosses is the *name* and the two phases -- not the
   * fitted rotation, which would leave the wall's picture and its caption
   * describing different things.
   */
  await expectNewCompletedCalculation(page, () =>
    page.getByRole('button', { name: /Open this relationship in the variant wall/ }).click(),
  );
  const plot = page.locator('#stage .plot');
  await expect(plot.locator('.plot__title')).toHaveText('Parent and every variant');
  await expect(plot.locator('.panel--variant')).toHaveCount(12);

  expect(browserErrors).toEqual([]);
});
