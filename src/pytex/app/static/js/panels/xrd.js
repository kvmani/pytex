/** Powder XRD: an indexed diffractogram whose peaks remain inspectable. */

import { call } from '../core/api.js';
import { explainer } from '../core/explainer.js';
import { buildForm } from '../core/controls.js';
import { displayNumber, el, formatNumber, svg } from '../core/dom.js';
import { plotFrame } from '../core/plotframe.js';
import { renderResult } from '../core/result.js';
import { symbolText } from '../core/symbols.js';
import { patternControls, adoptForm, withPattern } from '../core/xrdscan.js';

export const panel = {
  id: 'xrd',
  title: 'XRD',
  tagline: 'Structure-aware powder diffraction with indexed, inspectable peaks.',
};

const WIDTH = 1000;
const HEIGHT = 520;
const MARGIN = { left: 76, right: 24, top: 30, bottom: 68 };
const DEFAULT_APPEARANCE = Object.freeze({
  lineColor: '#2563eb',
  stickColor: '#7c3aed',
  lineWidth: 2,
  fill: true,
  sticks: true,
  labels: true,
  labelThreshold: 0.08,
  yScale: 'linear',
});

/**
 * The questions this workspace answers, in the order they depend on each
 * other: what would this phase diffract, what is the background of a real
 * scan, what is the cell to the precision strain work needs, what does the
 * scan say the structure is, and how much of a peak's width is the instrument.
 */
const VIEWS = [
  'xrd.powder_pattern',
  'xrd.phase_identification',
  'xrd.background',
  'xrd.lattice_parameters',
  'xrd.residual_stress',
  'xrd.rietveld',
  'xrd.size_strain',
];

/** Operations that analyze an experimental powder diffractogram. */
const PATTERN_OPERATIONS = new Set([
  'xrd.phase_identification',
  'xrd.background',
  'xrd.lattice_parameters',
  'xrd.rietveld',
]);

/** Which kind of drawing each view needs. */
const VIEW_MODES = {
  'xrd.powder_pattern': 'profile',
  'xrd.phase_identification': 'identification',
  'xrd.background': 'overlay',
  'xrd.lattice_parameters': 'lattice',
  'xrd.residual_stress': 'stress',
  'xrd.rietveld': 'overlay',
  'xrd.size_strain': 'scatter',
};

/** What the run button says while each view is working. */
const VIEW_ACTIONS = {
  'xrd.powder_pattern': ['Simulate XRD pattern', 'Simulating…'],
  'xrd.phase_identification': ['Identify the phase', 'Ranking candidates…'],
  'xrd.background': ['Estimate background', 'Estimating…'],
  'xrd.lattice_parameters': ['Determine lattice parameters', 'Determining…'],
  'xrd.residual_stress': ['Determine the stress', 'Evaluating…'],
  'xrd.rietveld': ['Refine against the scan', 'Refining…'],
  'xrd.size_strain': ['Separate size and strain', 'Fitting…'],
};

/** Views whose drawing is not an intensity profile, so the vertical scale does not apply. */
const UNSCALED_MODES = new Set(['scatter', 'lattice', 'stress']);

/** One colour per azimuth of a stress measurement, matching the report figures. */
const AZIMUTH_COLORS = ['#1d4ed8', '#b45309', '#0f766e', '#7c3aed', '#be123c', '#4d7c0f'];

/** Curves drawn by the overlay views, in draw order, with their roles. */
const OVERLAY_SERIES = {
  'xrd.background': [
    { key: 'observed', label: 'Observed', color: '#94a3b8', width: 1 },
    { key: 'background', label: 'Estimated background', color: '#dc2626', width: 2 },
    { key: 'subtracted', label: 'Observed − background', color: '#2563eb', width: 1.4 },
  ],
  'xrd.rietveld': [
    { key: 'observed', label: 'Observed', color: '#dc2626', width: 1 },
    { key: 'calculated', label: 'Calculated', color: '#2563eb', width: 1.6 },
    { key: 'background', label: 'Refined background', color: '#15803d', width: 1.2 },
  ],
};

export function mount(context) {
  const operations = VIEWS
    .map((id) => context.manifest.operations.find((entry) => entry.id === id))
    .filter(Boolean);
  const examples = context.manifest.examples.filter((entry) => entry.panel === panel.id);
  const state = {
    operation: operations[0],
    result: null,
    form: null,
    teaches: null,
    appearance: { ...DEFAULT_APPEARANCE },
  };

  const frame = plotFrame({ title: 'Powder diffractogram' });
  const legend = el('div.legend');
  const details = el('div');
  const formHost = el('div');
  const pattern = patternControls({
    onChange: () => run(),
    showError: (error) => context.showError(error),
  });
  const runButton = el('button.button.button--primary.button--block', {
    type: 'button',
    text: VIEW_ACTIONS[state.operation.id][0],
    onclick: () => run(),
  });

  function redraw() {
    if (state.result) draw();
  }

  // The appearance controls only govern the simulated-profile renderer. They
  // stay mounted so the panel keeps one control rail, and hide themselves for
  // the views whose drawing they cannot change -- a visible control that does
  // nothing is worse than an absent one.
  const appearance = appearanceControls(state.appearance, redraw);

  // The vertical scale is not an appearance choice in the way a colour is: on a
  // linear axis scaled to 20,000-count peaks a 150-count background is a line on
  // the axis, so the background view cannot show the thing it exists to show.
  // It therefore lives outside the appearance group and stays available to every
  // view that draws a profile.
  const scaleControl = el('label.field', {}, [
    el('span.field__label', { text: 'Vertical display scale' }),
    el('select', {
      oninput: (event) => {
        state.appearance.yScale = event.currentTarget.value;
        redraw();
      },
    }, [
      el('option', { value: 'linear', text: 'Linear' }),
      el('option', { value: 'sqrt', text: 'Square-root' }),
      el('option', { value: 'log', text: 'Log-like' }),
    ]),
    el('span.field__hint', {
      text: 'Square-root and log-like views reveal the background and the weak peaks without '
        + 'changing a single number.',
    }),
  ]);

  // The views are sub-tabs rather than a dropdown. A dropdown states one
  // destination and hides the rest, so the operations this workspace can
  // perform are only discoverable by opening it; a strip states all of them at
  // once, which is the same argument the one-screen form rule makes about
  // inputs. It also makes switching one click rather than two.
  //
  // They go in the shell's own sub-tab strip rather than onto the stage: a view
  // tab and a workspace sub-tab are the same affordance and belong in the same
  // place, and a strip drawn above the plot card would push the card past the
  // bottom of the stage, which is exactly the scroll the figure-layout rule
  // forbids.
  const markActiveTab = context.setViews(operations, (id) => selectView(id));

  function selectView(id) {
    const chosen = operations.find((entry) => entry.id === id);
    if (!chosen || chosen === state.operation) return;
    state.operation = chosen;
    state.result = null;
    state.teaches = null;
    markActiveTab(state.operation.id);
    frame.setTitle(chosen.title);
    frame.setStatus(chosen.summary);
    frame.setContent(null);
    legend.replaceChildren();
    details.replaceChildren();
    appearance.hidden = mode() !== 'profile';
    scaleControl.hidden = UNSCALED_MODES.has(mode());
    pattern.element.hidden = !PATTERN_OPERATIONS.has(chosen.id);
    stressFile.hidden = mode() !== 'stress';
    // A run left in flight by the previous view will decline to touch the
    // button, so the new view has to hand it back itself.
    runButton.disabled = false;
    runButton.textContent = VIEW_ACTIONS[chosen.id][0];
    renderControls();
  }

  function mode() {
    return VIEW_MODES[state.operation.id] ?? 'profile';
  }

  pattern.element.hidden = !PATTERN_OPERATIONS.has(state.operation.id);
  markActiveTab(state.operation.id);

  // A stress measurement is a table of many scans (or of peak positions), not
  // one diffractogram, so it has its own loader. The file is read here and
  // handed to the form's text box, where it stays visible and editable; the
  // data source follows what the table looks like.
  const stressFile = el('label.field', { hidden: mode() !== 'stress' }, [
    el('span.field__label', { text: 'Open a measurement file' }),
    el('input', {
      type: 'file',
      accept: '.txt,.csv,.dat,.xy,.tsv',
      onchange: async (event) => {
        const [file] = event.currentTarget.files ?? [];
        if (!file) return;
        const text = await file.text();
        state.form.setValues({ measurement: text, data_source: stressTableKind(text) });
      },
    }),
    el('span.field__hint', {
      text: `A table of whole scans (${symbolText('stress_azimuth')} ${symbolText('stress_tilt')} `
        + `2θ intensity per point) or of located peaks (${symbolText('stress_azimuth')} `
        + `${symbolText('stress_tilt')} 2θ, optionally u(2θ)). Its contents appear under `
        + 'Measured data.',
    }),
  ]);

  context.rail.append(
    pattern.element,
    stressFile,
    formHost,
    runButton,
    scaleControl,
    appearance,
    el('details.group', { open: true }, [
      el('summary', { text: 'Try an example' }),
      el('div.group__body', {}, [
        explainer(
          'These standards isolate extinction rules, wavelength, doublet splitting and hexagonal metrics.',
          { label: 'What these examples show' },
        ),
        el('div.examples', {}, examples.map((example) =>
          el('button.example', { type: 'button', onclick: () => loadExample(example) }, [
            el('strong', { text: example.title }),
            el('span', { text: example.summary }),
          ]),
        )),
      ]),
    ]),
  );
  // The legend is a control, so it rides inside the frame rather than under it:
  // toggling a source and seeing the drawing change must not need a scroll.
  frame.setControls(legend);
  context.stage.append(frame.element, details);

  function renderControls(initial = {}) {
    state.form = buildForm(state.operation, { initial });
    if (PATTERN_OPERATIONS.has(state.operation.id)) {
      adoptForm(state.form);
    }
    formHost.replaceChildren(state.form.element);
  }

  function loadExample(example) {
    // An example names the operation it exercises, so choosing one switches the
    // view. Without this a background example loaded into the simulation form
    // would silently drop every parameter the simulation does not have.
    const target = operations.find((entry) => entry.id === example.operation);
    if (target && target !== state.operation) {
      state.operation = target;
      markActiveTab(state.operation.id);
      frame.setTitle(target.title);
      appearance.hidden = mode() !== 'profile';
      scaleControl.hidden = UNSCALED_MODES.has(mode());
      pattern.element.hidden = !PATTERN_OPERATIONS.has(target.id);
      stressFile.hidden = mode() !== 'stress';
      runButton.disabled = false;
      runButton.textContent = VIEW_ACTIONS[target.id][0];
    }
    state.teaches = example.teaches;
    renderControls(example.request);
    run();
  }

  async function run() {
    // Each run remembers the view it was launched for. A request in flight when
    // the view changes would otherwise resolve into the new view and be drawn by
    // a renderer expecting different keys -- a refinement's profile handed to the
    // background drawing, which fails as a type error rather than as a wrong
    // picture. The launching view is the one allowed to consume the answer.
    const launched = state.operation;
    const [idle, busy] = VIEW_ACTIONS[launched.id];
    runButton.disabled = true;
    runButton.textContent = busy;
    state.form.clearErrors();
    try {
      let values = state.form.values();
      if (PATTERN_OPERATIONS.has(launched.id)) {
        values = withPattern(values);
      }
      const result = await call(launched.id, values);
      if (state.operation !== launched) return;
      state.result = result;
      draw();
      renderResult(details, state.result, { teaches: state.teaches });
    } catch (error) {
      if (state.operation !== launched) return;
      if (!state.form.showError(error)) context.showError(error);
      else context.showError(error, { quiet: true });
    } finally {
      if (state.operation === launched) {
        runButton.disabled = false;
        runButton.textContent = idle;
      }
    }
  }

  function draw() {
    if (mode() === 'identification') return drawIdentification();
    if (mode() === 'overlay') return drawOverlay();
    if (mode() === 'scatter') return drawScatter();
    if (mode() === 'lattice') return drawLattice();
    if (mode() === 'stress') return drawStress();
    return drawProfile();
  }

  function drawOverlay() {
    const data = state.result.data;
    const series = OVERLAY_SERIES[state.operation.id];
    const minimum = data.two_theta_deg[0];
    const maximum = data.two_theta_deg[data.two_theta_deg.length - 1];
    let ceiling = 0;
    for (const entry of series) {
      for (const value of data[entry.key]) if (value > ceiling) ceiling = value;
    }
    ceiling = ceiling > 0 ? ceiling : 1;
    frame.configure({
      toData: (x, y) => {
        const plotWidth = WIDTH - MARGIN.left - MARGIN.right;
        const plotHeight = HEIGHT - MARGIN.top - MARGIN.bottom;
        if (
          x < MARGIN.left || x > WIDTH - MARGIN.right ||
          y < MARGIN.top || y > HEIGHT - MARGIN.bottom
        ) return null;
        return {
          x: minimum + ((x - MARGIN.left) / plotWidth) * (maximum - minimum),
          y: (1 - (y - MARGIN.top) / plotHeight) * ceiling,
        };
      },
      formatCursor: (point) =>
        `${formatNumber(point.x, 3)}° 2θ · ${formatNumber(point.y, 0)} counts`,
    });
    frame.setContent(
      renderOverlay(data, series, ceiling, state.operation.id, state.appearance.yScale),
    );
    legend.replaceChildren(...series.map((entry) => el('span.legend__item', {}, [
      el('span.legend__swatch', { style: `background:${entry.color}` }),
      el('span', { text: entry.label }),
    ])), ...(state.operation.id === 'xrd.rietveld' ? [el('span.legend__item', {}, [
      el('span.legend__swatch', { style: 'background:#7c3aed' }),
      el('span', { text: 'Observed − calculated' }),
    ])] : []));
    frame.setStatus(overlayStatus(data, state.operation.id));
  }

  /**
   * The identification view: the scan with every candidate's lines beneath it.
   *
   * The legend carries the verdict rather than the series names, because the
   * rows are labelled in the drawing itself and the thing a reader needs beside
   * the picture is whether the winner is actually believable.
   */
  function drawIdentification() {
    const data = state.result.data;
    frame.configure({ toData: () => null, formatCursor: () => '' });
    frame.setContent(renderIdentification(data, state.appearance.yScale));
    legend.replaceChildren(
      el('span.legend__item', {}, [
        el('span.legend__swatch', { style: 'background:#64748b' }),
        el('span', { text: 'Measured scan' }),
      ]),
      el('span.legend__item', {}, [
        el('span.legend__swatch', { style: 'background:#0f172a;opacity:0.25' }),
        el('span', { text: 'Fitted peaks' }),
      ]),
    );
    const margin = Number.isFinite(data.margin)
      ? `, ahead of the next by ${formatNumber(data.margin, 3)}`
      : ', the only candidate offered';
    frame.setStatus(
      data.is_conclusive
        ? (data.is_decisive
          ? `${data.best_phase_name} at ${formatNumber(data.best_score, 3)}${margin}.`
          : `${data.best_phase_name} scores best, but the top two are not told apart by this scan.`)
        : `No candidate accounts for this pattern; the best reaches only `
          + `${formatNumber(data.best_score, 3)}.`,
    );
  }

  /**
   * The lattice view draws whichever picture actually carries the argument.
   *
   * For a cubic cell that is the classical extrapolation plot: a lattice
   * parameter computed separately from every reflection, against the
   * extrapolation function, with the fitted line and its intercept at
   * f(theta) = 0. The scatter of the points is the random error and the *slope*
   * is the systematic one, so a reader can see at a glance that averaging the
   * points would land on their mean rather than on the intercept.
   *
   * Outside the cubic system no per-reflection lattice parameter exists, so the
   * honest picture is the residual against angle: structure left there is
   * structure the determination did not describe.
   */
  function drawLattice() {
    const data = state.result.data;
    frame.configure({ toData: () => null, formatCursor: () => '' });
    frame.setContent(renderLattice(data));
    legend.replaceChildren(...latticeLegend(data));
    const drift = data.plot_kind === 'profile'
      ? `R_wp = ${formatNumber(data.weighted_profile_r, 4)} on the subtracted profile`
      : (data.extrapolation === 'none'
        ? 'no systematic term refined'
        : `D = ${displayNumber(data.drift_coefficient, undefined)} (${data.extrapolation})`);
    frame.setStatus(
      `a = ${formatNumber(data.a, 6)} ± ${formatNumber(data.a_standard_uncertainty, 6)} Å · `
      + `σ/a = ${displayNumber(data.relative_uncertainty)} · ${drift} · `
      + `χ²ᵥ = ${formatNumber(data.reduced_chi_squared, 3)}`,
    );
  }

  /**
   * The stress view draws the picture the method is named for: d against
   * sin²ψ, one colour per azimuth, filled for ψ ≥ 0 and open for ψ < 0, with
   * the weighted line of each azimuth and the prediction of the jointly fitted
   * tensor. The full set of figures is in the report below it.
   */
  function drawStress() {
    const data = state.result.data;
    const selection = parseMeasurementKeys(state.form.values().excluded_points ?? '');
    const applied = parseMeasurementKeys(
      (data.excluded ?? []).map((point) => measurementKey(point.phi_deg, point.psi_deg)).join('; '),
    );
    const toggle = (key) => {
      if (selection.has(key)) selection.delete(key);
      else selection.add(key);
      state.form.setValues({ excluded_points: [...selection].join('; ') });
      drawStress();
    };
    frame.configure({ toData: () => null, formatCursor: () => '' });
    frame.setContent(renderStress(data, { selection, onToggle: toggle }));
    const phi = symbolText('stress_azimuth');
    const pending = !sameKeys(selection, applied);
    const items = data.series.map((series, index) =>
      el('span.legend__item', {}, [
        el('span.legend__swatch', {
          style: `background:${AZIMUTH_COLORS[index % AZIMUTH_COLORS.length]}`,
        }),
        el('span', {
          text: series.sigma_phi_mpa === undefined
            ? `${phi} = ${formatNumber(series.phi_deg, 1)}°: every point excluded`
            : `${phi} = ${formatNumber(series.phi_deg, 1)}°: ${symbolText('sigma_phi')} = `
              + `${formatNumber(series.sigma_phi_mpa, 0)} ± `
              + `${formatNumber(series.sigma_phi_uncertainty_mpa, 0)} MPa`,
        }),
      ]));
    const toolbar = el('div.legend__toolbar', {}, [
      el('button.button', {
        type: 'button',
        text: pending ? `Refit (${selection.size} excluded)` : 'Refit',
        disabled: !pending,
        title: 'Run the evaluation again without the excluded measurements',
        'data-action': 'stress-refit',
        onclick: () => run(),
      }),
      el('button.button', {
        type: 'button',
        text: 'Include all',
        disabled: selection.size === 0,
        title: 'Clear every exclusion',
        'data-action': 'stress-include-all',
        onclick: () => {
          state.form.setValues({ excluded_points: '' });
          drawStress();
        },
      }),
      el('span.legend__guide', {
        text: `Click a point to exclude or include it · ✕ excluded (${selection.size}) · `
          + '◯ suggested outlier',
      }),
    ]);
    legend.replaceChildren(toolbar, el('div.legend__items', {}, items));
    const tensor = data.tensor;
    const fitted = tensor
      ? Object.entries(tensor)
        .map(([name, entry]) => `${symbolText(name)} = ${formatNumber(entry.value_mpa, 0)} ± `
          + `${formatNumber(entry.uncertainty_mpa, 0)} MPa`)
        .join(' · ') + ` · χ²ᵥ = ${formatNumber(data.reduced_chi_squared, 2)}`
      : 'No stress tensor from these azimuths; each line still gives the stress along it.';
    frame.setStatus(pending
      ? `${fitted} · the selection has changed: press Refit to fit without the ✕ points`
      : fitted);
  }

  /** The legend names what the red mark means, which differs by plot kind. */
  function latticeLegend(data) {
    if (data.plot_kind === 'profile') {
      return [
        ['#94a3b8', 'Observed − background'],
        ['#2563eb', 'Calculated'],
        ['#7c3aed', 'Difference'],
      ].map(([color, label]) => el('span.legend__item', {}, [
        el('span.legend__swatch', { style: `background:${color}` }),
        el('span', { text: label }),
      ]));
    }
    const items = [el('span.legend__item', {}, [
      el('span.legend__swatch', { style: 'background:#2563eb' }),
      el('span', { text: 'Reflections' }),
    ])];
    if (data.plot_kind === 'extrapolation') {
      // Under the averaging method the line and the answer disagree, and that
      // disagreement is the entire lesson -- so the legend has to name it
      // rather than let the reader assume the circle sits on the line.
      items.push(el('span.legend__item', {}, [
        el('span.legend__swatch', { style: 'background:#dc2626' }),
        el('span', {
          text: data.method === 'average'
            ? 'Where extrapolation would land — the average does not'
            : 'Extrapolated to θ = 90°',
        }),
      ]));
    }
    return items;
  }

  function drawScatter() {
    const data = state.result.data;
    frame.configure({
      toData: () => null,
      formatCursor: () => '',
    });
    frame.setContent(renderWilliamsonHall(data));
    legend.replaceChildren(
      el('span.legend__item', {}, [
        el('span.legend__swatch', { style: 'background:#2563eb' }),
        el('span', { text: 'Reflections' }),
      ]),
      el('span.legend__item', {}, [
        el('span.legend__swatch', { style: 'background:#dc2626' }),
        el('span', { text: 'Fitted line' }),
      ]),
    );
    frame.setStatus(
      `D = ${formatNumber(data.crystallite_size_nm, 3)} nm · ` +
      `ε = ${formatNumber(data.microstrain, 5)} · R² = ${formatNumber(data.r_squared, 5)} · ` +
      'the intercept is the size and the slope is the strain',
    );
  }

  function drawProfile() {
    const data = state.result.data;
    const minimum = data.two_theta_deg[0];
    const maximum = data.two_theta_deg[data.two_theta_deg.length - 1];
    frame.configure({
      toData: (x, y) => {
        const plotWidth = WIDTH - MARGIN.left - MARGIN.right;
        const plotHeight = HEIGHT - MARGIN.top - MARGIN.bottom;
        if (
          x < MARGIN.left || x > WIDTH - MARGIN.right ||
          y < MARGIN.top || y > HEIGHT - MARGIN.bottom
        ) return null;
        return {
          x: minimum + ((x - MARGIN.left) / plotWidth) * (maximum - minimum),
          y: 1 - (y - MARGIN.top) / plotHeight,
        };
      },
      formatCursor: (point) =>
        `${formatNumber(point.x, 3)}° 2θ · displayed height ${formatNumber(point.y, 3)}`,
    });
    frame.setContent(renderPattern(data, state.appearance, frame));
    legend.replaceChildren(
      el('span.legend__item', {}, [
        el('span.legend__swatch', { style: `background:${state.appearance.lineColor}` }),
        el('span', { text: `${data.phase_name} profile` }),
      ]),
      ...(state.appearance.sticks ? [el('span.legend__item', {}, [
        el('span.legend__swatch', { style: `background:${state.appearance.stickColor}` }),
        el('span', { text: 'Kα1 reflection families' }),
      ])] : []),
    );
    frame.setStatus(
      `${data.reflections.length} indexed Kα1 families · ${data.radiation_name} · ` +
      `λ ${formatNumber(data.wavelength_angstrom, 6)} Å · ` +
      `${state.appearance.yScale} display · hover a peak for d, multiplicity and |F|`,
    );
  }

  renderControls();
  if (examples.length) loadExample(examples[0]);
  // The help drawer must follow the view. Returning the operation captured at
  // mount would document the simulation while a refinement is on screen.
  return { help: () => state.operation };
}

function appearanceControls(style, onChange) {
  const root = el('details.group.appearance');
  const body = el('div.group__body');

  const colorControl = (label, key, help) => {
    const output = el('output', { text: style[key].toUpperCase() });
    const input = el('input', {
      type: 'color',
      value: style[key],
      oninput: (event) => {
        style[key] = event.currentTarget.value;
        output.textContent = style[key].toUpperCase();
        onChange();
      },
    });
    return el('label.field', {}, [
      el('span.field__label', { text: label }),
      el('span.color-control', {}, [input, output]),
      el('span.field__hint', { text: help }),
    ]);
  };

  const checkbox = (label, key, help) => el('label.field', {}, [
    el('span.checkbox', {}, [
      el('input', {
        type: 'checkbox',
        checked: style[key],
        onchange: (event) => {
          style[key] = event.currentTarget.checked;
          onChange();
        },
      }),
      el('span', { text: label }),
    ]),
    el('span.field__hint', { text: help }),
  ]);

  const lineOutput = el('output', { text: `${style.lineWidth.toFixed(1)} px` });
  const thresholdOutput = el('output', { text: `${Math.round(style.labelThreshold * 100)}%` });
  body.append(
    explainer(
      'Display controls redraw the existing profile. They never change peak positions, integrated intensities or exports.',
      { label: 'What these controls change' },
    ),
    colorControl('Profile colour', 'lineColor', 'Line and optional area-fill colour.'),
    colorControl('Reflection-stick colour', 'stickColor', 'Independent colour for indexed families.'),
    el('label.field', {}, [
      el('span.field__label', { text: 'Profile line width' }),
      el('span.range-control', {}, [
        el('input', {
          type: 'range', min: 0.5, max: 5, step: 0.25, value: style.lineWidth,
          oninput: (event) => {
            style.lineWidth = Number(event.currentTarget.value);
            lineOutput.textContent = `${style.lineWidth.toFixed(1)} px`;
            onChange();
          },
        }),
        lineOutput,
      ]),
    ]),
    checkbox('Fill below profile', 'fill', 'A translucent fill makes peak envelopes easier to compare.'),
    checkbox('Show reflection sticks', 'sticks', 'Draw the primary Kα1 families beneath the profile.'),
    checkbox('Label strong peaks', 'labels', 'Labels use canonical crystallographic notation.'),
    el('label.field', {}, [
      el('span.field__label', { text: 'Peak-label threshold' }),
      el('span.range-control', {}, [
        el('input', {
          type: 'range', min: 0, max: 1, step: 0.01, value: style.labelThreshold,
          oninput: (event) => {
            style.labelThreshold = Number(event.currentTarget.value);
            thresholdOutput.textContent = `${Math.round(style.labelThreshold * 100)}%`;
            onChange();
          },
        }),
        thresholdOutput,
      ]),
      el('span.field__hint', { text: 'Relative Kα1 integrated intensity required for a label.' }),
    ]),
    el('button.button', {
      type: 'button',
      text: 'Reset XRD appearance',
      onclick: () => {
        Object.assign(style, DEFAULT_APPEARANCE);
        root.replaceWith(appearanceControls(style, onChange));
        onChange();
      },
    }),
  );
  root.append(el('summary', { text: 'Appearance' }), body);
  return root;
}

function transformedIntensity(value, mode) {
  const safe = Math.max(0, Math.min(1, Number(value) || 0));
  if (mode === 'sqrt') return Math.sqrt(safe);
  if (mode === 'log') return Math.log10(1 + 99 * safe) / 2;
  return safe;
}

function renderPattern(data, appearance, frame) {
  const root = svg('svg', {
    viewBox: `0 0 ${WIDTH} ${HEIGHT}`,
    preserveAspectRatio: 'xMidYMid meet',
    'aria-label': `Powder XRD pattern of ${data.phase_name}`,
  });
  const plotWidth = WIDTH - MARGIN.left - MARGIN.right;
  const plotHeight = HEIGHT - MARGIN.top - MARGIN.bottom;
  const minimum = data.two_theta_deg[0];
  const maximum = data.two_theta_deg[data.two_theta_deg.length - 1];
  const xAt = (angle) => MARGIN.left + ((angle - minimum) / (maximum - minimum)) * plotWidth;
  const yAt = (intensity) =>
    MARGIN.top + (1 - transformedIntensity(intensity, appearance.yScale)) * plotHeight;

  for (let value = 0; value <= 1.0001; value += 0.25) {
    const y = yAt(value);
    root.append(
      svg('line', {
        x1: MARGIN.left, y1: y, x2: WIDTH - MARGIN.right, y2: y,
        stroke: 'currentColor', 'stroke-opacity': value === 0 ? 0.5 : 0.1,
        'stroke-width': value === 0 ? 1 : 0.6,
      }),
      svg('text', {
        x: MARGIN.left - 12, y: y + 4, 'text-anchor': 'end', 'font-size': 12,
        fill: 'currentColor', 'fill-opacity': 0.6, text: value.toFixed(2),
      }),
    );
  }
  const tickStep = niceStep(maximum - minimum, 8);
  const firstTick = Math.ceil(minimum / tickStep) * tickStep;
  for (let value = firstTick; value <= maximum + 1e-9; value += tickStep) {
    const x = xAt(value);
    root.append(
      svg('line', {
        x1: x, y1: MARGIN.top, x2: x, y2: HEIGHT - MARGIN.bottom,
        stroke: 'currentColor', 'stroke-opacity': 0.08, 'stroke-width': 0.6,
      }),
      svg('text', {
        x, y: HEIGHT - MARGIN.bottom + 24, 'text-anchor': 'middle', 'font-size': 12,
        fill: 'currentColor', 'fill-opacity': 0.65, text: formatNumber(value, 0),
      }),
    );
  }
  root.append(
    svg('text', {
      x: MARGIN.left + plotWidth / 2, y: HEIGHT - 16, 'text-anchor': 'middle',
      'font-size': 14, fill: 'currentColor', text: '2θ (°)',
    }),
    svg('text', {
      x: 19, y: MARGIN.top + plotHeight / 2, 'text-anchor': 'middle',
      'font-size': 14, fill: 'currentColor',
      transform: `rotate(-90 19 ${MARGIN.top + plotHeight / 2})`,
      text: 'Normalized intensity',
    }),
  );

  const points = data.two_theta_deg.map((angle, index) =>
    [xAt(angle), yAt(data.intensity[index])]);
  const linePath = points.map(([x, y], index) =>
    `${index === 0 ? 'M' : 'L'} ${x.toFixed(2)} ${y.toFixed(2)}`).join(' ');
  if (appearance.fill) {
    root.append(svg('path', {
      d: `${linePath} L ${WIDTH - MARGIN.right} ${HEIGHT - MARGIN.bottom} ` +
        `L ${MARGIN.left} ${HEIGHT - MARGIN.bottom} Z`,
      fill: appearance.lineColor, 'fill-opacity': 0.12, stroke: 'none',
    }));
  }
  root.append(svg('path', {
    d: linePath, fill: 'none', stroke: appearance.lineColor,
    'stroke-width': appearance.lineWidth, 'vector-effect': 'non-scaling-stroke',
  }));

  for (const [index, reflection] of data.reflections.entries()) {
    const x = xAt(reflection.two_theta_deg);
    const indexOnGrid = nearestIndex(data.two_theta_deg, reflection.two_theta_deg);
    const peakY = yAt(data.intensity[indexOnGrid]);
    if (appearance.sticks) {
      root.append(svg('line', {
        x1: x, y1: HEIGHT - MARGIN.bottom,
        x2: x, y2: HEIGHT - MARGIN.bottom - 52 * reflection.relative_intensity,
        stroke: appearance.stickColor, 'stroke-width': 1.2, 'stroke-opacity': 0.82,
      }));
    }
    if (appearance.labels && reflection.relative_intensity >= appearance.labelThreshold) {
      const labelY = Math.max(peakY - 9 - (index % 2) * 13, MARGIN.top + 11);
      root.append(svg('text', {
        x: x + 3, y: labelY, 'font-size': 11, fill: 'currentColor',
        'fill-opacity': 0.75, transform: `rotate(-45 ${x + 3} ${labelY})`,
        text: reflection.hkl_label,
      }));
    }
    const hit = svg('line', {
      x1: x, y1: MARGIN.top, x2: x, y2: HEIGHT - MARGIN.bottom,
      stroke: 'transparent', 'stroke-width': 10,
    });
    root.append(hit);
    frame.hoverable(hit, reflection, data.columns);
  }
  return root;
}

function overlayStatus(data, operationId) {
  const synthetic = data.synthetic
    ? 'generated demonstration scan (not a measurement) · '
    : '';
  if (operationId === 'xrd.background') {
    return (
      `${synthetic}${data.method} · ` +
      `${formatNumber(100 * data.background_fraction, 1)}% of the signal assigned to background`
    );
  }
  return (
    `${synthetic}R_wp ${formatNumber(100 * data.weighted_profile_r_factor, 3)}% · ` +
    `R_exp ${formatNumber(100 * data.expected_r_factor, 3)}% · ` +
    `GoF ${formatNumber(data.goodness_of_fit, 3)} · ` +
    `R_Bragg ${formatNumber(100 * data.bragg_r_factor, 3)}% · ` +
    `Durbin–Watson ${formatNumber(data.durbin_watson, 3)}` +
    (data.converged ? '' : ' · DID NOT CONVERGE')
  );
}

/**
 * Draw several curves against a shared count axis.
 *
 * The refinement view also gets a difference band beneath the profile, because
 * the residual is the most informative single output a refinement has and it is
 * unreadable at the scale of the peaks it came from.
 */
function renderOverlay(data, series, ceiling, operationId, yScale) {
  const withResidual = operationId === 'xrd.rietveld';
  const root = svg('svg', {
    viewBox: `0 0 ${WIDTH} ${HEIGHT}`,
    preserveAspectRatio: 'xMidYMid meet',
    'aria-label': withResidual ? 'Rietveld refinement' : 'Estimated background',
  });
  const residualHeight = withResidual ? 108 : 0;
  const plotWidth = WIDTH - MARGIN.left - MARGIN.right;
  const plotHeight = HEIGHT - MARGIN.top - MARGIN.bottom - residualHeight;
  const minimum = data.two_theta_deg[0];
  const maximum = data.two_theta_deg[data.two_theta_deg.length - 1];
  const xAt = (angle) => MARGIN.left + ((angle - minimum) / (maximum - minimum)) * plotWidth;
  const yAt = (counts) =>
    MARGIN.top + (1 - transformedIntensity(counts / ceiling, yScale)) * plotHeight;

  for (let step = 0; step <= 4; step += 1) {
    // Ticks are placed at even fractions of the *drawn* height and labelled with
    // the count they correspond to, so a square-root axis stays readable rather
    // than crowding every label into the bottom fifth.
    const fraction = step / 4;
    const value = ceiling * inverseIntensity(fraction, yScale);
    const y = MARGIN.top + (1 - fraction) * plotHeight;
    root.append(
      svg('line', {
        x1: MARGIN.left, y1: y, x2: WIDTH - MARGIN.right, y2: y,
        stroke: 'currentColor', 'stroke-opacity': step === 0 ? 0.5 : 0.1,
        'stroke-width': step === 0 ? 1 : 0.6,
      }),
      svg('text', {
        x: MARGIN.left - 12, y: y + 4, 'text-anchor': 'end', 'font-size': 12,
        fill: 'currentColor', 'fill-opacity': 0.6, text: formatNumber(value, 0),
      }),
    );
  }
  const tickStep = niceStep(maximum - minimum, 8);
  const firstTick = Math.ceil(minimum / tickStep) * tickStep;
  for (let value = firstTick; value <= maximum + 1e-9; value += tickStep) {
    const x = xAt(value);
    root.append(
      svg('line', {
        x1: x, y1: MARGIN.top, x2: x, y2: HEIGHT - MARGIN.bottom,
        stroke: 'currentColor', 'stroke-opacity': 0.08, 'stroke-width': 0.6,
      }),
      svg('text', {
        x, y: HEIGHT - MARGIN.bottom + 24, 'text-anchor': 'middle', 'font-size': 12,
        fill: 'currentColor', 'fill-opacity': 0.65, text: formatNumber(value, 0),
      }),
    );
  }
  root.append(
    svg('text', {
      x: MARGIN.left + plotWidth / 2, y: HEIGHT - 16, 'text-anchor': 'middle',
      'font-size': 14, fill: 'currentColor', text: '2θ (°)',
    }),
    svg('text', {
      x: 19, y: MARGIN.top + plotHeight / 2, 'text-anchor': 'middle',
      'font-size': 14, fill: 'currentColor',
      transform: `rotate(-90 19 ${MARGIN.top + plotHeight / 2})`,
      text: 'Intensity (counts)',
    }),
  );

  for (const entry of series) {
    const values = data[entry.key];
    if (!values) continue;
    const path = data.two_theta_deg.map((angle, index) =>
      `${index === 0 ? 'M' : 'L'} ${xAt(angle).toFixed(2)} ${yAt(values[index]).toFixed(2)}`,
    ).join(' ');
    root.append(svg('path', {
      d: path, fill: 'none', stroke: entry.color, 'stroke-width': entry.width,
      'vector-effect': 'non-scaling-stroke',
    }));
  }

  if (withResidual && data.residual) {
    // The residual gets its own band and its own symmetric scale. Drawn against
    // the peaks it came from it would be a flat line, and its shape is the whole
    // reason to look at it.
    const top = HEIGHT - MARGIN.bottom - residualHeight + 18;
    const half = (residualHeight - 26) / 2;
    const centre = top + half;
    let extreme = 0;
    for (const value of data.residual) extreme = Math.max(extreme, Math.abs(value));
    extreme = extreme > 0 ? extreme : 1;
    root.append(svg('line', {
      x1: MARGIN.left, y1: centre, x2: WIDTH - MARGIN.right, y2: centre,
      stroke: 'currentColor', 'stroke-opacity': 0.35, 'stroke-width': 1,
    }));
    const path = data.two_theta_deg.map((angle, index) => {
      const y = centre - (data.residual[index] / extreme) * half;
      return `${index === 0 ? 'M' : 'L'} ${xAt(angle).toFixed(2)} ${y.toFixed(2)}`;
    }).join(' ');
    root.append(
      svg('path', {
        d: path, fill: 'none', stroke: '#7c3aed', 'stroke-width': 1,
        'vector-effect': 'non-scaling-stroke',
      }),
      svg('text', {
        x: MARGIN.left, y: top - 4, 'font-size': 11, fill: 'currentColor',
        'fill-opacity': 0.6,
        text: `observed − calculated (±${formatNumber(extreme, 0)} counts)`,
      }),
    );
  }

  for (const reflection of data.reflections ?? []) {
    const x = xAt(reflection.two_theta_deg);
    if (x < MARGIN.left || x > WIDTH - MARGIN.right) continue;
    root.append(svg('line', {
      x1: x, y1: HEIGHT - MARGIN.bottom - residualHeight - 6,
      x2: x, y2: HEIGHT - MARGIN.bottom - residualHeight + 8,
      stroke: '#7c3aed', 'stroke-width': 1.2, 'stroke-opacity': 0.8,
    }));
  }
  return root;
}

/** Draw the Williamson-Hall points and the line fitted through them. */
/**
 * The extrapolation plot, or the residual plot when no per-reflection lattice
 * parameter exists. The abscissa always reaches zero for the extrapolation
 * kind, because the intercept there *is* the answer and cropping to the data
 * would hide the quantity being read off the picture.
 */
/** Colours for the candidate stick rows, best first. */
const CANDIDATE_COLORS = ['#2563eb', '#dc2626', '#15803d', '#b45309', '#7c3aed', '#0f766e'];

/**
 * The identification picture: the scan, and under it one stick row per
 * candidate at the angles that candidate puts its lines.
 *
 * This is the drawing that lets a reader *check* the ranking rather than trust
 * it. A table of scores says nickel won; the stick rows say why — the winner's
 * ticks sit under every peak and nowhere else, while the runner-up has ticks
 * standing over flat background and peaks standing over no tick. Both failures
 * are visible at a glance and neither is legible from a number.
 *
 * Rows are ordered by score with the winner immediately under the profile, so
 * the comparison a reader makes most often is between adjacent rows.
 */
function renderIdentification(data, yScale) {
  const root = svg('svg', {
    viewBox: `0 0 ${WIDTH} ${HEIGHT}`,
    preserveAspectRatio: 'xMidYMid meet',
    'aria-label': 'Measured scan with each candidate phase’s calculated line positions',
  });
  const overlays = (data.overlays ?? []).slice(0, CANDIDATE_COLORS.length);
  const rowHeight = 26;
  const bandHeight = overlays.length * rowHeight;
  const plotWidth = WIDTH - MARGIN.left - MARGIN.right;
  const plotHeight = HEIGHT - MARGIN.top - MARGIN.bottom - bandHeight;
  const angles = data.two_theta_deg;
  const minimum = angles[0];
  const maximum = angles[angles.length - 1];
  let ceiling = 0;
  for (const value of data.observed) if (value > ceiling) ceiling = value;
  ceiling = ceiling > 0 ? ceiling : 1;

  const xAt = (angle) => MARGIN.left + ((angle - minimum) / (maximum - minimum)) * plotWidth;
  const yAt = (counts) =>
    MARGIN.top + (1 - transformedIntensity(counts / ceiling, yScale)) * plotHeight;

  for (let step = 0; step <= 4; step += 1) {
    const fraction = step / 4;
    const y = MARGIN.top + (1 - fraction) * plotHeight;
    root.append(
      svg('line', {
        x1: MARGIN.left, y1: y, x2: WIDTH - MARGIN.right, y2: y,
        stroke: 'currentColor', 'stroke-opacity': step === 0 ? 0.5 : 0.1,
        'stroke-width': step === 0 ? 1 : 0.6,
      }),
      svg('text', {
        x: MARGIN.left - 12, y: y + 4, 'text-anchor': 'end', 'font-size': 12,
        fill: 'currentColor', 'fill-opacity': 0.6,
        text: formatNumber(ceiling * inverseIntensity(fraction, yScale), 0),
      }),
    );
  }

  const tickStep = niceStep(maximum - minimum, 8);
  const firstTick = Math.ceil(minimum / tickStep) * tickStep;
  for (let value = firstTick; value <= maximum + 1e-9; value += tickStep) {
    const x = xAt(value);
    root.append(
      svg('line', {
        x1: x, y1: MARGIN.top, x2: x, y2: HEIGHT - MARGIN.bottom,
        stroke: 'currentColor', 'stroke-opacity': 0.08, 'stroke-width': 0.6,
      }),
      svg('text', {
        x, y: HEIGHT - MARGIN.bottom + 24, 'text-anchor': 'middle', 'font-size': 12,
        fill: 'currentColor', 'fill-opacity': 0.65, text: formatNumber(value, 0),
      }),
    );
  }

  const points = [];
  for (let index = 0; index < angles.length; index += 1) {
    points.push(`${xAt(angles[index]).toFixed(2)},${yAt(data.observed[index]).toFixed(2)}`);
  }
  root.append(svg('polyline', {
    points: points.join(' '), fill: 'none', stroke: '#64748b', 'stroke-width': 1.1,
  }));

  // The fitted peak positions, drawn on the profile itself. Peak detection is
  // where an identification most often goes wrong, so what was actually fitted
  // has to be visible beside what the candidates predict.
  for (const peak of data.peaks ?? []) {
    const x = xAt(peak.two_theta_deg);
    root.append(svg('line', {
      x1: x, y1: MARGIN.top, x2: x, y2: MARGIN.top + plotHeight,
      stroke: '#0f172a', 'stroke-opacity': 0.18, 'stroke-width': 1,
      'stroke-dasharray': '3 3',
    }));
  }

  overlays.forEach((entry, row) => {
    const color = CANDIDATE_COLORS[row];
    const top = MARGIN.top + plotHeight + row * rowHeight;
    const baseline = top + rowHeight - 8;
    root.append(svg('text', {
      x: MARGIN.left - 12, y: baseline, 'text-anchor': 'end', 'font-size': 11,
      fill: color, text: `${entry.phase_name} · ${formatNumber(entry.score, 3)}`,
    }));
    root.append(svg('line', {
      x1: MARGIN.left, y1: baseline, x2: WIDTH - MARGIN.right, y2: baseline,
      stroke: color, 'stroke-opacity': 0.25, 'stroke-width': 0.8,
    }));
    entry.two_theta_deg.forEach((angle, index) => {
      const strength = entry.relative_intensity?.[index] ?? 1;
      const height = 4 + 12 * Math.sqrt(Math.max(0, Math.min(1, strength)));
      const x = xAt(angle);
      root.append(svg('line', {
        x1: x, y1: baseline, x2: x, y2: baseline - height,
        stroke: color, 'stroke-width': 1.6,
      }, [svg('title', { text: `${entry.phase_name} ${entry.labels?.[index] ?? ''} at ${formatNumber(angle, 3)}°` })]));
    });
  });

  root.append(
    svg('text', {
      x: MARGIN.left + plotWidth / 2, y: HEIGHT - 14, 'text-anchor': 'middle',
      'font-size': 13, fill: 'currentColor', 'fill-opacity': 0.75,
      text: '2θ (°)',
    }),
    svg('text', {
      x: 18, y: MARGIN.top + plotHeight / 2, 'font-size': 13, fill: 'currentColor',
      'fill-opacity': 0.75, 'text-anchor': 'middle',
      transform: `rotate(-90 18 ${MARGIN.top + plotHeight / 2})`, text: 'Intensity (counts)',
    }),
  );
  return root;
}


function renderLattice(data) {
  if (data.plot_kind === 'profile') return renderLatticeProfile(data);
  const root = svg('svg', {
    viewBox: `0 0 ${WIDTH} ${HEIGHT}`,
    preserveAspectRatio: 'xMidYMid meet',
    'aria-label': data.plot_kind === 'extrapolation'
      ? 'Lattice parameter extrapolated against the systematic-error function'
      : 'Position residuals against angle',
  });
  const plotWidth = WIDTH - MARGIN.left - MARGIN.right;
  const plotHeight = HEIGHT - MARGIN.top - MARGIN.bottom;
  const extrapolating = data.plot_kind === 'extrapolation';

  const xs = data.abscissa;
  const ys = data.ordinate;
  const minX = extrapolating ? 0 : Math.min(...xs) - 3;
  const maxX = Math.max(...xs, extrapolating ? 0 : -Infinity) * (extrapolating ? 1.08 : 1)
    + (extrapolating ? 0 : 3);
  const candidates = extrapolating ? [...ys, data.line_intercept, data.a] : [...ys, 0];
  let minY = Math.min(...candidates);
  let maxY = Math.max(...candidates);
  const pad = (maxY - minY) * 0.18 || Math.abs(maxY || 1) * 0.1;
  minY -= pad;
  maxY += pad;
  const xAt = (value) => MARGIN.left + ((value - minX) / (maxX - minX || 1)) * plotWidth;
  const yAt = (value) => MARGIN.top + (1 - (value - minY) / (maxY - minY || 1)) * plotHeight;

  for (let step = 0; step <= 4; step += 1) {
    const value = minY + ((maxY - minY) * step) / 4;
    const y = yAt(value);
    root.append(
      svg('line', {
        x1: MARGIN.left, y1: y, x2: WIDTH - MARGIN.right, y2: y,
        stroke: 'currentColor', 'stroke-opacity': 0.1, 'stroke-width': 0.6,
      }),
      svg('text', {
        x: MARGIN.left - 12, y: y + 4, 'text-anchor': 'end', 'font-size': 12,
        fill: 'currentColor', 'fill-opacity': 0.6,
        text: extrapolating ? formatNumber(value, 5) : formatNumber(value, 2),
      }),
    );
  }
  const tickStep = niceStep(maxX - minX, 6);
  for (let value = Math.ceil(minX / tickStep) * tickStep; value <= maxX + 1e-9; value += tickStep) {
    const x = xAt(value);
    root.append(
      svg('line', {
        x1: x, y1: MARGIN.top, x2: x, y2: HEIGHT - MARGIN.bottom,
        stroke: 'currentColor', 'stroke-opacity': 0.08, 'stroke-width': 0.6,
      }),
      svg('text', {
        x, y: HEIGHT - MARGIN.bottom + 24, 'text-anchor': 'middle', 'font-size': 12,
        fill: 'currentColor', 'fill-opacity': 0.65, text: formatNumber(value, 2),
      }),
    );
  }
  root.append(
    svg('text', {
      x: MARGIN.left + plotWidth / 2, y: HEIGHT - 16, 'text-anchor': 'middle',
      'font-size': 14, fill: 'currentColor', text: data.abscissa_label,
    }),
    svg('text', {
      x: 19, y: MARGIN.top + plotHeight / 2, 'text-anchor': 'middle',
      'font-size': 14, fill: 'currentColor',
      transform: `rotate(-90 19 ${MARGIN.top + plotHeight / 2})`,
      text: data.ordinate_label,
    }),
  );

  if (extrapolating) {
    // The fitted line, and the intercept it is drawn to reach.
    root.append(
      svg('line', {
        x1: xAt(0), y1: yAt(data.line_intercept),
        x2: xAt(maxX), y2: yAt(data.line_intercept + data.line_slope * maxX),
        stroke: '#dc2626', 'stroke-width': 1.8,
      }),
      svg('line', {
        x1: MARGIN.left, y1: yAt(data.a), x2: WIDTH - MARGIN.right, y2: yAt(data.a),
        stroke: '#dc2626', 'stroke-width': 1, 'stroke-dasharray': '5 4',
        'stroke-opacity': 0.7,
      }),
      svg('circle', {
        cx: xAt(0), cy: yAt(data.a), r: 5.5, fill: 'none',
        stroke: '#dc2626', 'stroke-width': 1.8,
      }),
      svg('text', {
        x: xAt(0) + 14, y: yAt(data.a) - 12, 'font-size': 12, fill: '#dc2626',
        text: `determined a = ${formatNumber(data.a, 6)} Å`,
      }),
    );
  } else {
    root.append(svg('line', {
      x1: MARGIN.left, y1: yAt(0), x2: WIDTH - MARGIN.right, y2: yAt(0),
      stroke: '#dc2626', 'stroke-width': 1.4, 'stroke-opacity': 0.8,
    }));
  }

  for (const [index, x] of xs.entries()) {
    root.append(svg('circle', {
      cx: xAt(x), cy: yAt(ys[index]), r: 4.5, fill: '#2563eb', 'fill-opacity': 0.85,
    }));
  }
  return root;
}

/**
 * A whole-pattern fit measures no individual peak position, so it has no
 * residual per reflection to plot. Its diagnostic is the difference curve,
 * drawn below the observed and calculated profiles on the same scale: the eye
 * reads structure there far faster than it reads an R factor.
 */
function renderLatticeProfile(data) {
  const root = svg('svg', {
    viewBox: `0 0 ${WIDTH} ${HEIGHT}`,
    preserveAspectRatio: 'xMidYMid meet',
    'aria-label': 'Observed, calculated and difference profiles of the whole-pattern fit',
  });
  const plotWidth = WIDTH - MARGIN.left - MARGIN.right;
  // The difference curve gets the bottom fifth, on the same intensity scale as
  // the profiles above it, so its size is honestly comparable with theirs.
  const profileHeight = (HEIGHT - MARGIN.top - MARGIN.bottom) * 0.76;
  const differenceTop = MARGIN.top + profileHeight + 26;
  const differenceHeight = HEIGHT - MARGIN.bottom - differenceTop;

  const xs = data.abscissa;
  const minX = xs[0];
  const maxX = xs[xs.length - 1];
  const ceiling = Math.max(...data.ordinate, ...data.calculated) || 1;
  const xAt = (value) => MARGIN.left + ((value - minX) / (maxX - minX || 1)) * plotWidth;
  const yAt = (value) => MARGIN.top + (1 - value / ceiling) * profileHeight;
  const dAt = (value) => differenceTop + differenceHeight / 2 - (value / ceiling) * profileHeight;

  for (let step = 0; step <= 4; step += 1) {
    const value = (ceiling * step) / 4;
    const y = yAt(value);
    root.append(
      svg('line', {
        x1: MARGIN.left, y1: y, x2: WIDTH - MARGIN.right, y2: y,
        stroke: 'currentColor', 'stroke-opacity': step === 0 ? 0.4 : 0.08,
        'stroke-width': step === 0 ? 1 : 0.6,
      }),
      svg('text', {
        x: MARGIN.left - 12, y: y + 4, 'text-anchor': 'end', 'font-size': 12,
        fill: 'currentColor', 'fill-opacity': 0.6, text: formatNumber(value, 0),
      }),
    );
  }
  const tickStep = niceStep(maxX - minX, 6);
  for (let value = Math.ceil(minX / tickStep) * tickStep; value <= maxX; value += tickStep) {
    root.append(svg('text', {
      x: xAt(value), y: HEIGHT - MARGIN.bottom + 24, 'text-anchor': 'middle',
      'font-size': 12, fill: 'currentColor', 'fill-opacity': 0.65,
      text: formatNumber(value, 0),
    }));
  }
  root.append(
    svg('text', {
      x: MARGIN.left + plotWidth / 2, y: HEIGHT - 16, 'text-anchor': 'middle',
      'font-size': 14, fill: 'currentColor', text: data.abscissa_label,
    }),
    svg('text', {
      x: 19, y: MARGIN.top + profileHeight / 2, 'text-anchor': 'middle',
      'font-size': 14, fill: 'currentColor',
      transform: `rotate(-90 19 ${MARGIN.top + profileHeight / 2})`,
      text: data.ordinate_label,
    }),
    svg('line', {
      x1: MARGIN.left, y1: dAt(0), x2: WIDTH - MARGIN.right, y2: dAt(0),
      stroke: 'currentColor', 'stroke-opacity': 0.35, 'stroke-width': 1,
    }),
    svg('text', {
      x: MARGIN.left + 6, y: differenceTop + 12, 'font-size': 12,
      fill: '#7c3aed', text: 'observed − calculated, same scale',
    }),
  );

  const path = (values, project) => values
    .map((value, index) => `${index === 0 ? 'M' : 'L'}${xAt(xs[index]).toFixed(2)} `
      + `${project(value).toFixed(2)}`)
    .join(' ');
  root.append(
    svg('path', {
      d: path(data.ordinate, yAt), fill: 'none', stroke: '#94a3b8', 'stroke-width': 1,
    }),
    svg('path', {
      d: path(data.calculated, yAt), fill: 'none', stroke: '#2563eb', 'stroke-width': 1.5,
    }),
    svg('path', {
      d: path(data.difference, dAt), fill: 'none', stroke: '#7c3aed', 'stroke-width': 1,
    }),
  );
  return root;
}

function renderWilliamsonHall(data) {
  const root = svg('svg', {
    viewBox: `0 0 ${WIDTH} ${HEIGHT}`,
    preserveAspectRatio: 'xMidYMid meet',
    'aria-label': 'Williamson-Hall plot',
  });
  const plotWidth = WIDTH - MARGIN.left - MARGIN.right;
  const plotHeight = HEIGHT - MARGIN.top - MARGIN.bottom;
  // The abscissa starts at zero because the intercept *is* the answer: a plot
  // cropped to the data would hide the quantity being read off it.
  const maxX = Math.max(...data.abscissa) * 1.08;
  // The ordinate is read on a common power of ten, stated once in the axis
  // label (β cos θ / 10⁻³ rad), so every tick is a short plain number rather
  // than "9.57e-3". The range keeps zero in view, and extends below it when a
  // fit has an unphysical negative intercept, so that case is seen, not hidden.
  const top = Math.max(...data.ordinate, data.intercept, 0);
  const bottom = Math.min(...data.ordinate, data.intercept, 0);
  const power = top > 0 ? Math.floor(Math.log10(top)) : 0;
  const scale = 10 ** power;
  const yStep = niceStep((top - bottom) / scale * 1.1, 5);
  const minY = Math.floor(bottom / scale / yStep) * yStep * scale;
  const maxY = Math.ceil((top / scale) * 1.1 / yStep) * yStep * scale;
  const xAt = (value) => MARGIN.left + (value / maxX) * plotWidth;
  const yAt = (value) => MARGIN.top + (1 - (value - minY) / (maxY - minY)) * plotHeight;

  for (let tick = minY / scale; tick <= maxY / scale + 1e-9; tick += yStep) {
    const value = tick * scale;
    const y = yAt(value);
    const isZero = Math.abs(tick) < yStep * 1e-6;
    root.append(
      svg('line', {
        x1: MARGIN.left, y1: y, x2: WIDTH - MARGIN.right, y2: y,
        stroke: 'currentColor', 'stroke-opacity': isZero ? 0.5 : 0.1,
        'stroke-width': isZero ? 1 : 0.6,
      }),
      svg('text', {
        x: MARGIN.left - 12, y: y + 4, 'text-anchor': 'end', 'font-size': 12,
        fill: 'currentColor', 'fill-opacity': 0.6,
        text: isZero ? '0' : formatNumber(Number(tick.toFixed(6))),
      }),
    );
  }
  const tickStep = niceStep(maxX, 6);
  for (let value = 0; value <= maxX + 1e-9; value += tickStep) {
    const x = xAt(value);
    root.append(
      svg('line', {
        x1: x, y1: MARGIN.top, x2: x, y2: HEIGHT - MARGIN.bottom,
        stroke: 'currentColor', 'stroke-opacity': 0.08, 'stroke-width': 0.6,
      }),
      svg('text', {
        x, y: HEIGHT - MARGIN.bottom + 24, 'text-anchor': 'middle', 'font-size': 12,
        fill: 'currentColor', 'fill-opacity': 0.65, text: formatNumber(value, 2),
      }),
    );
  }
  root.append(
    svg('text', {
      x: MARGIN.left + plotWidth / 2, y: HEIGHT - 16, 'text-anchor': 'middle',
      'font-size': 14, fill: 'currentColor', text: '4 sin θ',
    }),
    svg('text', {
      x: 19, y: MARGIN.top + plotHeight / 2, 'text-anchor': 'middle',
      'font-size': 14, fill: 'currentColor',
      transform: `rotate(-90 19 ${MARGIN.top + plotHeight / 2})`,
      text: power === 0 ? 'β cos θ / rad' : `β cos θ / 10${superscript(power)} rad`,
    }),
    svg('line', {
      x1: xAt(0), y1: yAt(data.intercept),
      x2: xAt(maxX), y2: yAt(data.intercept + data.slope * maxX),
      stroke: '#dc2626', 'stroke-width': 1.8,
    }),
    svg('circle', {
      cx: xAt(0), cy: yAt(data.intercept), r: 5, fill: 'none',
      stroke: '#dc2626', 'stroke-width': 1.6,
    }),
    svg('text', {
      x: xAt(0) + 12, y: yAt(data.intercept) - 10, 'font-size': 12, fill: '#dc2626',
      text: `intercept = Kλ/D → ${formatNumber(data.crystallite_size_nm, 3)} nm`,
    }),
  );
  for (const [index, x] of data.abscissa.entries()) {
    root.append(svg('circle', {
      cx: xAt(x), cy: yAt(data.ordinate[index]), r: 4.5,
      fill: '#2563eb', 'fill-opacity': 0.85,
    }));
  }
  return root;
}

/** Guess whether a pasted stress table holds whole scans or located peaks. */
function stressTableKind(text) {
  const rows = text.split(/\r?\n/)
    .map((line) => line.split('#')[0].trim())
    .filter((line) => line && /^[-+0-9.]/.test(line))
    .map((line) => line.split(/[\s,;]+/));
  const keys = new Set(rows.map((fields) => `${fields[0]} ${fields[1]}`));
  // A scan table repeats each (phi, psi) once per measured point.
  return rows.length > 2 * keys.size && rows.every((fields) => fields.length >= 4)
    ? 'scans'
    : 'positions';
}

/** The key a measurement is named by in the exclusion list: "φ ψ" in degrees. */
function measurementKey(phi, psi) {
  const tidy = (value) => String(Number(Number(value).toFixed(4)));
  return `${tidy(phi)} ${tidy(psi)}`;
}

/** Parse "φ ψ; φ ψ" into a set of measurement keys. */
function parseMeasurementKeys(text) {
  const keys = new Set();
  for (const chunk of String(text).split(/[;\n]/)) {
    const fields = chunk.replace(/,/g, ' ').trim().split(/\s+/).filter(Boolean);
    if (fields.length === 2 && fields.every((field) => Number.isFinite(Number(field)))) {
      keys.add(measurementKey(fields[0], fields[1]));
    }
  }
  return keys;
}

function sameKeys(left, right) {
  return left.size === right.size && [...left].every((key) => right.has(key));
}

/** How far a point's deleted residual must be, in u, to be ringed as a suggested outlier. */
const OUTLIER_THRESHOLD = 3.5;

/**
 * d against sin²ψ for every azimuth of a stress result, on one axis.
 *
 * Every measurement is drawn, the excluded ones too, and each is a control:
 * clicking it (or pressing Enter on it) adds it to or removes it from the
 * exclusion list, which the analyst then refits with. The drawing never
 * refits by itself: an exclusion is a decision, and the plot shows the
 * pending selection until it is applied.
 */
function renderStress(data, { selection = new Set(), onToggle = () => {} } = {}) {
  const root = svg('svg', {
    viewBox: `0 0 ${WIDTH} ${HEIGHT}`,
    preserveAspectRatio: 'xMidYMid meet',
    'aria-label': 'Interplanar spacing against sin squared psi for each azimuth',
  });
  const plotWidth = WIDTH - MARGIN.left - MARGIN.right;
  const plotHeight = HEIGHT - MARGIN.top - MARGIN.bottom;
  let maxX = 0;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const series of data.series) {
    series.sin2psi.forEach((x, index) => {
      const d = series.d_angstrom[index];
      const u = series.d_uncertainty_angstrom[index];
      maxX = Math.max(maxX, x);
      minY = Math.min(minY, d - u);
      maxY = Math.max(maxY, d + u);
    });
    for (const d of series.tensor_d_angstrom ?? []) {
      minY = Math.min(minY, d);
      maxY = Math.max(maxY, d);
    }
  }
  maxX = maxX > 0 ? maxX * 1.05 : 1;
  const padding = (maxY - minY) * 0.08 || 1e-4;
  minY -= padding;
  maxY += padding;
  const xAt = (value) => MARGIN.left + (value / maxX) * plotWidth;
  const yAt = (value) => MARGIN.top + (1 - (value - minY) / (maxY - minY)) * plotHeight;

  for (let step = 0; step <= 4; step += 1) {
    const value = minY + ((maxY - minY) * step) / 4;
    const y = yAt(value);
    root.append(
      svg('line', {
        x1: MARGIN.left, y1: y, x2: WIDTH - MARGIN.right, y2: y,
        stroke: 'currentColor', 'stroke-opacity': step === 0 ? 0.5 : 0.1,
        'stroke-width': step === 0 ? 1 : 0.6,
      }),
      svg('text', {
        x: MARGIN.left - 12, y: y + 4, 'text-anchor': 'end', 'font-size': 12,
        fill: 'currentColor', 'fill-opacity': 0.6, text: formatNumber(value, 5),
      }),
    );
  }
  const tickStep = niceStep(maxX, 6);
  for (let value = 0; value <= maxX + 1e-9; value += tickStep) {
    const x = xAt(value);
    root.append(
      svg('line', {
        x1: x, y1: MARGIN.top, x2: x, y2: HEIGHT - MARGIN.bottom,
        stroke: 'currentColor', 'stroke-opacity': 0.08, 'stroke-width': 0.6,
      }),
      svg('text', {
        x, y: HEIGHT - MARGIN.bottom + 24, 'text-anchor': 'middle', 'font-size': 12,
        fill: 'currentColor', 'fill-opacity': 0.65, text: formatNumber(value, 2),
      }),
    );
  }
  const psi = symbolText('stress_tilt');
  const phiSymbol = symbolText('stress_azimuth');
  root.append(
    svg('text', {
      x: MARGIN.left + plotWidth / 2, y: HEIGHT - 16, 'text-anchor': 'middle',
      'font-size': 14, fill: 'currentColor', text: `sin²${psi}`,
    }),
    svg('text', {
      x: 19, y: MARGIN.top + plotHeight / 2, 'text-anchor': 'middle',
      'font-size': 14, fill: 'currentColor',
      transform: `rotate(-90 19 ${MARGIN.top + plotHeight / 2})`,
      text: 'd (Å)',
    }),
  );
  data.series.forEach((series, index) => {
    const color = AZIMUTH_COLORS[index % AZIMUTH_COLORS.length];
    if (series.slope_angstrom !== undefined) {
      const top = Math.max(...series.sin2psi);
      root.append(svg('line', {
        x1: xAt(0), y1: yAt(series.intercept_angstrom),
        x2: xAt(top), y2: yAt(series.intercept_angstrom + series.slope_angstrom * top),
        stroke: color, 'stroke-width': 1.6,
      }));
    }
    if (series.tensor_d_angstrom) {
      const points = series.grid_sin2psi
        .map((x, k) => `${xAt(x).toFixed(2)},${yAt(series.tensor_d_angstrom[k]).toFixed(2)}`);
      root.append(svg('polyline', {
        points: points.join(' '), fill: 'none', stroke: color, 'stroke-width': 1.1,
        'stroke-dasharray': '5 4', 'stroke-opacity': 0.8,
      }));
    }
    series.sin2psi.forEach((x, k) => {
      const d = series.d_angstrom[k];
      const u = series.d_uncertainty_angstrom[k];
      const phiValue = series.measured_phi_deg?.[k] ?? series.phi_deg;
      const key = measurementKey(phiValue, series.psi_deg[k]);
      const marked = selection.has(key);
      const deleted = series.deleted_residual?.[k];
      const suspect = !marked && series.included?.[k] !== false
        && Number.isFinite(deleted) && Math.abs(deleted) > OUTLIER_THRESHOLD;
      const open = series.psi_deg[k] < 0;
      const cx = xAt(x);
      const cy = yAt(d);
      const describePoint = `${phiSymbol} = ${formatNumber(phiValue, 1)}°, ${psi} = `
        + `${formatNumber(series.psi_deg[k], 2)}°, d = ${formatNumber(d, 6)} Å`
        + (Number.isFinite(deleted) ? `, deleted residual ${formatNumber(deleted, 1)}u` : '')
        + (marked ? ' — excluded; click to include' : ' — click to exclude');
      const toggle = () => onToggle(key);
      const point = svg('g', {
        class: 'stress-point',
        'data-key': key,
        'data-excluded': marked ? 'true' : 'false',
        'data-suspect': suspect ? 'true' : 'false',
        role: 'button',
        tabindex: 0,
        'aria-pressed': marked ? 'true' : 'false',
        'aria-label': describePoint,
        style: 'cursor:pointer',
        onclick: toggle,
        onkeydown: (event) => {
          if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            toggle();
          }
        },
      }, [svg('title', { text: describePoint })]);
      point.append(svg('line', {
        x1: cx, y1: yAt(d - u), x2: cx, y2: yAt(d + u),
        stroke: marked ? '#dc2626' : color, 'stroke-width': 1,
        'stroke-opacity': marked ? 0.5 : 1,
      }));
      if (marked) {
        point.append(
          svg('line', { x1: cx - 5.5, y1: cy - 5.5, x2: cx + 5.5, y2: cy + 5.5,
            stroke: '#dc2626', 'stroke-width': 2.2 }),
          svg('line', { x1: cx - 5.5, y1: cy + 5.5, x2: cx + 5.5, y2: cy - 5.5,
            stroke: '#dc2626', 'stroke-width': 2.2 }),
        );
      } else {
        point.append(svg('circle', {
          cx, cy, r: 4.5,
          fill: open ? 'white' : color, stroke: color, 'stroke-width': 1.5,
        }));
      }
      if (suspect) {
        point.append(svg('circle', {
          cx, cy, r: 9, fill: 'none', stroke: '#dc2626', 'stroke-width': 1.6,
        }));
      }
      // A generous transparent target: a 4.5-pixel dot is hard to hit.
      point.append(svg('circle', { cx, cy, r: 11, fill: 'transparent' }));
      root.append(point);
    });
  });
  return root;
}

/** Invert `transformedIntensity`, so a transformed axis can still be labelled. */
function inverseIntensity(value, mode) {
  const safe = Math.max(0, Math.min(1, Number(value) || 0));
  if (mode === 'sqrt') return safe * safe;
  if (mode === 'log') return ((10 ** (2 * safe)) - 1) / 99;
  return safe;
}

/** An integer as Unicode superscript digits, with a true superscript minus. */
function superscript(value) {
  const digits = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
  return [...String(value)].map((character) => digits[character] ?? character).join('');
}

function niceStep(range, targetTicks) {
  const rough = range / targetTicks;
  const power = 10 ** Math.floor(Math.log10(Math.max(rough, 1e-9)));
  const fraction = rough / power;
  if (fraction <= 1) return power;
  if (fraction <= 2) return 2 * power;
  if (fraction <= 5) return 5 * power;
  return 10 * power;
}

function nearestIndex(values, target) {
  let low = 0;
  let high = values.length - 1;
  while (low < high) {
    const middle = Math.floor((low + high) / 2);
    if (values[middle] < target) low = middle + 1;
    else high = middle;
  }
  if (low > 0 && Math.abs(values[low - 1] - target) < Math.abs(values[low] - target)) {
    return low - 1;
  }
  return low;
}
