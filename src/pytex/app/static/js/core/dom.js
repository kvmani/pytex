/**
 * Element construction without a framework and without innerHTML.
 *
 * Every node in this application is built here. Nothing is ever assembled from
 * a template string, because service results carry user-supplied phase names
 * and file names, and a single forgotten escape in a template would put them
 * into the document as markup. Building nodes and setting `textContent` makes
 * that class of mistake unavailable rather than merely discouraged.
 */

/**
 * Create an element.
 *
 * @param {string} tag - Tag name, optionally with `.class` suffixes: `div.card.wide`.
 * @param {object} [attrs] - Attributes. `text` sets textContent; `dataset` sets
 *   data attributes; anything starting with `on` binds a listener; `null` and
 *   `undefined` values are skipped so callers can pass optional attributes.
 * @param {(Node|string|null|undefined|Array)[]} [children] - Appended in order.
 * @returns {HTMLElement}
 */
export function el(tag, attrs = {}, children = []) {
  const [name, ...classes] = tag.split('.');
  const node = document.createElement(name);
  if (classes.length) node.className = classes.join(' ');

  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === 'text') {
      node.textContent = String(value);
    } else if (key === 'class') {
      node.className = node.className ? `${node.className} ${value}` : String(value);
    } else if (key === 'dataset') {
      for (const [dataKey, dataValue] of Object.entries(value)) {
        if (dataValue !== null && dataValue !== undefined) node.dataset[dataKey] = String(dataValue);
      }
    } else if (key.startsWith('on') && typeof value === 'function') {
      node.addEventListener(key.slice(2).toLowerCase(), value);
    } else if (value === true) {
      node.setAttribute(key, '');
    } else {
      node.setAttribute(key, String(value));
    }
  }

  append(node, children);
  return node;
}

/** Create an SVG element. SVG needs its own namespace; `el` would produce an inert node. */
export function svg(tag, attrs = {}, children = []) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === 'text') node.textContent = String(value);
    else if (key.startsWith('on') && typeof value === 'function') {
      node.addEventListener(key.slice(2).toLowerCase(), value);
    } else node.setAttribute(key, String(value));
  }
  append(node, children);
  return node;
}

/** Append children, flattening arrays and skipping empty values. */
export function append(parent, children) {
  const list = Array.isArray(children) ? children : [children];
  for (const child of list) {
    if (child === null || child === undefined || child === false) continue;
    if (Array.isArray(child)) append(parent, child);
    else parent.append(typeof child === 'string' ? document.createTextNode(child) : child);
  }
  return parent;
}

/** Remove every child of a node. */
export function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
  return node;
}

/** Replace a node's children in one step. */
export function replace(node, children) {
  return append(clear(node), children);
}

/**
 * Render a restricted subset of Markdown as elements.
 *
 * Help text is authored in Python docstrings and is Markdown-flavoured. Rather
 * than ship a parser, this handles exactly what the help strings use: blank-line
 * paragraphs, `-` bullet lists, `**bold**`, `*italic*` and `` `code` ``. Anything
 * else renders as literal text, which is the safe failure.
 *
 * @param {string} text
 * @returns {HTMLElement[]}
 */
export function markdown(text) {
  const blocks = String(text ?? '').split(/\n{2,}/);
  const nodes = [];
  for (const block of blocks) {
    const lines = block.split('\n');
    if (lines.every((line) => /^\s*[-*]\s+/.test(line)) && lines.length) {
      nodes.push(el('ul', {}, lines.map((line) => el('li', {}, inline(line.replace(/^\s*[-*]\s+/, ''))))));
    } else {
      nodes.push(el('p', {}, inline(block.replace(/\n/g, ' '))));
    }
  }
  return nodes;
}

function inline(text) {
  const nodes = [];
  const pattern = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/g;
  let index = 0;
  for (const match of text.matchAll(pattern)) {
    if (match.index > index) nodes.push(...richText(text.slice(index, match.index)));
    const token = match[0];
    if (token.startsWith('**')) nodes.push(el('strong', {}, richText(token.slice(2, -2))));
    else if (token.startsWith('`')) nodes.push(el('code', { text: token.slice(1, -1) }));
    else nodes.push(el('em', {}, richText(token.slice(1, -1))));
    index = match.index + token.length;
  }
  if (index < text.length) nodes.push(...richText(text.slice(index)));
  return nodes;
}

/** U+0305 COMBINING OVERLINE, as `pytex.core.notation` writes a negative index. */
const OVERLINE = '\u0305';
const BARRED_RUN = /(?:[0-9A-Za-z]\u0305)+/g;

/**
 * Text with every overbarred index drawn reliably.
 *
 * `pytex.core.notation` writes a negative Miller index as digits each followed
 * by U+0305 COMBINING OVERLINE — the only way plain text can carry the bar. How
 * well a font places that mark varies: interface fonts commonly draw it
 * half a digit to the right, so [1̄11] reads as a bar between two digits. Each
 * barred run becomes a `span.ovl` holding the bare digits, and the stylesheet
 * draws the bar over exactly those digits in any font. The overline character
 * is kept in the span's `data-text` and in its accessible label, so a screen
 * reader still announces a barred index and nothing is lost on copy through
 * the export, which is written from the result rather than from the page.
 *
 * @param {string} text
 * @returns {(string|HTMLElement)[]} Strings and spans, ready for `append`.
 */
export function richText(text) {
  const source = readerText(text);
  if (!source.includes(OVERLINE)) return [source];
  const nodes = [];
  let index = 0;
  for (const match of source.matchAll(BARRED_RUN)) {
    if (match.index > index) nodes.push(source.slice(index, match.index));
    const digits = match[0].replaceAll(OVERLINE, '');
    nodes.push(el('span.ovl', { text: digits, title: `bar ${digits}`, dataset: { text: match[0] } }));
    index = match.index + match[0].length;
  }
  if (index < source.length) nodes.push(source.slice(index));
  return nodes;
}

const SUPERSCRIPT = {
  '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹',
  '-': '⁻', '+': '',
};

const EXPONENT_NUMBER = /(?<![\w.#])(\d+(?:\.\d+)?)[eE]([-+]?)(\d+)(?![\w.])/g;

/**
 * Prose with every exponent literal written as a power of ten: `4.3e-6` reads
 * `4.3 × 10⁻⁶`. Mirrors `reader_text` in `pytex.app.results`, which does the
 * same for text written in Python; this covers what a panel writes itself.
 *
 * @param {string} text
 * @returns {string}
 */
export function readerText(text) {
  return String(text ?? '').replace(EXPONENT_NUMBER, (match, mantissa, sign, digits) => {
    const exponent = Number(digits);
    if (exponent === 0 && sign !== '-') return mantissa;
    const power = `${sign === '-' ? '⁻' : ''}${[...String(exponent)].map((d) => SUPERSCRIPT[d]).join('')}`;
    return mantissa === '1' ? `10${power}` : `${mantissa} × 10${power}`;
  });
}

/**
 * A number for a reader: as `formatNumber`, but a power of ten is written as
 * one, `6.8368 × 10⁻⁵` rather than the programmer's `6.8368e-5`.
 *
 * Kept apart from `formatNumber` on purpose: that one also fills input boxes,
 * whose value must parse back as a number. This one is for results only.
 *
 * @param {*} value
 * @param {number} [digits]
 * @returns {string}
 */
export function displayNumber(value, digits) {
  const text = formatNumber(value, digits);
  const match = /^(-?[0-9.]+)e([+-]?)([0-9]+)$/.exec(text);
  if (!match) return text;
  const [, mantissa, sign, exponent] = match;
  const power = `${sign === '-' ? '⁻' : ''}${[...exponent].map((digit) => SUPERSCRIPT[digit]).join('')}`;
  const cleaned = mantissa.includes('.') ? mantissa.replace(/\.?0+$/, '') : mantissa;
  return cleaned === '1' ? `10${power}` : `${cleaned} × 10${power}`;
}

/**
 * A value with its unit, spaced as SI writes it: a space before a unit symbol,
 * none before the plane-angle signs °, ′ and ″, and none before %.
 *
 * @param {string} value - Already formatted.
 * @param {string|null|undefined} units
 * @returns {string}
 */
export function withUnits(value, units) {
  if (!units) return value;
  if (value === '—') return value;
  return /^[°′″%]/.test(units) ? `${value}${units}` : `${value} ${units}`;
}

/**
 * Format a number for display.
 *
 * Fixed decimals when the column declares them, otherwise a general format that
 * neither prints sixteen digits of float noise nor silently rounds away a small
 * but meaningful residual — which is exactly the case for an
 * orientation-relationship deviation of a hundredth of a degree.
 */
export function formatNumber(value, digits) {
  if (value === null || value === undefined || value === '') return '—';
  if (typeof value === 'boolean') return value ? 'yes' : 'no';
  const number = Number(value);
  if (!Number.isFinite(number)) return '—';
  if (Number.isInteger(number) && digits === undefined) return String(number);
  if (digits !== undefined) return number.toFixed(digits);
  const magnitude = Math.abs(number);
  if (magnitude !== 0 && (magnitude < 1e-3 || magnitude >= 1e6)) return number.toExponential(4);
  // Trailing zeros are stripped only after a decimal point: 120000.4 is
  // "120000" at six figures, and stripping its zeros would print "12".
  const text = number.toPrecision(6);
  return text.includes('.') && !text.includes('e') ? text.replace(/\.?0+$/, '') : text;
}
