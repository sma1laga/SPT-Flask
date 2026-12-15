/* Convolution Explorer: numerical model and browser UI.
 * Array coordinates are column, row (i to the right, j downwards).
 * Convolution uses floating-point values; quantization is display-only.
 */
(function () {
  'use strict';

  const SPEEDS = [1, 4, 16, 64, 256, 1024, 4096, 16384, 65536];
  const MIN_DIVISOR = 1e-6;
  const MAX_NUMBER = 1e6;

  function paddingIndex(index, length, mode) {
    if (index >= 0 && index < length) return index;
    if (mode === 'zero') return -1;
    if (mode === 'replicate') return Math.min(length - 1, Math.max(0, index));
    // Reflection without edge repetition. A length-one axis is constant.
    if (length === 1) return 0;
    const period = 2 * (length - 1);
    const folded = ((index % period) + period) % period;
    return folded < length ? folded : period - folded;
  }

  function sample(image, width, height, x, y, padding) {
    const sx = paddingIndex(x, width, padding);
    const sy = paddingIndex(y, height, padding);
    return sx < 0 || sy < 0 ? 0 : image[sy * width + sx];
  }

  function binomial(order) {
    const row = [1];
    for (let i = 1; i <= order; i++) row.push(row[i - 1] * (order - i + 1) / i);
    return row;
  }

  function preset(name, size) {
    const radius = (size - 1) / 2;
    const center = radius * size + radius;
    const weights = new Array(size * size).fill(0);
    let divisor = 1;
    if (name === 'box') {
      weights.fill(1);
      divisor = size * size;
    } else if (name === 'gaussian') {
      const smooth = binomial(size - 1);
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) weights[y * size + x] = smooth[y] * smooth[x];
      }
      divisor = weights.reduce((sum, value) => sum + value, 0);
    } else if (name === 'horizontal' || name === 'vertical') {
      // A centered first difference convolved with a shorter binomial row.
      // At size 3 this is exactly a Sobel kernel in convolution convention.
      const smooth = binomial(size - 1);
      const shorter = binomial(size - 3);
      const derivative = Array.from({ length: size }, (_, i) =>
        (shorter[i] || 0) - (shorter[i - 2] || 0));
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          weights[y * size + x] = name === 'horizontal'
            ? derivative[y] * smooth[x] : smooth[y] * derivative[x];
        }
      }
      // Unit positive-lobe sum gives a +/-255 bound for an 8-bit image.
      divisor = weights.reduce((sum, value) => sum + Math.max(0, value), 0);
    } else if (name === 'laplace' || name === 'sharpen') {
      // Negative discrete Laplacian: second-order central differences (3x3),
      // or fourth-order five-point central differences along both axes (5x5).
      if (size === 3) {
        weights[center] = 4;
        for (const offset of [-size, -1, 1, size]) weights[center + offset] = -1;
      } else {
        divisor = 12;
        weights[center] = 60;
        for (const offset of [-size, -1, 1, size]) weights[center + offset] = -16;
        for (const offset of [-2 * size, -2, 2, 2 * size]) weights[center + offset] = 1;
      }
      if (name === 'sharpen') weights[center] += divisor; // identity minus Laplacian
    } else if (name === 'emboss') {
      // Identity plus the original directional derivative. For 5x5, smooth
      // only the derivative with the normalized 3x3 binomial kernel.
      const derivative = [-2, -1, 0, -1, 0, 1, 0, 1, 2];
      if (size === 3) {
        derivative.forEach((value, i) => { weights[i] = value; });
      } else {
        const smooth = [1, 2, 1];
        divisor = 16;
        for (let j = 0; j < 3; j++) for (let i = 0; i < 3; i++) {
          for (let n = 0; n < 3; n++) for (let m = 0; m < 3; m++) {
            weights[(j + n) * size + i + m] += derivative[j * 3 + i] * smooth[n] * smooth[m];
          }
        }
      }
      weights[center] += divisor;
    } else {
      weights[center] = 1;
    }
    return { weights, divisor };
  }

  function resizeKernel(weights, oldSize, newSize) {
    const result = new Array(newSize * newSize).fill(0);
    const shift = (newSize - oldSize) / 2;
    for (let y = 0; y < oldSize; y++) {
      for (let x = 0; x < oldSize; x++) {
        const nx = x + shift, ny = y + shift;
        if (nx >= 0 && nx < newSize && ny >= 0 && ny < newSize) {
          result[ny * newSize + nx] = weights[y * oldSize + x];
        }
      }
    }
    return result;
  }

  function appliedWeights(weights, divisor) {
    return Float64Array.from(weights, (_, i) => weights[weights.length - 1 - i] / divisor);
  }

  function sumAt(image, width, height, x, y, effective, size, padding) {
    const radius = (size - 1) / 2;
    let sum = 0;
    for (let j = 0; j < size; j++) {
      for (let i = 0; i < size; i++) {
        sum += effective[j * size + i] * sample(image, width, height,
          x + i - radius, y + j - radius, padding);
      }
    }
    return sum;
  }

  function filterImage(image, width, height, effective, size, padding) {
    const raw = new Float64Array(width * height);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        raw[y * width + x] = sumAt(image, width, height, x, y, effective, size, padding);
      }
    }
    return raw;
  }

  function convolveImage(image, width, height, weights, divisor, size, padding) {
    // Accumulate numerator products before division, matching the displayed
    // equation and avoiding premature rounding at half-integer intensities.
    return filterImage(image, width, height, appliedWeights(weights, 1), size, padding)
      .map(value => value / divisor);
  }

  function displayValue(raw) {
    return Math.max(0, Math.min(255, Math.round(raw)));
  }

  function isPhoto(name) {
    return name === 'rocky' || name === 'achilles';
  }

  function imageResolution(name, level) {
    return (isPhoto(name) ? 64 : 16) * (level === 'high' ? 4 : 1);
  }

  // CommonJS export permits numerical regression tests without a browser.
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { paddingIndex, sample, preset, resizeKernel, appliedWeights,
      sumAt, filterImage, convolveImage, displayValue, imageResolution };
  }
  if (typeof document === 'undefined') return;

  function initialize() {
    const root = document.getElementById('ke-demo');
    if (!root) return;
    const $ = name => root.querySelector('#ke-' + name);
    const input = $('input'), output = $('output');
    const inputOverlay = $('input-overlay'), outputOverlay = $('output-overlay');
    const inputContext = input.getContext('2d', { willReadFrequently: true });
    const outputContext = output.getContext('2d');
    const overlays = [inputOverlay, outputOverlay].map(canvas => canvas.getContext('2d'));
    const state = {
      width: 0, height: 0, image: null, raw: null, rendered: null, visible: null,
      size: 3, weights: [], divisor: 1, effective: null,
      preset: 'gaussian', lastPreset: 'gaussian', revealed: 0,
      pinned: 0, locked: false, inspected: -1, hover: null, term: 0, cells: {},
      playing: false, raf: null, lastTime: null, carry: 0, loading: false, loadId: 0
    };
    // The base template loads MathJax asynchronously. Render a readable
    // mathematical fallback immediately; typeset the settled equation with
    // TeX once MathJax is ready. Never queue TeX jobs for animation frames.
    let mathReady = false, mathTimer = null;
    function mathNumber(value) {
      const [mantissa, exponent] = String(value === 0 ? 0 : value).split('e');
      return exponent === undefined ? mantissa : `${mantissa}\\times10^{${Number(exponent)}}`;
    }
    function fallbackNumber(value) {
      const [mantissa, exponent] = String(value === 0 ? 0 : value).split('e');
      return mantissa.replace('-', '−') + (exponent === undefined ? '' : ` × 10<sup>${Number(exponent)}</sup>`);
    }
    const fraction = (a, b) => `<span class="ke-math-fraction"><span>${a}</span><span>${b}</span></span>`;
    function setMath(host, tex, fallback) {
      if (host.dataset.tex === tex) return;
      host.dataset.tex = tex;
      delete host.dataset.typeset;
      // All interpolated content comes from validated finite numeric values.
      host.innerHTML = fallback;
    }
    function renderEquation() {
      clearTimeout(mathTimer);
      if (!mathReady || state.playing) return;
      mathTimer = setTimeout(() => {
        if (state.playing) return;
        const pending = Array.from(root.querySelectorAll('.ke-equation .ke-math[data-tex]'))
          .filter(host => host.dataset.typeset !== host.dataset.tex);
        if (!pending.length) return;
        try {
          const mj = window.MathJax;
          const convert = mj.tex2chtml || mj.tex2svg;
          const rendered = pending.map(host => convert.call(mj, host.dataset.tex, { display: false }));
          if (mj.tex2chtml) {
            const sheet = mj.chtmlStylesheet();
            if (!sheet.isConnected) document.head.append(sheet);
          }
          pending.forEach((host, i) => {
            host.replaceChildren(rendered[i]);
            host.dataset.typeset = host.dataset.tex;
          });
        } catch (error) {
          // Keep the immediate fallback if MathJax is unavailable or fails.
          console.warn('Convolution Explorer equation typesetting:', error);
        }
      }, 80);
    }
    function connectMathJax() {
      const ready = () => {
        const mj = window.MathJax;
        if (!mj || !mj.startup || !mj.startup.promise) return;
        mj.startup.promise.then(() => {
          mathReady = typeof mj.tex2chtml === 'function' || typeof mj.tex2svg === 'function';
          renderEquation();
        }).catch(() => {});
      };
      const attach = () => {
        const script = document.getElementById('MathJax-script');
        if (script) script.addEventListener('load', ready, { once: true });
        ready();
      };
      // The base registers its loader on window; our initialization on
      // document may run first during the same DOMContentLoaded event.
      if (!document.getElementById('MathJax-script')) {
        window.addEventListener('DOMContentLoaded', attach, { once: true });
      }
      attach();
    }
    const fmt = value => {
      if (Object.is(value, -0) || value === 0) return '0';
      if (Math.abs(value) >= 1e5 || Math.abs(value) < 1e-3) return value.toExponential(2);
      return Number(value.toPrecision(5)).toString();
    };
    // Matrix labels are compact, but the term inspector and title retain
    // the full underlying numerical value.
    function matrixLabel(value) {
      const limit = state.size === 5 ? 7 : 10;
      if (value === 0) return '0';
      for (let precision = 5; precision >= 1; precision--) {
        const decimal = String(Number(value.toPrecision(precision)));
        if (decimal.length <= limit) return decimal;
        const scientific = value.toExponential(precision - 1).replace('e+', 'e');
        if (scientific.length <= limit) return scientific;
      }
      return value.toExponential(0).replace('e+', 'e');
    }
    function createNumber(parent) {
      const span = document.createElement('span');
      span.className = 'ke-number';
      parent.append(span);
      return span;
    }
    function showNumber(span, label) {
      const text = String(label);
      span.textContent = text;
      span.style.setProperty('--ke-chars', Math.max(1, text.length));
    }
    const gray = value => `rgb(${value},${value},${value})`;
    const xy = index => [index % state.width, Math.floor(index / state.width)];
    const count = () => state.width * state.height;

    function setError(name, message) {
      const target = $(name);
      target.textContent = message;
      target.hidden = !message;
    }

    function setControls() {
      const ready = !state.loading && !!state.image;
      $('play').disabled = !ready;
      $('step').disabled = !ready || state.revealed >= count();
      $('reset').disabled = !ready;
      $('all').disabled = !ready || state.revealed >= count();
      $('seek').disabled = !ready;
      $('play').textContent = state.playing ? '❚❚ Pause'
        : state.revealed === count() && ready ? '▶ Replay' : '▶ Play';
      $('play').setAttribute('aria-pressed', String(state.playing));
    }

    function stop() {
      if (state.raf !== null) cancelAnimationFrame(state.raf);
      state.raf = null;
      state.playing = false;
      state.lastTime = null;
      state.carry = 0;
      setControls();
    }

    function updateKernelSummary() {
      for (const prefix of ['', 'editor-']) {
        const label = fmt(state.divisor);
        $(`${prefix}factor-value`).textContent = label;
        $(`${prefix}factor`).style.setProperty('--ke-divisor-chars', label.length);
        $(`${prefix}factor`).title = `1 / ${state.divisor}`;
      }
    }

    // Keep kernel weights blue/orange and distinguish products with teal/purple.
    function tint(cell, value, maximum, product = false) {
      const strength = Math.min(1, Math.abs(value) / maximum);
      const rgb = product ? (value > 0 ? '25,145,111' : '153,65,161')
        : (value > 0 ? '39,108,193' : '204,97,35');
      cell.style.backgroundColor = value === 0 ? 'var(--ke-soft)'
        : `rgba(${rgb},${0.13 + 0.60 * strength})`;
      cell.style.color = 'var(--ke-text)';
    }

    function fitEditorValue(field) {
      field.style.setProperty('--ke-editor-chars', Math.max(1, field.value.length));
      field.title = field.value;
    }

    function colorEditor() {
      const maximum = Math.max(...state.weights.map(Math.abs)) || 1;
      Array.from($('weights').children).forEach((field, i) => tint(field, state.weights[i], maximum));
    }

    function makeEditor() {
      const grid = $('weights');
      grid.replaceChildren();
      grid.style.setProperty('--ke-n', state.size);
      state.weights.forEach((value, i) => {
        const field = document.createElement('input');
        field.type = 'number';
        field.step = 'any';
        field.min = -MAX_NUMBER;
        field.max = MAX_NUMBER;
        field.value = value;
        fitEditorValue(field);
        field.addEventListener('input', () => fitEditorValue(field));
        const radius = (state.size - 1) / 2;
        field.setAttribute('aria-label', `Kernel weight h[${i % state.size - radius}, ${Math.floor(i / state.size) - radius}]`);
        field.addEventListener('change', () => {
          const parsed = field.valueAsNumber;
          if (!Number.isFinite(parsed) || Math.abs(parsed) > MAX_NUMBER) {
            field.value = state.weights[i];
            fitEditorValue(field);
            setError('kernel-error', 'Enter a finite weight between −1,000,000 and 1,000,000.');
            return;
          }
          if (parsed === state.weights[i]) return;
          state.weights[i] = parsed;
          makeCustom();
          setError('kernel-error', '');
          recompute();
        });
        grid.append(field);
      });
      $('divisor').value = state.divisor;
      colorEditor();
    }

    function makeCustom() {
      state.preset = 'custom';
      $('filter').value = 'custom';
    }

    function makeInspector() {
      state.cells = {};
      const size = state.size;
      state.term = Math.min(state.term, size * size - 1);
      for (const name of ['patch', 'applied', 'products']) {
        const matrix = $(name);
        matrix.replaceChildren();
        matrix.style.setProperty('--ke-n', size);
        state.cells[name] = Array.from({ length: size * size }, (_, i) => {
          const cell = document.createElement('button');
          cell.type = 'button';
          cell.className = 'ke-cell';
          cell.number = createNumber(cell);
          bindTerm(cell, i);
          matrix.append(cell);
          return cell;
        });
      }
      const terms = $('terms');
      terms.replaceChildren();
      state.equationTerms = Array.from({ length: size * size }, (_, i) => {
        const group = document.createElement('span');
        group.className = 'ke-term-group';
        if (i) {
          const plus = document.createElement('span');
          plus.className = 'ke-math ke-term-plus';
          setMath(plus, '+', '+');
          group.append(plus);
        }
        const term = document.createElement('span');
        term.className = 'ke-equation-term ke-math';
        term.tabIndex = 0;
        bindTerm(term, i);
        group.append(term);
        terms.append(group);
        return term;
      });
    }

    function setPreset(name) {
      if (name === 'custom') {
        makeCustom();
        updateKernelSummary();
        return;
      }
      const next = preset(name, state.size);
      state.preset = state.lastPreset = name;
      state.weights = next.weights;
      state.divisor = next.divisor;
      $('filter').value = name;
      makeEditor();
      setError('kernel-error', '');
      recompute();
    }

    function makeRendered() {
      state.rendered = outputContext.createImageData(state.width, state.height);
      const data = state.rendered.data;
      for (let i = 0; i < state.raw.length; i++) {
        const v = displayValue(state.raw[i]);
        const offset = 4 * i;
        data[offset] = data[offset + 1] = data[offset + 2] = v;
        data[offset + 3] = 255;
      }
      state.visible = outputContext.createImageData(state.width, state.height);
    }

    function reveal(end, force = false) {
      if (!state.rendered) return;
      end = Math.max(0, Math.min(count(), Math.floor(end)));
      if (force || end < state.revealed) {
        state.visible.data.fill(0);
        state.visible.data.set(state.rendered.data.subarray(0, end * 4));
      } else if (end > state.revealed) {
        state.visible.data.set(state.rendered.data.subarray(state.revealed * 4, end * 4), state.revealed * 4);
      }
      state.revealed = end;
      outputContext.putImageData(state.visible, 0, 0);
      $('seek').value = end;
      setControls();
    }

    function recompute() {
      stop();
      state.hover = null;
      state.effective = appliedWeights(state.weights, state.divisor);
      updateKernelSummary();
      colorEditor();
      if (!state.image || state.loading) return;
      state.raw = convolveImage(state.image, state.width, state.height, state.weights,
        state.divisor, state.size, $('padding').value);
      makeRendered();
      reveal(state.revealed, true);
      inspect(state.pinned, true);
    }

    function drawSelection(index) {
      const [x, y] = xy(index);
      const radius = (state.size - 1) / 2;
      for (let i = 0; i < overlays.length; i++) {
        const context = overlays[i];
        const canvas = context.canvas;
        context.setTransform(1, 0, 0, 1, 0, 0);
        context.clearRect(0, 0, canvas.width, canvas.height);
        const sx = canvas.width / state.width, sy = canvas.height / state.height;
        context.setTransform(sx, 0, 0, sy, 0, 0);
        const cssWidth = canvas.getBoundingClientRect().width || state.width;
        const line = Math.max(0.12, Math.min(0.55, 1.7 * state.width / cssWidth));
        context.lineWidth = line;
        if (i === 0) {
          // Canvas clips the portion outside the original image. The numerical
          // neighborhood below explicitly shows those padded samples.
          context.strokeStyle = '#ffbf00';
          context.fillStyle = 'rgba(255,191,0,0.12)';
          context.fillRect(x - radius, y - radius, state.size, state.size);
          context.strokeRect(x - radius + line / 2, y - radius + line / 2,
            state.size - line, state.size - line);
        }
        context.strokeStyle = '#00a6e2';
        context.strokeRect(x + line / 2, y + line / 2, 1 - line, 1 - line);
      }
    }

    function termInfo(index, mode) {
      const [x, y] = xy(state.inspected);
      const radius = (state.size - 1) / 2;
      const px = x + index % state.size - radius;
      const py = y + Math.floor(index / state.size) - radius;
      const sx = paddingIndex(px, state.width, mode);
      const sy = paddingIndex(py, state.height, mode);
      const outside = px < 0 || px >= state.width || py < 0 || py >= state.height;
      const value = sx < 0 || sy < 0 ? 0 : state.image[sy * state.width + sx];
      return { px, py, sx, sy, outside, value, weight: state.effective[index] };
    }

    function sourceDescription(term) {
      if (!term.outside) return `x[${term.px}, ${term.py}]`;
      if (term.sx < 0 || term.sy < 0) return `x_ext[${term.px}, ${term.py}] = 0 (zero padding)`;
      return `x_ext[${term.px}, ${term.py}] = x[${term.sx}, ${term.sy}] (padded)`;
    }

    function numeratorAt(index) {
      return state.weights[state.weights.length - 1 - index];
    }

    function bindTerm(element, index) {
      element.addEventListener('pointerenter', () => selectTerm(index));
      element.addEventListener('focus', () => selectTerm(index));
      element.addEventListener('click', () => selectTerm(index));
    }

    function selectTerm(index) {
      state.term = index;
      if (!state.image || state.loading || state.inspected < 0) return;
      for (const cells of Object.values(state.cells)) {
        cells.forEach((cell, i) => cell.classList.toggle('ke-active', i === index));
      }
      state.equationTerms.forEach((term, i) => term.classList.toggle('ke-active', i === index));
    }

    function inspect(index, force = false) {
      if (!state.image || !state.raw || state.loading) return;
      index = Math.max(0, Math.min(count() - 1, index));
      if (index === state.inspected && !force) return;
      state.inspected = index;
      const [x, y] = xy(index);
      $('position').textContent = `[${x}, ${y}]`;
      drawSelection(index);
      const padding = $('padding').value;
      const maxWeight = Math.max(...Array.from(state.effective, Math.abs)) || 1;
      const maxProduct = 255 * maxWeight;
      for (let i = 0; i < state.effective.length; i++) {
        const term = termInfo(i, padding);
        const patchCell = state.cells.patch[i];
        showNumber(patchCell.number, term.value);
        patchCell.style.backgroundColor = gray(term.value);
        patchCell.style.color = term.value < 118 ? '#fff' : '#111';
        patchCell.classList.toggle('ke-padded', term.outside);
        patchCell.title = `${sourceDescription(term)}: ${term.value}`;
        patchCell.setAttribute('aria-label', patchCell.title);
        const weightCell = state.cells.applied[i];
        showNumber(weightCell.number, matrixLabel(numeratorAt(i)));
        const radius = (state.size - 1) / 2;
        const m = i % state.size - radius, n = Math.floor(i / state.size) - radius;
        weightCell.title = `h[${-m}, ${-n}] = ${numeratorAt(i)}; effective coefficient: ${term.weight}`;
        weightCell.setAttribute('aria-label', weightCell.title);
        const numerator = numeratorAt(i);
        const equationTerm = state.equationTerms[i];
        // Use the unnormalized numerator here; D is applied outside the sum.
        const weightTex = mathNumber(numerator), weightHtml = fallbackNumber(numerator);
        setMath(equationTerm,
          `${mathNumber(term.value)}\\times ${numerator < 0 ? `(${weightTex})` : weightTex}`,
          `${fallbackNumber(term.value)} × ${numerator < 0 ? `(${weightHtml})` : weightHtml}`);
        equationTerm.title = `${term.value} × ${numerator} = ${term.value * numerator}`;
        const product = term.value * term.weight;
        const productCell = state.cells.products[i];
        showNumber(productCell.number, matrixLabel(product));
        productCell.title = `${term.value} × ${term.weight} = ${product}`;
        productCell.setAttribute('aria-label', productCell.title);
        tint(weightCell, term.weight, maxWeight);
        tint(productCell, product, maxProduct, true);
      }
      const result = state.raw[index];
      const displayed = displayValue(result);
      const rawLabel = fmt(result);
      const exactRaw = Number(rawLabel) === result;
      const divisor = mathNumber(state.divisor), divisorHtml = fallbackNumber(state.divisor);
      setMath($('equation-prefix'), `y[${x},${y}]=\\frac{1}{${divisor}}(`,
        `y[${x}, ${y}] = ${fraction('1', divisorHtml)} (`);
      setMath($('equation-suffix'), `)${exactRaw ? '=' : '\\approx'}${mathNumber(Number(rawLabel))}`,
        `) ${exactRaw ? '=' : '≈'} ${fallbackNumber(Number(rawLabel))}`);
      $('equation-suffix').title = String(result);
      setMath($('displayed-result'), `\\hat y[${x},${y}]=${displayed}`, `ŷ[${x}, ${y}] = ${displayed}`);
      renderEquation();
      selectTerm(state.term);
    }

    function setLocked(locked) {
      state.locked = locked;
      $('selection-status').textContent = locked
        ? 'Selection Locked · Click Either Image to Unlock'
        : 'Click Either Image to Lock Selection';
    }

    function pin(index) {
      stop();
      state.hover = null;
      state.pinned = Math.max(0, Math.min(count() - 1, index));
      inspect(state.pinned, true);
    }

    function resetProgress() {
      stop();
      state.hover = null;
      state.pinned = 0;
      setLocked(false);
      reveal(0, true);
      inspect(0, true);
    }

    function frame(time) {
      if (!state.playing) return;
      if (state.lastTime === null) state.lastTime = time;
      const elapsed = Math.min(0.1, Math.max(0, (time - state.lastTime) / 1000));
      state.lastTime = time;
      state.carry += elapsed * SPEEDS[+$('speed').value];
      const pixels = Math.floor(state.carry);
      state.carry -= pixels;
      if (pixels > 0) {
        reveal(Math.min(count(), state.revealed + pixels));
        state.pinned = state.revealed - 1;
        inspect(state.pinned, true);
      }
      if (state.revealed >= count()) {
        stop();
        inspect(state.pinned, true);
      } else {
        state.raf = requestAnimationFrame(frame);
      }
    }

    function start() {
      if (!state.image || state.loading) return;
      if (state.playing) {
        stop();
        inspect(state.pinned, true);
        return;
      }
      if (state.revealed === count()) resetProgress();
      setLocked(false);
      state.hover = null;
      state.playing = true;
      state.lastTime = null;
      state.carry = 0;
      state.pinned = Math.max(0, state.revealed - 1);
      inspect(state.pinned, true);
      setControls();
      state.raf = requestAnimationFrame(frame);
    }

    function syntheticImage(name, size) {
      const image = new Uint8Array(size * size);
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          const u = (x + .5) / size, v = (y + .5) / size;
          let value = 128;
          if (name === 'shapes') {
            value = 44;
            if (u > .12 && u < .46 && v > .13 && v < .47) value = 220;
            if ((u - .73) ** 2 + (v - .32) ** 2 < .17 ** 2) value = 158;
            if (v > .62 && v < .86 && u > .09 && u < .91) value = Math.round(50 + 190 * u);
            if (u > .52 && u < .59 && v > .53 && v < .95) value = 245;
          } else if (name === 'step') {
            value = (u < .5 ? 20 : 120) + (v < .5 ? 0 : 100);
          } else if (name === 'impulse') {
            value = x === Math.floor(size / 2) && y === Math.floor(size / 2) ? 255 : 0;
          } else if (name === 'checker') {
            value = (Math.floor(u * 8) + Math.floor(v * 8)) % 2 ? 230 : 25;
          }
          image[y * size + x] = value;
        }
      }
      return image;
    }

    function buildFaq() {
      // Small, deterministic illustrations, computed with the very same presets,
      // padding and display functions as the interactive explorer.
      function element(tag, className, content) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (content !== undefined) node.textContent = content;
        return node;
      }
      function thumbnail(values, size, label) {
        const figure = element('figure', 'ke-faq-thumb');
        const canvas = element('canvas');
        canvas.width = canvas.height = size;
        canvas.setAttribute('role', 'img');
        canvas.setAttribute('aria-label', label);
        const context = canvas.getContext('2d');
        const pixels = context.createImageData(size, size);
        for (let i = 0; i < values.length; i++) {
          const v = displayValue(values[i]);
          pixels.data.set([v, v, v, 255], i * 4);
        }
        context.putImageData(pixels, 0, 0);
        figure.append(canvas, element('figcaption', '', label));
        return figure;
      }
      function diagram(values, size, padded = false) {
        const grid = element('div', 'ke-faq-matrix');
        grid.style.setProperty('--ke-n', size);
        values.forEach((value, i) => {
          const x = i % size, y = Math.floor(i / size);
          const cell = element('span', 'ke-faq-cell', String(value));
          if (padded) {
            const inside = x > 0 && x < size - 1 && y > 0 && y < size - 1;
            cell.classList.toggle('ke-faq-padded', !inside);
            if (inside) {
              cell.style.borderTopWidth = y === 1 ? '2px' : '1px';
              cell.style.borderBottomWidth = y === size - 2 ? '2px' : '1px';
              cell.style.borderLeftWidth = x === 1 ? '2px' : '1px';
              cell.style.borderRightWidth = x === size - 2 ? '2px' : '1px';
            }
          } else if (typeof value === 'number' && value !== 0) {
            cell.classList.add(value > 0 ? 'ke-faq-positive' : 'ke-faq-negative');
          }
          grid.append(cell);
        });
        return grid;
      }
      const entries = [
        ['identity', 'Identity', 'shapes', 'Copies each pixel unchanged. Used as a reference and for checking alignment.', 'Select any image and verify that the input and result match.'],
        ['box', 'Box Blur', 'checker', 'A uniform neighborhood average. Used for simple smoothing and noise reduction.', 'Increase kernel size on Checkerboard to see more mixing across the edges.'],
        ['gaussian', 'Gaussian Blur', 'checker', 'A binomial approximation to Gaussian smoothing, giving nearby pixels greater weight. Used for noise reduction and pre-processing before edge detection.', 'Compare with Box Blur at the same size on Checkerboard or Rocky.'],
        ['horizontal', 'Horizontal Edges', 'step', 'A Sobel derivative along j with smoothing along i. Used to find horizontal intensity boundaries.', 'Choose Steps and switch to Vertical Edges; only the matching boundary responds.'],
        ['vertical', 'Vertical Edges', 'step', 'A Sobel derivative along i with smoothing along j. Used to detect vertical boundaries in images.', 'Choose Steps and inspect the vertical boundary. Negate the weights to reverse the response polarity; negative values are clipped to black.'],
        ['sharpen', 'Sharpen', 'shapes', 'The identity minus the discrete Laplacian emphasizes local changes. The 5 × 5 preset uses a higher-order central difference. Used to enhance image detail; it can also amplify noise.', 'Select Rocky to examine enhanced texture and clipping near strong edges.'],
        ['laplace', 'Laplacian', 'shapes', 'A negative discrete Laplacian (second difference). The 3 × 3 preset uses nearest neighbors; 5 × 5 uses a fourth-order central difference along both axes. Detects rapid spatial intensity changes in any direction; used for edge detection and sharpening.', 'Compare with a directional filter on Shapes; a flat interior has zero response.'],
        ['emboss', 'Emboss', 'checker', 'An asymmetric, unit-sum kernel creates directional relief. The 5 × 5 preset smooths the directional derivative over a wider neighborhood. Used for stylized shading and texture effects.', 'Choose Checkerboard and inspect the raw response along a boundary. Negative values are clipped to black.'],
        ['custom', 'Custom Kernel', 'shapes', 'User-defined weights and divisor; this example is a one-pixel shift. Useful for designing and testing spatial filters.', 'Set one off-center coefficient to 1, all others to 0, and D = 1. Move the nonzero weight to the opposite side to reverse the shift.']
      ];
      const imageLabels = { shapes: 'Shapes', checker: 'Checkerboard', step: 'Steps' };
      const examples = $('faq-filters');
      for (const [name, title, imageName, description, experiment] of entries) {
        const article = element('article', 'ke-faq-filter');
        article.append(element('h3', '', title), element('p', '', description));
        const { weights, divisor } = name === 'custom'
          ? { weights: [0,0,0,0,0,1,0,0,0], divisor: 1 } : preset(name, 3);
        const size = 64;
        const image = syntheticImage(imageName, size);
        const result = convolveImage(image, size, size, weights, divisor, 3, 'reflect');
        const visuals = element('div', 'ke-faq-filter-visuals');
        const kernel = element('figure', 'ke-faq-kernel');
        const kernelRow = element('div', 'ke-faq-kernel-row');
        kernelRow.append(element('span', 'ke-faq-factor', `1/${divisor}`), diagram(weights, 3));
        kernel.append(kernelRow, element('figcaption', '', 'Stored Kernel'));
        visuals.append(kernel, thumbnail(image, size, `Input: ${imageLabels[imageName]}`),
          thumbnail(result, size, 'Filtered Image'));
        const suggestion = element('p', 'ke-faq-try');
        suggestion.append(element('strong', '', 'Try It: '), document.createTextNode(experiment));
        article.append(visuals, suggestion);
        examples.append(article);
      }
      const rotation = $('faq-rotation');
      const emboss = preset('emboss', 3).weights;
      for (const [label, weights] of [['Stored Kernel', emboss], ['Flipped Kernel', [...emboss].reverse()]]) {
        const figure = element('figure');
        figure.append(diagram(weights, 3), element('figcaption', '', label));
        rotation.append(figure);
      }
      const padding = $('faq-padding');
      const original = ['A','B','C','D','E','F','G','H','I'];
      for (const [mode, label] of [['zero','Zero'],['reflect','Reflection'],['replicate','Replication']]) {
        const values = Array.from({length: 25}, (_, i) => {
          const x = paddingIndex(i % 5 - 1, 3, mode), y = paddingIndex(Math.floor(i / 5) - 1, 3, mode);
          return x < 0 || y < 0 ? '0' : original[y * 3 + x];
        });
        const figure = element('figure');
        figure.append(diagram(values, 5, true), element('figcaption', '', label));
        padding.append(figure);
      }
      buildMappingPlot();
    }

    function buildMappingPlot() {
      // Actual clipped/rounded transfer function, with one horizontal segment per integer level.
      const ns = 'http://www.w3.org/2000/svg';
      const svg = document.createElementNS(ns, 'svg');
      svg.setAttribute('viewBox', '0 0 640 290');
      svg.setAttribute('role', 'img');
      svg.setAttribute('aria-label', 'Clipping and quantization: output is zero below zero, rises in unit steps and saturates at 255');
      const xMin = -32, xMax = 287, yMin = -12, yMax = 267;
      const left = 54, top = 14, width = 568, height = 224;
      const X = v => left + (v - xMin) / (xMax - xMin) * width;
      const Y = v => top + (yMax - v) / (yMax - yMin) * height;
      function add(tag, attrs, content) {
        const node = document.createElementNS(ns, tag);
        for (const [key, val] of Object.entries(attrs)) node.setAttribute(key, val);
        if (content !== undefined) node.textContent = content;
        svg.append(node);
        return node;
      }
      for (const v of [-32, 0, 64, 128, 192, 255, 287]) {
        add('line', { x1: X(v), x2: X(v), y1: top, y2: top + height, class: 'ke-plot-grid' });
        add('text', { x: X(v), y: top + height + 18, 'text-anchor': 'middle' }, v);
      }
      for (const v of [0, 64, 128, 192, 255]) {
        add('line', { x1: left, x2: left + width, y1: Y(v), y2: Y(v), class: 'ke-plot-grid' });
        add('text', { x: left - 6, y: Y(v) + 4, 'text-anchor': 'end' }, v);
      }
      add('path', { d: `M${left},${top}V${top + height}H${left + width}`, class: 'ke-plot-axis' });
      add('text', { x: left + width / 2, y: 279, 'text-anchor': 'middle' }, 'Raw Result y');
      add('text', { transform: 'translate(15 126) rotate(-90)', 'text-anchor': 'middle' }, 'Displayed Intensity ŷ');
      let path = '';
      for (let v = 0; v <= 255; v++) {
        const a = v === 0 ? xMin : v - .5;
        const b = v === 255 ? xMax : v + .5;
        path += `M${X(a)},${Y(v)}H${X(b)}`;
      }
      add('path', { d: path, class: 'ke-plot-curve' });
      $('faq-clipping-plot').append(svg);
    }

    function setImage(image, width, height) {
      state.width = width;
      state.height = height;
      state.image = image;
      state.loading = false;
      state.revealed = 0;
      state.pinned = 0;
      setLocked(false);
      state.hover = null;
      state.inspected = -1;
      for (const canvas of [input, output]) {
        canvas.width = width;
        canvas.height = height;
        const stack = canvas.parentElement;
        // Fit the frame itself to the image, rather than letterboxing a square.
        stack.parentElement.style.width = `${100 * Math.min(1, width / height)}%`;
        stack.style.aspectRatio = `${width} / ${height}`;
      }
      // High-resolution overlay preserves the thin outlines on zoomed pixels.
      const factor = Math.max(1, Math.ceil(768 / Math.max(width, height)));
      for (const canvas of [inputOverlay, outputOverlay]) {
        canvas.width = width * factor;
        canvas.height = height * factor;
      }
      const inputData = inputContext.createImageData(width, height);
      for (let i = 0; i < image.length; i++) {
        const offset = 4 * i;
        inputData.data[offset] = inputData.data[offset + 1] = inputData.data[offset + 2] = image[i];
        inputData.data[offset + 3] = 255;
      }
      inputContext.putImageData(inputData, 0, 0);
      $('seek').max = count();
      recompute();
    }

    function updateResolutionLabels(choice) {
      for (const option of $('resolution').options) {
        option.textContent = `${option.value === 'low' ? 'Low' : 'High'} (${imageResolution(choice, option.value)} px)`;
      }
    }

    function loadImage() {
      stop();
      const id = ++state.loadId;
      const choice = $('image').value;
      const level = $('resolution').value;
      const resolution = imageResolution(choice, level);
      updateResolutionLabels(choice);
      state.loading = true;
      setControls();
      setError('error', '');
      if (!isPhoto(choice)) {
        setImage(syntheticImage(choice, resolution), resolution, resolution);
        return;
      }
      const photo = new Image();
      photo.onload = () => {
        if (id !== state.loadId) return;
        try {
          const scale = resolution / Math.max(photo.naturalWidth, photo.naturalHeight);
          const width = Math.max(1, Math.round(photo.naturalWidth * scale));
          const height = Math.max(1, Math.round(photo.naturalHeight * scale));
          const scratch = document.createElement('canvas');
          scratch.width = width; scratch.height = height;
          const context = scratch.getContext('2d');
          context.fillStyle = '#fff';
          context.fillRect(0, 0, width, height);
          context.drawImage(photo, 0, 0, width, height);
          const pixels = context.getImageData(0, 0, width, height).data;
          const image = Uint8Array.from({ length: width * height }, (_, i) =>
            Math.round(.299 * pixels[4 * i] + .587 * pixels[4 * i + 1] + .114 * pixels[4 * i + 2]));
          setImage(image, width, height);
        } catch (error) {
          fallback();
        }
      };
      function fallback() {
        if (id !== state.loadId) return;
        $('image').value = 'shapes';
        setError('error', 'The selected photo could not be loaded. Shapes are shown instead.');
        const fallbackResolution = imageResolution('shapes', level);
        updateResolutionLabels('shapes');
        setImage(syntheticImage('shapes', fallbackResolution), fallbackResolution, fallbackResolution);
      }
      photo.onerror = fallback;
      photo.src = root.dataset[choice];
    }

    function pointerIndex(canvas, event) {
      const rect = canvas.getBoundingClientRect();
      const x = Math.max(0, Math.min(state.width - 1, Math.floor((event.clientX - rect.left) * state.width / rect.width)));
      const y = Math.max(0, Math.min(state.height - 1, Math.floor((event.clientY - rect.top) * state.height / rect.height)));
      return y * state.width + x;
    }

    $('filter').addEventListener('change', () => setPreset($('filter').value));
    $('size').addEventListener('change', () => {
      const oldSize = state.size;
      state.size = +$('size').value;
      makeInspector();
      if (state.preset === 'custom') {
        state.weights = resizeKernel(state.weights, oldSize, state.size);
        makeEditor();
        recompute();
      } else setPreset(state.preset);
    });
    $('divisor').addEventListener('change', () => {
      const value = $('divisor').valueAsNumber;
      if (!Number.isFinite(value) || value < MIN_DIVISOR || value > MAX_NUMBER) {
        $('divisor').value = state.divisor;
        setError('kernel-error', 'Enter a positive divisor between 0.000001 and 1,000,000.');
        return;
      }
      if (value === state.divisor) return;
      state.divisor = value;
      makeCustom();
      setError('kernel-error', '');
      recompute();
    });
    $('normalize').addEventListener('click', () => {
      const sum = state.weights.reduce((a, b) => a + b, 0);
      if (sum < MIN_DIVISOR || sum > MAX_NUMBER) {
        setError('kernel-error', 'Normalization needs a positive sum within the divisor range. Zero-sum edge filters should not be normalized this way.');
        return;
      }
      state.divisor = sum;
      $('divisor').value = sum;
      makeCustom();
      setError('kernel-error', '');
      recompute();
    });
    $('restore').addEventListener('click', () => setPreset(state.lastPreset));
    $('padding').addEventListener('change', recompute);
    for (const name of ['image', 'resolution']) $(name).addEventListener('change', loadImage);
    $('play').addEventListener('click', start);
    $('step').addEventListener('click', () => {
      stop();
      if (state.revealed < count()) {
        reveal(state.revealed + 1);
        pin(state.revealed - 1);
      }
    });
    $('reset').addEventListener('click', resetProgress);
    $('all').addEventListener('click', () => {
      stop(); reveal(count()); pin(state.pinned);
    });
    $('seek').addEventListener('input', () => {
      stop(); reveal(+$('seek').value); pin(Math.max(0, state.revealed - 1));
    });


    for (const canvas of [input, output]) {
      canvas.addEventListener('pointermove', event => {
        if (state.playing || state.locked || state.loading || !state.image || event.pointerType === 'touch') return;
        const index = pointerIndex(canvas, event);
        if (state.hover === index) return;
        state.hover = index;
        inspect(index, true);
      });
      canvas.addEventListener('pointerleave', () => {
        if (state.locked || state.hover === null) return;
        state.hover = null;
        inspect(state.pinned, true);
      });
      canvas.addEventListener('click', event => {
        if (state.loading || !state.image) return;
        const wasLocked = state.locked;
        pin(pointerIndex(canvas, event));
        setLocked(!wasLocked);
      });
      canvas.addEventListener('keydown', event => {
        const moves = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
        if (!moves[event.key] || state.loading || !state.image) return;
        event.preventDefault();
        const [x, y] = xy(state.inspected), [dx, dy] = moves[event.key];
        setLocked(true);
        pin(Math.min(state.height - 1, Math.max(0, y + dy)) * state.width + Math.min(state.width - 1, Math.max(0, x + dx)));
      });
    }
    window.addEventListener('resize', () => {
      if (state.image && !state.loading && state.inspected >= 0) drawSelection(state.inspected);
    });
    connectMathJax();
    buildFaq();
    makeInspector();
    setPreset($('filter').value);
    loadImage();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', initialize, { once: true });
  else initialize();
})();
