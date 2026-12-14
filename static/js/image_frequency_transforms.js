(() => {
  const el = id => document.getElementById(`ift-${id}`);
  const canvas = el('mask');
  let size = Number(el('size').value), mask, cursor = [0, 0], timer, version = 0, busy = false, pending = false;
  function selectSquare(length) {
    mask = Array.from({length: size}, (_, y) => Array.from({length: size}, (_, x) =>
      Number(x < length && y < length)));
    drawMask();
  }
  function preset(kind) {
    selectSquare({all: size, dc: 1, low: size / 4, none: 0}[kind]);
  }
  // Render the separable cosine basis locally; no server request on hover.
  const basis = el('basis'), basisCtx = basis.getContext('2d');
  const editor = el('mask-editor'), overview = el('editor-overview'), detail = el('editor-detail');
  const detailSize = 16;
  let atlas, atlasSize = 0, hovered = null, region = [0, 0];
  const blockPreview = el('block-preview');
  const coefficientPreview = el('coefficient-preview'), reconstructionPreview = el('reconstruction-preview');
  let blockHovered = null, renderedDctSize = 0, blockSelection = null;
  document.body.append(basis, blockPreview);
  function configureMask() {
    el('enlarge-mask').hidden = size <= 16;
    el('mask-help').textContent = size <= 16 ? 'Click a cell to toggle' : 'Click to enlarge and edit';
    hideBasis();
  }
  function cosine(index, pixel) {
    return Math.cos(Math.PI * (2 * pixel + 1) * index / (2 * size));
  }
  function drawBasis(context, u, v, left, top, width) {
    const step = width / size;
    for (let y = 0; y < size; y++) {
      const cy = cosine(u, y);
      for (let x = 0; x < size; x++) {
        const gray = Math.round(127.5 * (1 + cy * cosine(v, x)));
        context.fillStyle = `rgb(${gray},${gray},${gray})`;
        context.fillRect(left + Math.floor(x * step), top + Math.floor(y * step),
          Math.floor((x + 1) * step) - Math.floor(x * step),
          Math.floor((y + 1) * step) - Math.floor(y * step));
      }
    }
  }
  function previewBasis(x, y) {
    // One pixel per sample, enlarged by CSS for small blocks.
    if (basis.width !== size) basis.width = basis.height = size;
    const pixels = basisCtx.createImageData(size, size);
    const horizontal = Array.from({length: size}, (_, k) => cosine(x, k));
    const vertical = Array.from({length: size}, (_, k) => cosine(y, k));
    for (let row = 0; row < size; row++) for (let col = 0; col < size; col++) {
      const gray = Math.round(127.5 * (1 + vertical[row] * horizontal[col]));
      const i = 4 * (row * size + col);
      pixels.data[i] = pixels.data[i+1] = pixels.data[i+2] = gray;
      pixels.data[i+3] = 255;
    }
    basisCtx.putImageData(pixels, 0, 0);
  }
  function hideBasis() {
    hovered = null;
    basis.hidden = true;
  }
  function positionPreview(preview, clientX, clientY) {
    const scale = Math.min(160, window.innerWidth * .4, window.innerHeight * .4) / Math.max(preview.width, preview.height);
    preview.style.width = `${preview.width * scale}px`;
    preview.style.height = `${preview.height * scale}px`;
    preview.hidden = false;
    const gap = 14, margin = 8;
    const w = preview.offsetWidth, h = preview.offsetHeight;
    const left = clientX + gap + w <= window.innerWidth - margin ? clientX + gap : clientX - gap - w;
    const top = clientY + gap + h <= window.innerHeight - margin ? clientY + gap : clientY - gap - h;
    preview.style.left = `${Math.max(margin, left)}px`;
    preview.style.top = `${Math.max(margin, top)}px`;
  }
  function showBasis(cell, clientX, clientY) {
    if (!hovered || cell[0] !== hovered[0] || cell[1] !== hovered[1]) {
      previewBasis(...cell);
      hovered = cell;
    }
    positionPreview(basis, clientX, clientY);
  }
  function drawGrid(target, origin = [0, 0], count = size, patterns = false) {
    const ctx = target.getContext('2d'), step = target.width / count;
    const gap = Math.min(10, step / 3), border = Math.min(8, step / 5);
    // Transparent gutters use the actual panel background in either theme.
    ctx.clearRect(0, 0, target.width, target.height);
    if (patterns) {
      if (atlasSize !== size) {
        atlas = document.createElement('canvas');
        atlas.width = atlas.height = target.width;
        const atlasCtx = atlas.getContext('2d'), inset = gap / 2 + border;
        for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
          drawBasis(atlasCtx, y, x, x * step + inset, y * step + inset, step - 2 * inset);
        }
        atlasSize = size;
      }
      ctx.drawImage(atlas, 0, 0);
    }
    for (let y = 0; y < count; y++) for (let x = 0; x < count; x++) {
      const selected = mask[origin[1] + y][origin[0] + x];
      const left = x * step + gap / 2, top = y * step + gap / 2, width = step - gap;
      if (!patterns) {
        ctx.fillStyle = selected ? '#087db5' : '#c3c9cf';
        ctx.fillRect(left, top, width, width);
      } else {
        // A wide, saturated outline versus a thin neutral outline.
        ctx.strokeStyle = selected ? '#008cce' : '#737b84';
        ctx.lineWidth = selected ? border : Math.min(2, border);
        ctx.strokeRect(left + border / 2, top + border / 2, width - border, width - border);
      }
    }
    if (target === overview) {
      const tile = detailSize * step;
      ctx.strokeStyle = '#111'; ctx.lineWidth = 6;
      ctx.strokeRect(region[0] * step + 3, region[1] * step + 3, tile - 6, tile - 6);
      ctx.strokeStyle = '#ffcf33'; ctx.lineWidth = 3;
      ctx.strokeRect(region[0] * step + 3, region[1] * step + 3, tile - 6, tile - 6);
    }
    if (target !== overview && target.matches(':focus-visible')) {
      const x = cursor[0] - origin[0], y = cursor[1] - origin[1];
      if (x >= 0 && x < count && y >= 0 && y < count) {
        ctx.strokeStyle = '#ffb000'; ctx.lineWidth = Math.min(4, step / 3);
        ctx.strokeRect(x * step + gap / 2, y * step + gap / 2, step - gap, step - gap);
      }
    }
  }
  function drawMask() {
    drawGrid(canvas, [0, 0], size, size <= 16);
    if (editor.open) {
      drawGrid(overview);
      drawGrid(detail, region, detailSize);
    }
    const count = mask.reduce((sum, row) => sum + row.reduce((a, b) => a + b, 0), 0);
    // A square mask has L² entries, all within its upper-left L × L region.
    const length = Math.sqrt(count);
    const isSquare = Number.isInteger(length) && mask.every((row, y) =>
      row.every((value, x) => value === Number(x < length && y < length)));
    el('square').max = size;
    if (isSquare) el('square').value = length;
    el('square-value').textContent = isSquare ? `${length} × ${length}` : 'Custom';
    el('selection').textContent = `${count} / ${size * size} retained`;
    el('editor-selection').textContent = el('selection').textContent;
  }
  // Object-fit: contain may letterbox non-square images. Use the actual image area.
  function imageBounds(img) {
    const rect = img.getBoundingClientRect();
    const scale = Math.min(rect.width / img.naturalWidth, rect.height / img.naturalHeight);
    const width = img.naturalWidth * scale, height = img.naturalHeight * scale;
    return {left: rect.left + (rect.width - width) / 2, top: rect.top + (rect.height - height) / 2,
      width, height};
  }
  const reconstructionOverlay = el('reconstruction-overlay'), coefficientsOverlay = el('coefficients-overlay');
  function hideBlockPreview() {
    blockHovered = null;
    blockPreview.hidden = true;
    reconstructionOverlay.style.visibility = 'hidden';
    coefficientsOverlay.style.visibility = 'hidden';
  }
  function showImageRegion(img, overlay, region, left, top, width, height) {
    const area = imageBounds(img), frame = img.parentElement.getBoundingClientRect();
    Object.assign(overlay.style, {left: `${area.left - frame.left}px`, top: `${area.top - frame.top}px`,
      width: `${area.width}px`, height: `${area.height}px`});
    overlay.setAttribute('viewBox', `0 0 ${img.naturalWidth} ${img.naturalHeight}`);
    region.setAttribute('x', left); region.setAttribute('y', top);
    region.setAttribute('width', width); region.setAttribute('height', height);
    overlay.style.visibility = 'visible';
  }
  const tiledImage = el('coefficients');
  const reconstructed = el('reconstruction');
  function coefficientAt(event, img = tiledImage) {
    if (!renderedDctSize || !img.complete || !img.naturalWidth) return null;
    const rect = imageBounds(img);
    const x = (event.clientX - rect.left) / rect.width, y = (event.clientY - rect.top) / rect.height;
    if (x < 0 || x >= 1 || y < 0 || y >= 1) return null;
    return [Math.floor(x * img.naturalWidth), Math.floor(y * img.naturalHeight)];
  }
  tiledImage.addEventListener('click', event => {
    const pixel = coefficientAt(event);
    if (!pixel || !blockSelection || renderedDctSize !== size) return;
    const blockX = Math.floor(pixel[0] / size), blockY = Math.floor(pixel[1] / size);
    const columns = tiledImage.naturalWidth / size;
    const offset = (blockY * columns + blockX) * size * size;
    // NumPy packbits stores coefficients in row-major order, most significant bit first.
    mask = Array.from({length: size}, (_, y) => Array.from({length: size}, (_, x) => {
      const bit = offset + y * size + x;
      return (blockSelection.charCodeAt(bit >> 3) >> (7 - (bit & 7))) & 1;
    }));
    cursor = [0, 0];
    drawMask();
    schedule();
  });
  function positionBlockPreview(clientX, clientY) {
    blockPreview.hidden = false;
    const w = blockPreview.offsetWidth, h = blockPreview.offsetHeight, gap = 14, margin = 8;
    const left = clientX + gap + w <= window.innerWidth - margin ? clientX + gap : clientX - gap - w;
    const top = clientY + gap + h <= window.innerHeight - margin ? clientY + gap : clientY - gap - h;
    blockPreview.style.left = `${Math.max(margin, Math.min(window.innerWidth - w - margin, left))}px`;
    blockPreview.style.top = `${Math.max(margin, Math.min(window.innerHeight - h - margin, top))}px`;
  }
  function copyPatch(target, source, left, top, width, height) {
    target.width = width; target.height = height;
    target.getContext('2d').drawImage(source, left, top, width, height, 0, 0, width, height);
    const side = Math.min(128, window.innerWidth * .36, window.innerHeight * .35);
    const factor = side / Math.max(width, height);
    target.style.width = `${width * factor}px`;
    target.style.height = `${height * factor}px`;
  }
  function inspectBlock(event) {
    if (event.pointerType === 'touch' || !tiledImage.complete || !reconstructed.complete ||
        !tiledImage.naturalWidth || !reconstructed.naturalWidth) return hideBlockPreview();
    const pixel = coefficientAt(event, event.currentTarget);
    if (!pixel) return hideBlockPreview();
    const n = renderedDctSize;
    const left = Math.floor(pixel[0] / n) * n;
    const top = Math.floor(pixel[1] / n) * n;
    const w = Math.min(n, reconstructed.naturalWidth - left);
    const h = Math.min(n, reconstructed.naturalHeight - top);
    if (w <= 0 || h <= 0) return hideBlockPreview();
    if (!blockHovered || blockHovered[0] !== left || blockHovered[1] !== top) {
      copyPatch(coefficientPreview, tiledImage, left, top, n, n);
      copyPatch(reconstructionPreview, reconstructed, left, top, w, h);
      blockHovered = [left, top];
    }
    showImageRegion(tiledImage, coefficientsOverlay, el('coefficients-block'), left, top, n, n);
    showImageRegion(reconstructed, reconstructionOverlay, el('reconstruction-block'), left, top, w, h);
    positionBlockPreview(event.clientX, event.clientY);
  }
  for (const img of [tiledImage, reconstructed]) {
    img.addEventListener('pointermove', inspectBlock);
    img.addEventListener('pointerleave', hideBlockPreview);
  }
  window.addEventListener('resize', hideBlockPreview);
  window.addEventListener('scroll', hideBlockPreview, true);
  const graph = el('energy'), overlay = el('spectrum-overlay');
  let energySamples = null;
  function drawEnergy(original, processed) {
    energySamples = {original, processed};
    overlay.style.visibility = 'hidden';
    // Use the smaller DC fraction so neither curve is clipped.
    const dc = Math.min(original[0], processed[0]);
    const bottom = dc >= 1 - 1e-10 ? 0.99 : dc;
    const y = v => 200 - 180 * (v - bottom) / (1 - bottom);
    const path = values => values.map((v, i) => `${48 + 470 * i / (values.length - 1)},${y(v)}`).join(' ');
    const ticks = Array.from({length: 5}, (_, i) => bottom + (1 - bottom) * i / 4);
    graph.innerHTML = `<rect x="48" y="20" width="470" height="180" fill="transparent"/><g stroke="currentColor" fill="none"><path d="M48 20V200H518"/>${ticks.map(v => `<path d="M48 ${y(v)}H518" opacity=".12"/>`).join('')}<polyline points="${path(original)}" stroke-width="2"/><polyline points="${path(processed)}" stroke-width="2" stroke-dasharray="6 4"/><line id="ift-energy-guide" y1="20" y2="200" stroke="#e49a00" stroke-width="1.5" visibility="hidden"/></g><g fill="currentColor" font-size="12" text-anchor="end">${ticks.map(v => `<text x="43" y="${y(v)+4}">${(100*v).toFixed(1)}%</text>`).join('')}</g><g fill="currentColor" font-size="13"><text x="44" y="218">0</text><text x="505" y="218">1</text><text x="283" y="235" text-anchor="middle">Growing Square Width</text><text id="ift-energy-readout" x="518" y="14" text-anchor="end" font-size="11"></text></g>`;
  }
  graph.addEventListener('pointermove', event => {
    if (!energySamples) return;
    const matrix = graph.getScreenCTM();
    if (!matrix) return;
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
    const samples = energySamples.processed;
    const index = Math.round(Math.max(0, Math.min(1, (point.x - 48) / 470)) * (samples.length - 1));
    const r = index * (1 / (samples.length - 1));
    const guide = el('energy-guide');
    guide.setAttribute('x1', 48 + 470 * r);
    guide.setAttribute('x2', 48 + 470 * r);
    guide.setAttribute('visibility', 'visible');
    el('energy-readout').textContent = `Width ${(100*r).toFixed(0)}% · Energy ${(100*samples[index]).toFixed(2)}%`;
    const img = el('spectrum'), w = img.naturalWidth, h = img.naturalHeight;
    if (!w || !h) return;
    const cx = Math.floor(w / 2), cy = Math.floor(h / 2);
    // Match the exact inclusive FFT-bin region used by energy_curve.
    const halfWidth = center => {
      const denominator = Math.max(center, 1);
      let d = Math.floor(r * denominator);
      if ((d + 1) / denominator <= r) d++;
      if (d / denominator > r) d--;
      return d;
    };
    const dx = halfWidth(cx), dy = halfWidth(cy);
    const left = Math.max(0, cx - dx), top = Math.max(0, cy - dy);
    showImageRegion(img, overlay, el('spectrum-square'), left, top,
      Math.min(w, cx + dx + 1) - left, Math.min(h, cy + dy + 1) - top);
  });
  graph.addEventListener('pointerleave', () => {
    overlay.style.visibility = 'hidden';
    if (energySamples) {
      el('energy-guide').setAttribute('visibility', 'hidden');
      el('energy-readout').textContent = '';
    }
  });
  const cache = new Map();
  const CACHE_LIMIT = 16;
  function getPayload() {
    const mode = el('mode').value;
    const payload = {image: el('image').value, mode};
    if (mode === 'dft') Object.assign(payload, {noise: Number(el('noise').value), blur: Number(el('blur').value)});
    else Object.assign(payload, {block_size: size, mask});
    return payload;
  }
  function renderResult(mode, data) {
    if (mode === 'dft') {
      for (const [id, key] of Object.entries({original:'original', processed:'processed', 'original-spectrum':'original_spectrum', spectrum:'spectrum'})) el(id).src = data[key];
      drawEnergy(data.original_energy, data.energy);
    } else {
      for (const [id, key] of Object.entries({'dct-original':'original', coefficients:'coefficients', 'frequency-energy':'frequency_energy', reconstruction:'reconstruction'})) el(id).src = data[key];
      blockSelection = atob(data.block_selection);
      // Both decoded images must belong to this result before inspection is enabled.
      renderedDctSize = 0;
      hideBlockPreview();
      const renderedVersion = version, resultSize = size;
      Promise.all([tiledImage.decode(), reconstructed.decode()]).then(() => {
        if (renderedVersion === version && el('mode').value === 'dct') renderedDctSize = resultSize;
      }).catch(() => { /* An interrupted image load is superseded by the next result. */ });
      el('retained').textContent = `${(100 * data.retained_energy).toFixed(2)}%`;
      el('psnr').textContent = data.psnr === null ? '∞ dB' : `${data.psnr.toFixed(2)} dB`;
    }
    el('status').textContent = '';
  }
  function showCached(payload, key) {
    if (!cache.has(key)) return false;
    const data = cache.get(key);
    cache.delete(key);
    cache.set(key, data);
    renderResult(payload.mode, data);
    return true;
  }
  function schedule() {
    renderedDctSize = 0;
    hideBlockPreview();
    clearTimeout(timer);
    version++;
    pending = false;
    const payload = getPayload();
    if (showCached(payload, JSON.stringify(payload))) return;
    el('status').textContent = 'Updating…';
    timer = setTimeout(() => { pending = true; update(); }, 150);
  }
  async function update() {
    if (busy || !pending) return;
    pending = false;
    const current = version, payload = getPayload();
    const key = JSON.stringify(payload);
    if (showCached(payload, key)) return;
    busy = true;
    try {
      const response = await fetch(document.querySelector('.image-transforms').dataset.updateUrl, {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: key
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'Update failed');
      cache.set(key, data);
      if (cache.size > CACHE_LIMIT) cache.delete(cache.keys().next().value);
      if (current === version || key === JSON.stringify(getPayload())) {
        renderResult(payload.mode, data);
      }
    } catch (error) {
      if (current === version) el('status').textContent = error.message;
    } finally {
      busy = false;
      if (pending) update();
    }
  }
  el('mode').addEventListener('change', () => {
    const dft = el('mode').value === 'dft';
    hideBasis();
    overlay.style.visibility = 'hidden';
    el('dft').hidden = el('dft-controls').hidden = !dft;
    el('dct').hidden = el('dct-controls').hidden = dft;
    schedule();
  });
  el('image').addEventListener('change', schedule);
  for (const name of ['noise', 'blur']) el(name).addEventListener('input', () => {
    el(`${name}-value`).textContent = el(name).value; schedule();
  });
  el('square').addEventListener('input', () => { selectSquare(Number(el('square').value)); schedule(); });
  el('size').addEventListener('change', () => { size = Number(el('size').value); cursor = [0, 0]; configureMask(); preset('all'); schedule(); });
  for (const kind of ['all', 'dc', 'low', 'none']) el(kind).addEventListener('click', () => { preset(kind); schedule(); });
  function toggle() { mask[cursor[1]][cursor[0]] ^= 1; drawMask(); schedule(); }
  function cellAt(event, target = canvas, origin = [0, 0], count = size) {
    const rect = target.getBoundingClientRect();
    const index = (point, start, span) => Math.min(count - 1, Math.max(0, Math.floor((point - start) / span * count)));
    return [origin[0] + index(event.clientX, rect.left, rect.width), origin[1] + index(event.clientY, rect.top, rect.height)];
  }
  function chooseRegion(cell) {
    region = cell.map(v => Math.floor(v / detailSize) * detailSize);
    cursor = cell;
    hideBasis();
    drawMask();
  }
  function openEditor(cell = cursor) {
    if (size <= 16 || editor.open) return;
    chooseRegion(cell);
    editor.showModal();
    editor.appendChild(basis); // Native dialogs occupy the browser's top layer.
    drawMask();
    detail.focus();
  }
  el('enlarge-mask').addEventListener('click', () => openEditor());
  el('close-editor').addEventListener('click', () => editor.close());
  editor.addEventListener('close', () => {
    hideBasis();
    document.body.appendChild(basis);
    drawMask();
  });
  function bindHover(target, origin, count) {
    target.addEventListener('pointermove', event => {
      if (event.pointerType !== 'touch') showBasis(cellAt(event, target, origin(), count()), event.clientX, event.clientY);
    });
    target.addEventListener('pointerleave', hideBasis);
    target.addEventListener('blur', () => { hideBasis(); drawMask(); });
  }
  bindHover(canvas, () => [0, 0], () => size);
  bindHover(detail, () => region, () => detailSize);
  window.addEventListener('scroll', () => { hideBasis(); hideBlockPreview(); });
  window.addEventListener('resize', () => { hideBasis(); hideBlockPreview(); overlay.style.visibility = 'hidden'; });
  canvas.addEventListener('click', event => {
    cursor = cellAt(event);
    if (size > 16) openEditor(cursor);
    else toggle();
  });
  overview.addEventListener('click', event => chooseRegion(cellAt(event, overview)));
  detail.addEventListener('click', event => { cursor = cellAt(event, detail, region, detailSize); toggle(); });
  const offsets = {ArrowLeft:[-1,0], ArrowRight:[1,0], ArrowUp:[0,-1], ArrowDown:[0,1]};
  function bindKeys(target, origin, count, activate) {
    target.addEventListener('keydown', event => {
      if (event.key === ' ' || event.key === 'Enter') { event.preventDefault(); activate(); }
      else if (offsets[event.key]) {
        event.preventDefault();
        cursor = cursor.map((v, i) => Math.max(origin()[i], Math.min(origin()[i] + count() - 1, v + offsets[event.key][i])));
        drawMask();
        const rect = target.getBoundingClientRect(), step = rect.width / count();
        showBasis(cursor, rect.left + (cursor[0] - origin()[0] + .5) * step, rect.top + (cursor[1] - origin()[1] + .5) * step);
      }
    });
  }
  bindKeys(canvas, () => [0, 0], () => size, () => size > 16 ? openEditor() : toggle());
  bindKeys(detail, () => region, () => detailSize, toggle);
  overview.addEventListener('keydown', event => {
    if (!offsets[event.key]) return;
    event.preventDefault();
    chooseRegion(region.map((v, i) => Math.max(0, Math.min(size - detailSize, v + detailSize * offsets[event.key][i]))));
  });
  configureMask(); preset('all'); schedule();
})();
