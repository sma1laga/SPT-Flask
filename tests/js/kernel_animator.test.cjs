/* Run with Node.js >= 18: node --test tests/js/kernel_animator.test.cjs */
const assert = require('node:assert/strict');
const { test } = require('node:test');
const {
  paddingIndex, sample, preset, resizeKernel, appliedWeights,
  sumAt, filterImage, convolveImage, displayValue, imageResolution
} = require('../../static/js/kernel_animator.js');

const modes = ['zero', 'reflect', 'replicate'];
const approx = (actual, expected) => assert.ok(Math.abs(actual - expected) < 1e-9,
  `Expected ${expected}, got ${actual}`);

test('padding at both edges, including repeated reflections and singleton axes', () => {
  const indices = Array.from({ length: 10 }, (_, i) => i - 3);
  assert.deepEqual(indices.map(i => paddingIndex(i, 4, 'zero')), [-1, -1, -1, 0, 1, 2, 3, -1, -1, -1]);
  assert.deepEqual(indices.map(i => paddingIndex(i, 4, 'replicate')), [0, 0, 0, 0, 1, 2, 3, 3, 3, 3]);
  assert.deepEqual(indices.map(i => paddingIndex(i, 4, 'reflect')), [3, 2, 1, 0, 1, 2, 3, 2, 1, 0]);
  for (const i of [-50, -3, 0, 4, 50]) {
    assert.equal(paddingIndex(i, 1, 'reflect'), 0);
    assert.equal(paddingIndex(i, 1, 'replicate'), 0);
  }
  assert.equal(sample([10, 20, 30, 40, 50, 60], 3, 2, -1, -1, 'reflect'), 50);
  assert.equal(sample([10, 20, 30, 40, 50, 60], 3, 2, -1, -1, 'replicate'), 10);
  assert.equal(sample([10, 20, 30, 40, 50, 60], 3, 2, -1, -1, 'zero'), 0);
});

test('identity preserves every pixel, including corners, on a non-square image', () => {
  const image = [0, 7, 240, 13, 128, 255];
  for (const size of [3, 5]) {
    const { weights, divisor } = preset('identity', size);
    for (const padding of modes) {
      assert.deepEqual(Array.from(filterImage(image, 3, 2,
        appliedWeights(weights, divisor), size, padding)), image);
    }
  }
});

test('asymmetric impulse response has stored kernel orientation', () => {
  const image = new Array(25).fill(0);
  image[12] = 1;
  const kernel = [1, 2, 3, 4, 5, 6, 7, 8, 9];
  const output = filterImage(image, 5, 5, appliedWeights(kernel, 1), 3, 'zero');
  assert.deepEqual([6, 7, 8, 11, 12, 13, 16, 17, 18].map(i => output[i]), kernel);
  assert.equal(output[0], 0);
  assert.equal(output[24], 0);
});

test('corner calculation changes with padding, not interior calculation', () => {
  const image = [10, 20, 30, 40, 50, 60, 70, 80, 90];
  const { weights, divisor } = preset('box', 3);
  const kernel = appliedWeights(weights, divisor);
  approx(sumAt(image, 3, 3, 0, 0, kernel, 3, 'zero'), 120 / 9);
  approx(sumAt(image, 3, 3, 0, 0, kernel, 3, 'reflect'), 330 / 9);
  approx(sumAt(image, 3, 3, 0, 0, kernel, 3, 'replicate'), 210 / 9);
  for (const padding of modes) approx(sumAt(image, 3, 3, 1, 1, kernel, 3, padding), 50);
});

test('all normalized smoothing and sharpening kernels preserve DC with nonzero padding', () => {
  const image = new Array(6).fill(123);
  for (const size of [3, 5]) {
    for (const name of ['identity', 'box', 'gaussian', 'sharpen', 'emboss']) {
      const { weights, divisor } = preset(name, size);
      const kernel = appliedWeights(weights, divisor);
      approx(kernel.reduce((a, b) => a + b, 0), 1);
      for (const padding of ['reflect', 'replicate']) {
        filterImage(image, 3, 2, kernel, size, padding).forEach(value => approx(value, 123));
      }
    }
    for (const name of ['horizontal', 'vertical', 'laplace']) {
      const { weights, divisor } = preset(name, size);
      const kernel = appliedWeights(weights, divisor);
      approx(kernel.reduce((a, b) => a + b, 0), 0);
      filterImage(image, 3, 2, kernel, size, 'reflect').forEach(value => approx(value, 0));
    }
  }
});

test('Sobel presets detect their named edge orientation and have correct sign', () => {
  const sizeImage = 11;
  const stepX = Array.from({ length: sizeImage ** 2 }, (_, i) => i % sizeImage >= 5 ? 255 : 0);
  const stepY = Array.from({ length: sizeImage ** 2 }, (_, i) => Math.floor(i / sizeImage) >= 5 ? 255 : 0);
  for (const size of [3, 5]) {
    for (const [name, matching, orthogonal] of [['horizontal', stepY, stepX], ['vertical', stepX, stepY]]) {
      const { weights, divisor } = preset(name, size);
      const kernel = appliedWeights(weights, divisor);
      approx(sumAt(matching, sizeImage, sizeImage, 5, 5, kernel, size, 'reflect'), 255);
      approx(sumAt(orthogonal, sizeImage, sizeImage, 5, 5, kernel, size, 'reflect'), 0);
    }
  }
});

test('Gaussian binomial weights and custom kernel resize', () => {
  assert.deepEqual(preset('gaussian', 3), { weights: [1, 2, 1, 2, 4, 2, 1, 2, 1], divisor: 16 });
  const custom = [1, -2, 3, 4, 5, 6, 7, 8, 9];
  assert.deepEqual(resizeKernel(resizeKernel(custom, 3, 5), 5, 3), custom);
  assert.equal(resizeKernel(custom, 3, 5)[12], 5);
});

test('clipping and unit-step rounding including half-integers and saturation', () => {
  const values = [-300, -0.5, 0, 0.499, 0.5, 100.4, 100.5, 254.499, 254.5, 255, 255.5, 300];
  assert.deepEqual(values.map(displayValue), [0, 0, 0, 0, 1, 100, 101, 254, 255, 255, 255, 255]);
  for (let i = 0; i < 255; i++) {
    assert.equal(displayValue(i + 0.49), i);
    assert.equal(displayValue(i + 0.5), i + 1);
  }
});

test('two resolution levels follow the selected image category', () => {
  for (const photo of ['rocky', 'achilles']) {
    assert.equal(imageResolution(photo, 'low'), 64);
    assert.equal(imageResolution(photo, 'high'), 256);
  }
  for (const pattern of ['shapes', 'step', 'impulse', 'constant', 'checker']) {
    assert.equal(imageResolution(pattern, 'low'), 16);
    assert.equal(imageResolution(pattern, 'high'), 64);
  }
});

test('display mapping leaves signed and fractional raw convolution results intact', () => {
  const image = [0, 100, 255];
  const kernel = appliedWeights([0,0,0,0,-1.5,0,0,0,0], 1);
  const raw = filterImage(image, 3, 1, kernel, 3, 'reflect');
  assert.deepEqual(Array.from(raw), [0, -150, -382.5]);
  assert.deepEqual(Array.from(raw, displayValue), [0,0,0]);
  assert.deepEqual(Array.from(raw), [0, -150, -382.5]);
});


test('five-point Laplacian is fourth-order accurate and sharpen is identity minus Laplacian', () => {
  const n = 9, center = 40;
  const quadratic = Array.from({ length: n * n }, (_, i) => (i % n - 4) ** 2 + (Math.floor(i / n) - 4) ** 2);
  const quartic = Array.from({ length: n * n }, (_, i) => (i % n - 4) ** 4 + (Math.floor(i / n) - 4) ** 4);
  for (const size of [3, 5]) {
    const lap = preset('laplace', size), sharp = preset('sharpen', size);
    const run = (image, p) => convolveImage(image, n, n, p.weights, p.divisor, size, 'zero');
    approx(run(quadratic, lap)[center], -4);
    approx(run(quartic, lap)[center], size === 3 ? -4 : 0);
    const a = run(quartic, lap), b = run(quartic, sharp);
    b.forEach((v, i) => approx(v, quartic[i] + a[i]));
  }
});

test('5x5 emboss widens support without changing constant or affine response', () => {
  const n = 9, ramp = Array.from({ length: n * n }, (_, i) => 100 + i % n + Math.floor(i / n));
  for (const size of [3, 5]) {
    const p = preset('emboss', size);
    const result = convolveImage(ramp, n, n, p.weights, p.divisor, size, 'reflect');
    approx(result[40], ramp[40] - 12);
    approx(p.weights.reduce((a,b) => a+b, 0), p.divisor);
  }
  const { weights } = preset('emboss', 5);
  assert.ok(weights[0] !== 0 && weights[24] !== 0);
});

test('all presets have expected impulse response at both sizes; nonidentity larger presets widen support', () => {
  const n = 9, image = Array(n*n).fill(0); image[40] = 1;
  for (const name of ['identity','box','gaussian','horizontal','vertical','laplace','sharpen','emboss']) {
    for (const size of [3,5]) {
      const p = preset(name,size), r = (size-1)/2;
      const out = convolveImage(image,n,n,p.weights,p.divisor,size,'zero');
      p.weights.forEach((v,i) => approx(out[(4-r+Math.floor(i/size))*n+4-r+i%size],v/p.divisor));
      if (size === 5 && name !== 'identity') assert.ok(p.weights.some((v,i)=>v!==0 && (i<5 || i>=20 || i%5===0 || i%5===4)),name);
    }
  }
});

test('numerator accumulation preserves exact half-integer rounding', () => {
  // This case previously produced 44.49999999999999 when dividing each term.
  const image = [33,64,95,126,157,188,219,250,25];
  const out = convolveImage(image, 3, 3, Array(9).fill(1), 26, 3, 'zero');
  assert.equal(out[4],44.5);
  assert.equal(displayValue(out[4]),45);
});
