/* Run with Node.js >= 18: node --test tests/js/kernel_animator.test.cjs */
const assert = require('node:assert/strict');
const { test } = require('node:test');
const {
  paddingIndex, sample, preset, resizeKernel, appliedWeights,
  sumAt, filterImage, signedScale, displayValue
} = require('../../static/js/kernel_animator.js');

const modes = ['zero', 'reflect', 'replicate'];
const operations = ['convolution', 'correlation'];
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
  for (const size of [3, 5, 7]) {
    const { weights, divisor } = preset('identity', size);
    for (const padding of modes) {
      for (const operation of operations) {
        assert.deepEqual(Array.from(filterImage(image, 3, 2,
          appliedWeights(weights, divisor, operation), size, padding)), image);
      }
    }
  }
});

test('asymmetric impulse response distinguishes convolution from correlation', () => {
  const image = new Array(25).fill(0);
  image[12] = 1;
  const kernel = [1, 2, 3, 4, 5, 6, 7, 8, 9];
  for (const operation of operations) {
    const output = filterImage(image, 5, 5, appliedWeights(kernel, 1, operation), 3, 'zero');
    const expected = operation === 'convolution' ? kernel : [...kernel].reverse();
    assert.deepEqual([6, 7, 8, 11, 12, 13, 16, 17, 18].map(i => output[i]), expected);
    assert.equal(output[0], 0);
    assert.equal(output[24], 0);
  }
});

test('corner calculation changes with padding, not interior calculation', () => {
  const image = [10, 20, 30, 40, 50, 60, 70, 80, 90];
  const { weights, divisor } = preset('box', 3);
  const kernel = appliedWeights(weights, divisor, 'convolution');
  approx(sumAt(image, 3, 3, 0, 0, kernel, 3, 'zero'), 120 / 9);
  approx(sumAt(image, 3, 3, 0, 0, kernel, 3, 'reflect'), 330 / 9);
  approx(sumAt(image, 3, 3, 0, 0, kernel, 3, 'replicate'), 210 / 9);
  for (const padding of modes) approx(sumAt(image, 3, 3, 1, 1, kernel, 3, padding), 50);
});

test('all normalized smoothing and sharpening kernels preserve DC with nonzero padding', () => {
  const image = new Array(6).fill(123);
  for (const size of [3, 5, 7]) {
    for (const name of ['identity', 'box', 'gaussian', 'sharpen', 'emboss']) {
      const { weights, divisor } = preset(name, size);
      const kernel = appliedWeights(weights, divisor, 'convolution');
      approx(kernel.reduce((a, b) => a + b, 0), 1);
      for (const padding of ['reflect', 'replicate']) {
        filterImage(image, 3, 2, kernel, size, padding).forEach(value => approx(value, 123));
      }
    }
    for (const name of ['horizontal', 'vertical', 'laplace']) {
      const { weights, divisor } = preset(name, size);
      const kernel = appliedWeights(weights, divisor, 'convolution');
      approx(kernel.reduce((a, b) => a + b, 0), 0);
      filterImage(image, 3, 2, kernel, size, 'reflect').forEach(value => approx(value, 0));
    }
  }
});

test('Sobel presets detect their named edge orientation and have correct sign', () => {
  const sizeImage = 11;
  const stepX = Array.from({ length: sizeImage ** 2 }, (_, i) => i % sizeImage >= 5 ? 255 : 0);
  const stepY = Array.from({ length: sizeImage ** 2 }, (_, i) => Math.floor(i / sizeImage) >= 5 ? 255 : 0);
  for (const size of [3, 5, 7]) {
    for (const [name, matching, orthogonal] of [['horizontal', stepY, stepX], ['vertical', stepX, stepY]]) {
      const { weights, divisor } = preset(name, size);
      for (const operation of operations) {
        const kernel = appliedWeights(weights, divisor, operation);
        approx(sumAt(matching, sizeImage, sizeImage, 5, 5, kernel, size, 'reflect'),
          operation === 'convolution' ? 255 : -255);
        approx(sumAt(orthogonal, sizeImage, sizeImage, 5, 5, kernel, size, 'reflect'), 0);
      }
    }
  }
});

test('Gaussian binomial weights, custom kernel resize, and display mappings', () => {
  assert.deepEqual(preset('gaussian', 3), { weights: [1, 2, 1, 2, 4, 2, 1, 2, 1], divisor: 16 });
  const custom = [1, -2, 3, 4, 5, 6, 7, 8, 9];
  assert.deepEqual(resizeKernel(resizeKernel(custom, 3, 7), 7, 3), custom);
  assert.equal(resizeKernel(custom, 3, 5)[12], 5);
  const scale = signedScale([-1, 0, 1]);
  assert.equal(scale, 255);
  assert.equal(signedScale([0, 0, 0]), 1);
  assert.equal(displayValue(-255, 'signed', scale), 0);
  assert.equal(displayValue(0, 'signed', scale), 128);
  assert.equal(displayValue(255, 'signed', scale), 255);
  assert.equal(displayValue(-30.8, 'clip', scale), 0);
  assert.equal(displayValue(300, 'clip', scale), 255);
  assert.equal(displayValue(-30.8, 'magnitude', scale), 31);
});
