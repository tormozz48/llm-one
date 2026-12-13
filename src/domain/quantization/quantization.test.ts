import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { dequantizeWeights, quantizeWeights, storedBytes } from './QuantizedModel.js';
import { Quantizer } from './Quantizer.js';

const weights = Float32Array.from(
  { length: 256 },
  (_, i) => Math.sin(i * 0.7) * (i < 128 ? 0.01 : 1),
);
const maxError = (a: Float32Array, b: Float32Array) =>
  a.reduce((m, x, i) => Math.max(m, Math.abs(x - b[i])), 0);

describe('Quantizer', () => {
  it('int8 keeps every value within half a step of its group', () => {
    const q = new Quantizer(8, 32).quantize(weights);
    assert.equal(q.data.length, 256);
    assert.equal(q.scales.length, 8);
    const restored = Quantizer.dequantize(q);
    for (let i = 0; i < 256; i++) {
      assert.ok(Math.abs(restored[i] - weights[i]) <= q.scales[i >> 5] / 2 + 1e-7);
    }
  });

  it('int4 packs two values per byte, low nibble first, stored as level + 8', () => {
    const q = new Quantizer(4, 4).quantize(Float32Array.from([7, -7, 0, 3.5, 1]));
    assert.deepEqual([...q.scales], [1, Math.fround(1 / 7)]);
    assert.deepEqual([...q.data], [(-7 + 8) * 16 + 15, 12 * 16 + 8, 15]);
    assert.deepEqual([...Quantizer.dequantize(q)].slice(0, 4), [7, -7, 0, 4]);
  });

  it('small groups follow the local range: much smaller error than one scale', () => {
    const perTensor = maxError(
      weights.subarray(0, 128),
      Quantizer.dequantize(new Quantizer(4, Infinity).quantize(weights)).subarray(0, 128),
    );
    const grouped = maxError(
      weights.subarray(0, 128),
      Quantizer.dequantize(new Quantizer(4, 32).quantize(weights)).subarray(0, 128),
    );
    // One scale fitted to values near 1 rounds every value near 0.01 to zero.
    assert.ok(perTensor > 0.009, `${perTensor}`);
    assert.ok(grouped < 0.001, `${grouped}`);
  });

  it('an all-zero group stays zero', () => {
    const q = new Quantizer(8, 4).quantize(new Float32Array(8));
    assert.deepEqual(
      [...Quantizer.dequantize(q)],
      Array.from({ length: 8 }, () => 0),
    );
  });
});

describe('quantizeWeights', () => {
  it('quantizes matrices, keeps small vectors in float32 and counts bytes', () => {
    const gain = new Float32Array(16).fill(1);
    const tensors = quantizeWeights([weights, gain], new Quantizer(4, 32), 100);
    assert.equal(tensors[1], gain);
    assert.equal(storedBytes(tensors), 128 + 8 * 4 + 16 * 4);
    const [restored] = dequantizeWeights(tensors);
    assert.equal(restored.length, 256);
  });
});
