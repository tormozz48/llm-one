import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { Batch } from '../dataset/Batch.js';
import { TokenDataset } from '../dataset/TokenDataset.js';
import { CountingBigramModel } from './CountingBigramModel.js';

const softmax = (logits: Float32Array) => {
  const exps = [...logits].map(Math.exp);
  const sum = exps.reduce((s, x) => s + x, 0);
  return exps.map((x) => x / sum);
};

describe('CountingBigramModel', () => {
  // Sequence 1 2 1 2 1 3: after 1 comes 2 twice and 3 once.
  const data = new TokenDataset(Uint16Array.of(1, 2, 1, 2, 1, 3));

  it('estimates P(next | current) from counts', () => {
    const model = new CountingBigramModel(4, data, 0);
    const p = softmax(model.nextTokenLogits([0, 1]));
    assert.ok(Math.abs(p[2] - 2 / 3) < 1e-6);
    assert.ok(Math.abs(p[3] - 1 / 3) < 1e-6);
    assert.equal(p[0], 0);
  });

  it('smoothing gives unseen pairs a non-zero probability', () => {
    const model = new CountingBigramModel(4, data, 1);
    const p = softmax(model.nextTokenLogits([1]));
    assert.ok(p[0] > 0);
    // counts after smoothing: [1, 1, 3, 2] / 7
    assert.ok(Math.abs(p[2] - 3 / 7) < 1e-6);
  });

  it('computes mean cross-entropy', () => {
    const model = new CountingBigramModel(4, data, 0);
    const batch = new Batch(Int32Array.of(1, 1), Int32Array.of(2, 3), 1, 2);
    const expected = -(Math.log(2 / 3) + Math.log(1 / 3)) / 2;
    assert.ok(Math.abs(model.loss(batch) - expected) < 1e-6);
  });

  it('has V * V parameters and context 1', () => {
    const model = new CountingBigramModel(4, data);
    assert.equal(model.parameterCount(), 16);
    assert.equal(model.contextSize, 1);
  });
});
