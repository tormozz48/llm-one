import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { Random } from './Random.js';
import { TokenDataset } from './TokenDataset.js';

const range = (n: number) => new TokenDataset(Uint16Array.from({ length: n }, (_, i) => i));

describe('TokenDataset', () => {
  describe('split', () => {
    it('sends every valEvery-th chunk to validation', () => {
      const { train, val } = range(10).split(2, 3);
      // chunks: [0,1] [2,3] [4,5] [6,7] [8,9]; chunk #2 goes to val
      assert.deepEqual([...val.tokens], [4, 5]);
      assert.deepEqual([...train.tokens], [0, 1, 2, 3, 6, 7, 8, 9]);
    });

    it('keeps every token exactly once', () => {
      const { train, val } = range(1000).split(37, 4);
      const all = [...train.tokens, ...val.tokens].toSorted((a, b) => a - b);
      assert.deepEqual(all, [...range(1000).tokens]);
    });
  });

  describe('sampleBatch', () => {
    it('returns targets shifted by one token', () => {
      const batch = range(500).sampleBatch(4, 16, new Random(1));
      assert.equal(batch.inputs.length, 4 * 16);
      for (let i = 0; i < batch.inputs.length; i++) {
        assert.equal(batch.targets[i], batch.inputs[i] + 1);
      }
    });

    it('takes contiguous windows', () => {
      const batch = range(500).sampleBatch(3, 8, new Random(2));
      for (let b = 0; b < 3; b++) {
        const { inputs } = batch.row(b);
        for (let t = 1; t < 8; t++) assert.equal(inputs[t], inputs[t - 1] + 1);
      }
    });

    it('never reads past the end', () => {
      const data = range(20);
      const random = new Random(3);
      for (let i = 0; i < 200; i++) {
        const batch = data.sampleBatch(2, 18, random);
        assert.ok(batch.targets.every((t) => t < 20));
      }
    });

    it('is reproducible for the same seed', () => {
      const a = range(500).sampleBatch(2, 8, new Random(9));
      const b = range(500).sampleBatch(2, 8, new Random(9));
      assert.deepEqual(a.inputs, b.inputs);
    });
  });
});

describe('TokenDataset.splitRange', () => {
  it('gives the train and validation chunks of split() that lie in a range', () => {
    const data = new TokenDataset(Uint16Array.from({ length: 20 }, (_, i) => i));
    // chunks of 4, every 2nd to validation: val = [4..7], [12..15]
    const { train, val } = data.splitRange(4, 2, 6, 14);
    assert.deepEqual([...train.tokens], [8, 9, 10, 11]);
    assert.deepEqual([...val.tokens], [6, 7, 12, 13]);
    const whole = data.splitRange(4, 2, 0, 20);
    const reference = data.split(4, 2);
    assert.deepEqual([...whole.train.tokens], [...reference.train.tokens]);
    assert.deepEqual([...whole.val.tokens], [...reference.val.tokens]);
  });
});
