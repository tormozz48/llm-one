import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { Random } from '../dataset/Random.js';
import { Sampler } from './Sampler.js';

const close = (a: number, b: number) => Math.abs(a - b) < 1e-6;
const logits = Float32Array.of(2, 1, 0, -1);

describe('Sampler', () => {
  describe('probabilities', () => {
    it('is a softmax at temperature 1', () => {
      const p = new Sampler({ temperature: 1, topK: 0 }, new Random(1)).probabilities(logits);
      const z = [2, 1, 0, -1].map(Math.exp);
      const sum = z.reduce((s, x) => s + x, 0);
      p.forEach((x, i) => assert.ok(close(x, z[i] / sum)));
      assert.ok(
        close(
          p.reduce((s, x) => s + x, 0),
          1,
        ),
      );
    });

    it('is stable for huge logits', () => {
      const p = new Sampler({ temperature: 1, topK: 0 }, new Random(1)).probabilities(
        Float32Array.of(1000, 1000),
      );
      assert.ok(close(p[0], 0.5) && close(p[1], 0.5));
    });

    it('low temperature sharpens, high temperature flattens', () => {
      const cold = new Sampler({ temperature: 0.1, topK: 0 }, new Random(1)).probabilities(logits);
      const hot = new Sampler({ temperature: 10, topK: 0 }, new Random(1)).probabilities(logits);
      assert.ok(cold[0] > 0.99);
      assert.ok(hot[0] < 0.35 && hot[3] > 0.18);
    });

    it('top-k zeroes everything outside the k most likely tokens', () => {
      const p = new Sampler({ temperature: 1, topK: 2 }, new Random(1)).probabilities(logits);
      assert.equal(p[2], 0);
      assert.equal(p[3], 0);
      assert.ok(close(p[0] + p[1], 1));
    });
  });

  describe('sample', () => {
    it('always picks the only possible token with top-k = 1', () => {
      const sampler = new Sampler({ temperature: 1, topK: 1 }, new Random(1));
      for (let i = 0; i < 50; i++) assert.equal(sampler.sample(logits), 0);
    });

    it('follows the distribution', () => {
      const sampler = new Sampler({ temperature: 1, topK: 0 }, new Random(5));
      const counts = [0, 0];
      const twoToOne = Float32Array.of(Math.log(2), 0);
      for (let i = 0; i < 30_000; i++) counts[sampler.sample(twoToOne)]++;
      assert.ok(Math.abs(counts[0] / 30_000 - 2 / 3) < 0.02);
    });
  });
});
