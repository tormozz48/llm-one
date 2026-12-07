import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { Random } from './Random.js';

describe('Random', () => {
  it('is reproducible for the same seed', () => {
    const a = new Random(7);
    const b = new Random(7);
    for (let i = 0; i < 100; i++) assert.equal(a.next(), b.next());
  });

  it('differs for different seeds', () => {
    assert.notEqual(new Random(1).next(), new Random(2).next());
  });

  it('returns floats in [0, 1) and ints in [0, max)', () => {
    const r = new Random(3);
    for (let i = 0; i < 1000; i++) {
      const x = r.next();
      assert.ok(x >= 0 && x < 1);
      const n = r.int(5);
      assert.ok(Number.isInteger(n) && n >= 0 && n < 5);
    }
  });

  it('is roughly uniform', () => {
    const r = new Random(4);
    const counts = [0, 0, 0, 0];
    for (let i = 0; i < 40_000; i++) counts[r.int(4)]++;
    for (const c of counts) assert.ok(Math.abs(c - 10_000) < 500, `count ${c}`);
  });
});
