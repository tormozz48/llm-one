import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { Batch } from './Batch.js';

describe('Batch', () => {
  it('returns rows as views', () => {
    const batch = new Batch(Int32Array.of(1, 2, 3, 4, 5, 6), Int32Array.of(2, 3, 4, 5, 6, 7), 2, 3);
    assert.deepEqual([...batch.row(1).inputs], [4, 5, 6]);
    assert.deepEqual([...batch.row(1).targets], [5, 6, 7]);
  });
});
