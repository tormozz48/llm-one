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

describe('Batch.split', () => {
  const batch = new Batch(
    Int32Array.from({ length: 10 }, (_, i) => i),
    Int32Array.from({ length: 10 }, (_, i) => 100 + i),
    5,
    2,
  );

  it('splits rows into nearly equal parts, in order, covering every row once', () => {
    const parts = batch.split(2);
    assert.deepEqual(
      parts.map((p) => p.batchSize),
      [3, 2],
    );
    assert.deepEqual([...parts[0].inputs, ...parts[1].inputs], [...batch.inputs]);
    assert.deepEqual([...parts[1].targets], [106, 107, 108, 109]);
    assert.equal(parts[1].blockSize, 2);
  });

  it('one part is the whole batch; more parts than rows is an error', () => {
    assert.deepEqual([...batch.split(1)[0].inputs], [...batch.inputs]);
    assert.equal(batch.split(5).length, 5);
    assert.throws(() => batch.split(6), /cannot split/);
    assert.throws(() => batch.split(0), /cannot split/);
  });
});
