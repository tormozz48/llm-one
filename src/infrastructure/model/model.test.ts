import assert from 'node:assert/strict';
import { before, describe, it } from 'node:test';
import { Batch } from '../../domain/dataset/Batch.js';
import { TensorBackend, tf } from '../tensor/TensorBackend.js';
import { BigramModel } from './BigramModel.js';
import { TfjsTrainer } from './TfjsTrainer.js';

const V = 5;
// Deterministic pattern: token i is always followed by (i + 1) % V.
const batch = (() => {
  const inputs = Int32Array.from({ length: 4 * 8 }, (_, i) => i % V);
  return new Batch(
    inputs,
    inputs.map((x) => (x + 1) % V),
    4,
    8,
  );
})();

describe('BigramModel (tfjs)', () => {
  before(async () => {
    await new TensorBackend().init();
  });

  it('runs on the wasm backend', () => {
    assert.equal(tf.getBackend(), 'wasm');
  });

  it('has V * V parameters and context 1', () => {
    const model = new BigramModel(V);
    assert.equal(model.parameterCount(), V * V);
    assert.equal(model.contextSize, 1);
  });

  it('forward maps [B, T] ids to [B, T, V] logits', () => {
    const model = new BigramModel(V);
    tf.tidy(() => {
      const logits = model.forward(tf.tensor2d([[0, 1, 2]], [1, 3], 'int32'));
      assert.deepEqual(logits.shape, [1, 3, V]);
    });
  });

  it('starts at loss ln(V): all tokens equally likely', () => {
    assert.ok(Math.abs(new BigramModel(V).loss(batch) - Math.log(V)) < 1e-5);
  });

  it('learns the pattern: loss goes down and the right next token wins', () => {
    const model = new BigramModel(V);
    const trainer = new TfjsTrainer(model, 0.1);
    const first = trainer.step(batch);
    for (let i = 0; i < 100; i++) trainer.step(batch);
    assert.ok(model.loss(batch) < first / 10, `loss ${model.loss(batch)}`);
    const logits = model.nextTokenLogits([4, 2]);
    assert.equal(logits.indexOf(Math.max(...logits)), 3);
  });

  it('does not leak tensors across steps', () => {
    const model = new BigramModel(V);
    const trainer = new TfjsTrainer(model, 0.1);
    trainer.step(batch);
    const count = tf.memory().numTensors;
    for (let i = 0; i < 5; i++) {
      trainer.step(batch);
      model.loss(batch);
      model.nextTokenLogits([1]);
    }
    assert.equal(tf.memory().numTensors, count);
  });
});
