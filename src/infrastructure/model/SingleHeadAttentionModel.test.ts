import assert from 'node:assert/strict';
import { before, describe, it } from 'node:test';
import { Batch } from '../../domain/dataset/Batch.js';
import { TensorBackend, tf } from '../tensor/TensorBackend.js';
import { SingleHeadAttentionModel } from './SingleHeadAttentionModel.js';
import { TfjsTrainer } from './TfjsTrainer.js';

const V = 6;
const settings = { vocabSize: V, contextSize: 8, embedSize: 8, headSize: 4, seed: 1 };

/** Rows repeat a 3-token pattern, so the next token equals the one 2 positions back. */
function copyTaskBatch(seed: number): Batch {
  const rows: number[] = [];
  for (let b = 0; b < 16; b++) {
    const pattern = [(b + seed) % V, (b * 2 + seed + 1) % V, (b * 5 + 3) % V];
    for (let t = 0; t < 9; t++) rows.push(pattern[t % 3]);
  }
  const inputs: number[] = [];
  const targets: number[] = [];
  for (let b = 0; b < 16; b++) {
    inputs.push(...rows.slice(b * 9, b * 9 + 8));
    targets.push(...rows.slice(b * 9 + 1, b * 9 + 9));
  }
  return new Batch(Int32Array.from(inputs), Int32Array.from(targets), 16, 8);
}

describe('SingleHeadAttentionModel', () => {
  before(async () => {
    await new TensorBackend().init();
  });

  it('counts parameters: embeddings, Q/K/V and output projection', () => {
    const model = new SingleHeadAttentionModel(settings);
    assert.equal(model.parameterCount(), V * 8 + 8 * 8 + 3 * 8 * 4 + 4 * V);
    assert.equal(model.contextSize, 8);
  });

  it('maps [B, T] ids to [B, T, V] logits for any T up to the context', () => {
    const model = new SingleHeadAttentionModel(settings);
    tf.tidy(() => {
      assert.deepEqual(model.forward(tf.zeros([2, 8], 'int32') as tf.Tensor2D).shape, [2, 8, V]);
      assert.deepEqual(model.forward(tf.zeros([1, 3], 'int32') as tf.Tensor2D).shape, [1, 3, V]);
    });
    assert.throws(
      () => model.nextTokenLogits(Array.from({ length: 9 }, () => 0)),
      /longer than context/,
    );
  });

  it('starts close to ln(V)', () => {
    const model = new SingleHeadAttentionModel(settings);
    const ids = Int32Array.from({ length: 16 }, (_, i) => i % V);
    const loss = model.loss(new Batch(ids, ids, 2, 8));
    assert.ok(Math.abs(loss - Math.log(V)) < 0.1, `loss ${loss}`);
  });

  it('attention weights are causal and each row sums to 1', () => {
    const weights = new SingleHeadAttentionModel(settings).attentionWeights([1, 2, 3, 4, 5]);
    assert.equal(weights.length, 5);
    weights.forEach((row, i) => {
      row.forEach((w, j) => {
        if (j > i) assert.ok(w < 1e-6, `position ${i} sees future ${j}`);
      });
      assert.ok(Math.abs(row.reduce((s, w) => s + w, 0) - 1) < 1e-5);
    });
    assert.equal(weights[0][0], 1);
  });

  it('the prediction at position t does not depend on tokens after t', () => {
    const model = new SingleHeadAttentionModel(settings);
    const a = model.nextTokenLogits([1, 2, 3]);
    const full = tf.tidy(() =>
      model
        .forward(tf.tensor2d([[1, 2, 3, 5, 0]], [1, 5], 'int32'))
        .slice([0, 2, 0], [1, 1, V])
        .dataSync(),
    );
    a.forEach((x, i) => assert.ok(Math.abs(x - full[i]) < 1e-5));
  });

  it('learns a task that needs context: repeat the token from 2 positions back', () => {
    // A bigram cannot solve this: the next token depends on the row's pattern,
    // not only on the current token.
    const model = new SingleHeadAttentionModel({ ...settings, headSize: 8 });
    const trainer = new TfjsTrainer(model, 0.01);
    const first = model.loss(copyTaskBatch(0));
    for (let i = 0; i < 300; i++) trainer.step(copyTaskBatch(i));
    const last = model.loss(copyTaskBatch(1000));
    assert.ok(last < first / 2, `loss ${first} -> ${last}`);
  });

  it('does not leak tensors', () => {
    const model = new SingleHeadAttentionModel(settings);
    const trainer = new TfjsTrainer(model, 0.01);
    const ids = Int32Array.from({ length: 16 }, (_, i) => i % V);
    const batch = new Batch(ids, ids, 2, 8);
    trainer.step(batch);
    const count = tf.memory().numTensors;
    for (let i = 0; i < 3; i++) {
      trainer.step(batch);
      model.loss(batch);
      model.nextTokenLogits([1, 2]);
      model.attentionWeights([1, 2, 3]);
    }
    assert.equal(tf.memory().numTensors, count);
  });
});
