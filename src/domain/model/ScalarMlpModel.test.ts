import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { Batch } from '../dataset/Batch.js';
import { Random } from '../dataset/Random.js';
import { ScalarMlpModel, ScalarSgdTrainer } from './ScalarMlpModel.js';

const V = 4;
// token i is always followed by (i + 1) % V
const inputs = Int32Array.from({ length: 16 }, (_, i) => i % V);
const batch = new Batch(
  inputs,
  inputs.map((x) => (x + 1) % V),
  2,
  8,
);

describe('ScalarMlpModel', () => {
  it('counts parameters of V -> hidden -> V', () => {
    const model = new ScalarMlpModel(V, 5, new Random(1));
    assert.equal(model.parameterCount(), 5 * (V + 1) + V * (5 + 1));
  });

  it('starts close to ln(V)', () => {
    const model = new ScalarMlpModel(V, 8, new Random(1));
    assert.ok(Math.abs(model.loss(batch) - Math.log(V)) < 0.3);
  });

  it('learns the pattern with plain SGD', () => {
    const model = new ScalarMlpModel(V, 8, new Random(1));
    const trainer = new ScalarSgdTrainer(model, 1);
    const first = trainer.step(batch);
    for (let i = 0; i < 200; i++) trainer.step(batch);
    assert.ok(model.loss(batch) < first / 5, `loss ${model.loss(batch)}`);
    const logits = model.nextTokenLogits([0, 2]);
    assert.equal(logits.indexOf(Math.max(...logits)), 3);
  });

  it('resets gradients every step instead of accumulating them', () => {
    const model = new ScalarMlpModel(V, 4, new Random(1));
    const trainer = new ScalarSgdTrainer(model, 0);
    trainer.step(batch);
    const once = model.mlp.parameters().map((p) => p.grad);
    trainer.step(batch);
    assert.deepEqual(
      model.mlp.parameters().map((p) => p.grad),
      once,
    );
  });
});
