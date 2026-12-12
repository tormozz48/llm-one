import assert from 'node:assert/strict';
import { after, before, describe, it } from 'node:test';
import { Batch } from '../../domain/dataset/Batch.js';
import { GptModel } from '../model/GptModel.js';
import { TfjsTrainer } from '../model/TfjsTrainer.js';
import { TensorBackend, tf } from '../tensor/TensorBackend.js';
import { GradientWorker } from './GradientWorker.js';
import { createModel, type ModelSpec } from './ModelSpec.js';
import { ParallelTrainer } from './ParallelTrainer.js';

const V = 7;
const spec: ModelSpec = {
  kind: 'gpt',
  settings: { vocabSize: V, contextSize: 8, embedSize: 16, heads: 2, layers: 1, seed: 3 },
};

function batch(seed: number, rows = 6): Batch {
  const ids = Int32Array.from({ length: rows * 9 }, (_, i) => (i * (seed + 2) + seed) % V);
  const inputs: number[] = [];
  const targets: number[] = [];
  for (let b = 0; b < rows; b++) {
    inputs.push(...ids.subarray(b * 9, b * 9 + 8));
    targets.push(...ids.subarray(b * 9 + 1, b * 9 + 9));
  }
  return new Batch(Int32Array.from(inputs), Int32Array.from(targets), rows, 8);
}

const gpu = await TensorBackend.webgpuAvailable();

const maxDiff = (a: Float32Array[], b: Float32Array[]) =>
  Math.max(...a.map((w, i) => Math.max(...w.map((x, j) => Math.abs(x - b[i][j])))));

describe('data-parallel training', () => {
  let parallel: ParallelTrainer;
  let model: GptModel;

  before(async () => {
    await new TensorBackend().init();
    model = createModel(spec) as GptModel;
    parallel = await ParallelTrainer.create(model, spec, { workers: 3, learningRate: 0.01 });
  });

  after(async () => {
    await parallel.close();
  });

  it('createModel builds the described model with the same initial weights', () => {
    const a = createModel(spec).getWeights();
    const b = new GptModel(spec.settings).getWeights();
    assert.equal(maxDiff(a, b), 0);
    const attention = createModel({
      kind: 'attention',
      settings: { vocabSize: V, contextSize: 8, embedSize: 8, headSize: 4, seed: 1 },
    });
    assert.equal(attention.name, 'single-head self-attention');
  });

  it('weighted average of slice gradients equals the gradient of the whole batch', async () => {
    const m = createModel(spec);
    const whole = batch(1);
    const full = await m.gradients(whole);
    const parts = await Promise.all(
      whole
        .split(4)
        .map(async (s) => ({ share: s.batchSize / whole.batchSize, ...(await m.gradients(s)) })),
    );
    const averaged = full.grads.map((g, p) =>
      g.map((_, j) => parts.reduce((sum, part) => sum + part.share * part.grads[p][j], 0)),
    );
    assert.ok(maxDiff(full.grads, averaged) < 1e-5);
    const loss = parts.reduce((sum, part) => sum + part.share * part.loss, 0);
    assert.ok(Math.abs(full.loss - loss) < 1e-5);
  });

  it('setWeights restores a snapshot', () => {
    const m = createModel(spec);
    const snapshot = m.getWeights();
    m.setWeights(snapshot.map((w) => w.map(() => 0)));
    assert.equal(m.getWeights()[0][0], 0);
    m.setWeights(snapshot);
    assert.equal(maxDiff(m.getWeights(), snapshot), 0);
  });

  it('makes the same updates as single-threaded TfjsTrainer', async () => {
    const reference = createModel(spec);
    reference.setWeights(model.getWeights());
    const single = new TfjsTrainer(reference, 0.01);
    for (let i = 0; i < 3; i++) {
      const b = batch(i);
      const expected = single.step(b);
      const actual = await parallel.step(b);
      assert.ok(Math.abs(expected - actual) < 1e-4, `loss ${expected} vs ${actual}`);
    }
    assert.ok(maxDiff(reference.getWeights(), model.getWeights()) < 1e-4);
    assert.equal(parallel.workerCount, 3);
  });

  it('uses fewer workers when the batch has fewer rows', async () => {
    const loss = await parallel.step(batch(5, 2));
    assert.ok(Number.isFinite(loss));
  });

  it('reports an error from inside the worker', async () => {
    const worker = new GradientWorker({ spec, backend: 'wasm' });
    await worker.ready;
    await assert.rejects(worker.gradients([], batch(0)), /gradient worker/);
    await worker.terminate();
  });

  it('does not leak tensors on the main thread', async () => {
    await parallel.step(batch(0));
    const count = tf.memory().numTensors;
    for (let i = 0; i < 2; i++) await parallel.step(batch(i));
    await model.gradients(batch(0));
    model.setWeights(model.getWeights());
    assert.equal(tf.memory().numTensors, count);
  });

  it(
    'workers on the GPU (webgpu) make the same updates',
    { skip: !gpu && 'no GPU here' },
    async () => {
      const onGpu = createModel(spec);
      const reference = createModel(spec);
      const trainer = await ParallelTrainer.create(onGpu, spec, {
        workers: 2,
        learningRate: 0.01,
        backend: 'webgpu',
      });
      const single = new TfjsTrainer(reference, 0.01);
      try {
        for (let i = 0; i < 3; i++) {
          const b = batch(i);
          assert.ok(Math.abs(single.step(b) - (await trainer.step(b))) < 1e-3);
        }
        assert.ok(maxDiff(reference.getWeights(), onGpu.getWeights()) < 1e-3);
      } finally {
        await trainer.close();
      }
    },
  );
});
