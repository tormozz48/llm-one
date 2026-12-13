import assert from 'node:assert/strict';
import { after, before, describe, it } from 'node:test';
import { Batch } from '../../domain/dataset/Batch.js';
import { GptModel } from '../model/GptModel.js';
import { TfjsTrainer } from '../model/TfjsTrainer.js';
import { TensorBackend, tf } from '../tensor/TensorBackend.js';
import { GradientWorker } from './GradientWorker.js';
import { WarmupCosineSchedule } from '../../domain/training/LearningRateSchedule.js';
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
    // tf.train.adam uses ε = 1e-7 (the float32 backend epsilon); match it for comparisons.
    parallel = await ParallelTrainer.create(model, spec, {
      workers: 3,
      learningRate: 0.01,
      adamW: { epsilon: 1e-7 },
    });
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

  it('follows the schedule, clips gradients and reports step stats', async () => {
    const m = createModel(spec);
    const trainer = await ParallelTrainer.create(m, spec, {
      workers: 2,
      learningRate: new WarmupCosineSchedule(0.01, 0.001, 2, 10),
      clipNorm: 1e-3,
    });
    try {
      await trainer.step(batch(0));
      const first = trainer.lastStep;
      await trainer.step(batch(1));
      assert.equal(first?.learningRate, 0.005);
      assert.equal(trainer.lastStep?.learningRate, 0.01);
      assert.ok((trainer.lastStep?.gradNorm ?? 0) > 1e-3);
      assert.equal(trainer.snapshot().optimizer.step, 2);
      const t = trainer.lastStep!.timings;
      assert.ok(t.workers >= t.workerGradients && t.workerGradients > 0, JSON.stringify(t));
      assert.ok([t.average, t.clip, t.optimizer, t.setWeights].every((ms) => ms >= 0));
    } finally {
      await trainer.close();
    }
  });

  it('resumes from a snapshot exactly like an uninterrupted run (AdamW)', async () => {
    const options = { workers: 2, learningRate: 0.01, adamW: { weightDecay: 0.1 } };
    const a = createModel(spec);
    const uninterrupted = await ParallelTrainer.create(a, spec, options);
    const b = createModel(spec);
    const first = await ParallelTrainer.create(b, spec, options);
    try {
      for (let i = 0; i < 3; i++) await uninterrupted.step(batch(i));
      for (let i = 0; i < 2; i++) await first.step(batch(i));
      const { weights, optimizer } = first.snapshot();
      const c = createModel(spec);
      c.setWeights(weights);
      const resumed = await ParallelTrainer.create(c, spec, {
        ...options,
        optimizerState: optimizer,
      });
      try {
        await resumed.step(batch(2));
        assert.ok(maxDiff(a.getWeights(), c.getWeights()) < 1e-6);
      } finally {
        await resumed.close();
      }
    } finally {
      await uninterrupted.close();
      await first.close();
    }
  });

  it('evaluates the loss in a worker with the current weights', async () => {
    const m = createModel(spec);
    const trainer = await ParallelTrainer.create(m, spec, { workers: 1, learningRate: 0.01 });
    try {
      await trainer.step(batch(0));
      const b = batch(5);
      assert.ok(Math.abs((await trainer.loss(b)) - m.loss(b)) < 1e-5);
    } finally {
      await trainer.close();
    }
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

  it('keeps an average of the weights and evaluates it in a worker', async () => {
    const own = createModel(spec);
    const trainer = await ParallelTrainer.create(own, spec, {
      workers: 1,
      learningRate: 0.01,
      emaDecay: 0.9,
    });
    try {
      assert.equal(parallel.averagedWeights(), undefined);
      for (let i = 0; i < 5; i++) await trainer.step(batch(i));
      const average = trainer.averagedWeights()!;
      assert.ok(maxDiff(average, own.getWeights()) > 0);
      const reference = createModel(spec);
      reference.setWeights(average);
      const b = batch(9);
      const loss = await trainer.averageEvaluator()!.loss(b);
      assert.ok(Math.abs(loss - reference.loss(b)) < 1e-4);
    } finally {
      await trainer.close();
    }
  });

  const gqa: ModelSpec = {
    kind: 'gpt',
    settings: {
      ...spec.settings,
      heads: 4,
      kvHeads: 2,
      positional: 'rope',
    } as GptModel['settings'],
  };
  for (const [name, gpuSpec] of [
    ['', spec],
    [', grouped-query attention', gqa],
  ] as const) {
    it(
      `workers on the GPU (webgpu) make the same updates${name}`,
      { skip: !gpu && 'no GPU here' },
      async () => {
        const onGpu = createModel(gpuSpec);
        const reference = createModel(gpuSpec);
        const trainer = await ParallelTrainer.create(onGpu, gpuSpec, {
          workers: 2,
          learningRate: 0.01,
          backend: 'webgpu',
          adamW: { epsilon: 1e-7 },
        });
        const single = new TfjsTrainer(reference, 0.01);
        try {
          for (let i = 0; i < 3; i++) {
            const b = batch(i);
            const [expected, actual] = [single.step(b), await trainer.step(b)];
            assert.ok(Math.abs(expected - actual) < 1e-3, `loss ${expected} vs ${actual}`);
          }
          const gpuDiff = maxDiff(reference.getWeights(), onGpu.getWeights());
          assert.ok(gpuDiff < 1e-3, `max weight difference ${gpuDiff}`);
          const b = batch(7);
          assert.ok(Math.abs((await trainer.loss(b)) - reference.loss(b)) < 1e-3);
        } finally {
          await trainer.close();
        }
      },
    );
  }
});
