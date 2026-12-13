import assert from 'node:assert/strict';
import { before, describe, it } from 'node:test';
import { Batch } from '../../domain/dataset/Batch.js';
import { TensorBackend, tf } from '../tensor/TensorBackend.js';
import { GptModel } from './GptModel.js';
import { MultiHeadAttention } from './layers/MultiHeadAttention.js';
import { TfjsTrainer } from './TfjsTrainer.js';

const V = 7;
const settings = { vocabSize: V, contextSize: 8, embedSize: 16, heads: 2, layers: 2, seed: 1 };

/** Rows repeat a 3-token pattern: the next token is the one 2 positions back. */
function patternBatch(seed: number): Batch {
  const inputs: number[] = [];
  const targets: number[] = [];
  for (let b = 0; b < 16; b++) {
    const p = [(b + seed) % V, (b * 3 + seed + 1) % V, (b * 5 + 2) % V];
    for (let t = 0; t < 8; t++) {
      inputs.push(p[t % 3]);
      targets.push(p[(t + 1) % 3]);
    }
  }
  return new Batch(Int32Array.from(inputs), Int32Array.from(targets), 16, 8);
}

describe('GptModel', () => {
  before(async () => {
    await new TensorBackend().init();
  });

  it('counts parameters of embeddings, blocks, final norm and head', () => {
    const C = 16;
    const block =
      2 * C + (C * 3 * C + 3 * C) + (C * C + C) + 2 * C + (C * 4 * C + 4 * C) + (4 * C * C + C);
    const expected = V * C + 8 * C + 2 * block + 2 * C + (C * V + V);
    assert.equal(new GptModel(settings).parameterCount(), expected);
  });

  it('maps [B, T] ids to [B, T, V] logits and rejects too long input', () => {
    const model = new GptModel(settings);
    tf.tidy(() => {
      assert.deepEqual(model.forward(tf.zeros([3, 5], 'int32') as tf.Tensor2D).shape, [3, 5, V]);
    });
    assert.throws(() => model.nextTokenLogits(Array.from({ length: 9 }, () => 0)), /longer/);
  });

  it('starts close to ln(V)', () => {
    const loss = new GptModel(settings).loss(patternBatch(0));
    assert.ok(Math.abs(loss - Math.log(V)) < 0.1, `loss ${loss}`);
  });

  it('is causal end to end', () => {
    const model = new GptModel(settings);
    const short = model.nextTokenLogits([1, 2, 3]);
    const long = tf.tidy(() =>
      model
        .forward(tf.tensor2d([[1, 2, 3, 6, 6]], [1, 5], 'int32'))
        .slice([0, 2, 0], [1, 1, V])
        .dataSync(),
    );
    short.forEach((x, i) => assert.ok(Math.abs(x - long[i]) < 1e-4));
  });

  it('returns attention maps per layer and head', () => {
    const maps = new GptModel(settings).attentionMaps([1, 2, 3, 4]);
    assert.equal(maps.length, 2);
    assert.equal(maps[0].length, 2);
    assert.equal(maps[0][0].length, 4);
  });

  it('learns a task that needs context', () => {
    const model = new GptModel(settings);
    const trainer = new TfjsTrainer(model, 0.01);
    const first = model.loss(patternBatch(0));
    for (let i = 0; i < 150; i++) trainer.step(patternBatch(i));
    const last = model.loss(patternBatch(999));
    assert.ok(last < first / 2, `loss ${first} -> ${last}`);
  });

  it('does not leak tensors', () => {
    const model = new GptModel(settings);
    const trainer = new TfjsTrainer(model, 0.01);
    trainer.step(patternBatch(0));
    const count = tf.memory().numTensors;
    for (let i = 0; i < 3; i++) {
      trainer.step(patternBatch(i));
      model.loss(patternBatch(i));
      model.nextTokenLogits([1, 2]);
      model.attentionMaps([1, 2, 3]);
    }
    assert.equal(tf.memory().numTensors, count);
  });

  describe('with RoPE', () => {
    const rope = { ...settings, positional: 'rope' as const };

    it('has no position embedding parameters', () => {
      const learned = new GptModel(settings).parameterCount();
      assert.equal(new GptModel(rope).parameterCount(), learned - 8 * 16);
    });

    it('is causal and starts close to ln(V)', () => {
      const model = new GptModel(rope);
      const short = model.nextTokenLogits([1, 2, 3]);
      const long = tf.tidy(() =>
        model
          .forward(tf.tensor2d([[1, 2, 3, 6, 6]], [1, 5], 'int32'))
          .slice([0, 2, 0], [1, 1, V])
          .dataSync(),
      );
      short.forEach((x, i) => assert.ok(Math.abs(x - long[i]) < 1e-4));
      const loss = model.loss(patternBatch(0));
      assert.ok(Math.abs(loss - Math.log(V)) < 0.1, `loss ${loss}`);
    });

    it('learns a task that needs context', () => {
      const model = new GptModel(rope);
      const trainer = new TfjsTrainer(model, 0.01);
      const first = model.loss(patternBatch(0));
      for (let i = 0; i < 250; i++) trainer.step(patternBatch(i));
      const last = model.loss(patternBatch(999));
      assert.ok(last < first / 2, `loss ${first} -> ${last}`);
    });
  });
});

describe('GptModel, Llama-style', () => {
  const llama = {
    ...settings,
    positional: 'rope' as const,
    norm: 'rms' as const,
    feedForward: 'swiglu' as const,
    tieEmbeddings: true,
  };

  before(async () => {
    await new TensorBackend().init();
  });

  it('weight tying removes the output matrix; RMSNorm has no shift; SwiGLU has no biases', () => {
    const C = 16;
    const H = 64; // ceil(8·16/3 / 64)·64
    const block = C + (C * 3 * C + 3 * C) + (C * C + C) + C + 3 * C * H;
    assert.equal(new GptModel(llama).parameterCount(), V * C + 2 * block + C);
    const untied = new GptModel({ ...llama, tieEmbeddings: false }).parameterCount();
    assert.equal(untied - new GptModel(llama).parameterCount(), C * V + V);
  });

  it('tied logits are the final hidden state times the token embedding', () => {
    const model = new GptModel(llama);
    tf.tidy(() => {
      const logits = model.forward(tf.tensor2d([[1, 2]], [1, 2], 'int32'));
      assert.deepEqual(logits.shape, [1, 2, V]);
    });
    assert.equal(model.variables[0].shape.join(), `${V},16`);
  });

  it('starts close to ln(V), learns a task that needs context, and does not leak', () => {
    const model = new GptModel(llama);
    const trainer = new TfjsTrainer(model, 0.01);
    const first = model.loss(patternBatch(0));
    assert.ok(Math.abs(first - Math.log(V)) < 0.1, `loss ${first}`);
    trainer.step(patternBatch(0));
    const count = tf.memory().numTensors;
    for (let i = 0; i < 400; i++) trainer.step(patternBatch(i));
    assert.equal(tf.memory().numTensors, count);
    const last = model.loss(patternBatch(999));
    assert.ok(last < first / 2, `loss ${first} -> ${last}`);
  });

  it('grouped-query attention: fewer parameters, the cache still matches the full pass', () => {
    const model = new GptModel({ ...llama, heads: 4, kvHeads: 1 });
    const C = 16;
    const saved = 2 * (2 * (C * 3 * 4 + 3 * 4)); // 2 layers × (k and v) × 3 heads of size 4
    assert.equal(
      new GptModel({ ...llama, heads: 4 }).parameterCount() - model.parameterCount(),
      saved,
    );
    const ids = [3, 1, 4, 1, 5, 2];
    const session = model.startSession();
    session.feed(ids.slice(0, 4));
    const cached = session.feed(ids.slice(4));
    session.dispose();
    assert.ok(maxDiff(cached, model.nextTokenLogits(ids)) < 1e-5);
  });

  it('the KV cache gives the same logits as the full pass', () => {
    const model = new GptModel(llama);
    const ids = [3, 1, 4, 1, 5, 2];
    const session = model.startSession();
    session.feed(ids.slice(0, 3));
    session.feed([ids[3]]);
    const cached = session.feed(ids.slice(4));
    session.dispose();
    assert.ok(maxDiff(cached, model.nextTokenLogits(ids)) < 1e-5);
  });
});

const maxDiff = (a: Float32Array, b: Float32Array) =>
  a.reduce((m, x, i) => Math.max(m, Math.abs(x - b[i])), 0);

describe('GptModel KV cache', () => {
  before(async () => {
    await new TensorBackend().init();
  });

  const ids = [3, 1, 4, 1, 5, 2, 6, 5];

  for (const positional of ['learned', 'rope'] as const) {
    it(`gives the same logits as the full forward pass (${positional})`, () => {
      const model = new GptModel({ ...settings, positional });
      const session = model.startSession();
      // prefill 3 tokens, then one by one, then two at once
      const feeds = [ids.slice(0, 3), [ids[3]], [ids[4]], ids.slice(5, 7), [ids[7]]];
      let read = 0;
      for (const feed of feeds) {
        const cached = session.feed(feed);
        read += feed.length;
        assert.equal(session.length, read);
        const full = model.nextTokenLogits(ids.slice(0, read));
        assert.ok(maxDiff(cached, full) < 1e-5, `after ${read} tokens: ${maxDiff(cached, full)}`);
      }
      assert.throws(() => session.feed([1]), /longer than context/);
      session.dispose();
      assert.equal(session.length, 0);
    });
  }

  it('frees its tensors on dispose', () => {
    const model = new GptModel({ ...settings, positional: 'rope' });
    const initial = tf.memory().numTensors;
    const session = model.startSession();
    session.feed(ids.slice(0, 4));
    session.feed([2]);
    assert.equal(tf.memory().numTensors, initial + 2 * settings.layers);
    session.dispose();
    assert.equal(tf.memory().numTensors, initial);
  });

  it('masks future keys for queries after an offset', () => {
    const mask = tf.tidy(() => MultiHeadAttention.causalMask(2, 3).arraySync() as number[][]);
    assert.deepEqual(
      mask.map((row) => row.map((x) => (x === 0 ? 1 : 0))),
      [
        [1, 1, 1, 1, 0],
        [1, 1, 1, 1, 1],
      ],
    );
  });
});
