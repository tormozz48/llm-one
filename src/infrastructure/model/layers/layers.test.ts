import assert from 'node:assert/strict';
import { before, describe, it } from 'node:test';
import { TensorBackend, tf } from '../../tensor/TensorBackend.js';
import { FeedForward, SwiGluFeedForward } from './FeedForward.js';
import { LayerNorm } from './LayerNorm.js';
import { Linear } from './Linear.js';
import { RmsNorm } from './RmsNorm.js';
import { Initializer } from './Module.js';
import { MultiHeadAttention } from './MultiHeadAttention.js';
import { TransformerBlock } from './TransformerBlock.js';

const close = (a: number, b: number, eps = 1e-4) =>
  assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);

const count = (vs: tf.Variable[]) => vs.reduce((n, v) => n + v.size, 0);

describe('transformer layers', () => {
  before(async () => {
    await new TensorBackend().init();
  });

  it('Initializer is deterministic for the same seed', () => {
    const a = new Initializer(5).normal([3, 3], 1).dataSync();
    const b = new Initializer(5).normal([3, 3], 1).dataSync();
    assert.deepEqual(a, b);
  });

  it('Linear applies x·W + b on the last axis of any rank', () => {
    const linear = new Linear(2, 3, new Initializer(1));
    linear.weight.assign(tf.tensor2d([1, 0, 1, 0, 1, 1], [2, 3]));
    linear.bias!.assign(tf.tensor1d([0, 0, 10]));
    tf.tidy(() => {
      const y = linear.apply(tf.tensor3d([[[1, 2]], [[3, 4]]]));
      assert.deepEqual(y.shape, [2, 1, 3]);
      assert.deepEqual([...y.dataSync()], [1, 2, 13, 3, 4, 17]);
    });
    assert.equal(linear.variables.length, 2);
    const noBias = new Linear(2, 3, new Initializer(1), 0.02, false);
    assert.equal(noBias.bias, undefined);
    assert.equal(noBias.variables.length, 1);
  });

  it('RMSNorm gives root mean square 1 per position, keeps the mean, scales by gain', () => {
    const norm = new RmsNorm(4, new Initializer(1));
    assert.equal(norm.variables.length, 1); // gain only, no shift
    tf.tidy(() => {
      const x = tf.tensor2d([
        [1, 2, 3, 4],
        [10, 0, -10, 5],
      ]);
      const y = norm.apply(x);
      y.square()
        .mean(-1)
        .dataSync()
        .forEach((ms) => close(ms, 1, 1e-3));
      // same direction as x: y = x / rms(x)
      close(y.dataSync()[0] / y.dataSync()[3], 1 / 4);
      norm.gain.assign(tf.tensor1d([2, 2, 2, 2]));
      norm
        .apply(x)
        .square()
        .mean(-1)
        .dataSync()
        .forEach((ms) => close(ms, 4, 1e-2));
    });
  });

  it('SwiGLU: SiLU values, hidden size 8C/3 rounded to 64, about as many parameters as GELU', () => {
    tf.tidy(() => {
      const y = SwiGluFeedForward.silu(tf.tensor1d([-10, 0, 1, 10])).dataSync();
      close(y[0], 0, 1e-3);
      close(y[1], 0);
      close(y[2], 1 / (1 + Math.exp(-1)));
      close(y[3], 10, 1e-3);
    });
    const swiglu = new SwiGluFeedForward(192, new Initializer(1), 0.02);
    assert.equal(swiglu.hiddenSize, 512);
    const gelu = count(new FeedForward(192, new Initializer(1), 0.02).variables);
    assert.equal(count(swiglu.variables), 3 * 192 * 512);
    assert.ok(Math.abs(count(swiglu.variables) - gelu) / gelu < 0.01);
    tf.tidy(() => {
      const out = swiglu.apply(tf.randomNormal([2, 3, 192]) as tf.Tensor3D);
      assert.deepEqual(out.shape, [2, 3, 192]);
    });
  });

  it('LayerNorm gives mean 0 and variance 1 per position', () => {
    const norm = new LayerNorm(4, new Initializer(1));
    tf.tidy(() => {
      const y = norm.apply(
        tf.tensor2d([
          [1, 2, 3, 4],
          [10, 0, -10, 5],
        ]),
      );
      const { mean, variance } = tf.moments(y, -1);
      mean.dataSync().forEach((m) => close(m, 0));
      variance.dataSync().forEach((v) => close(v, 1, 1e-3));
    });
  });

  it('GELU is ~0 for large negative x, ~x for large positive x, 0 at 0', () => {
    tf.tidy(() => {
      const y = FeedForward.gelu(tf.tensor1d([-10, 0, 10])).dataSync();
      close(y[0], 0);
      close(y[1], 0);
      close(y[2], 10);
    });
  });

  it('causal mask blocks only the future', () => {
    tf.tidy(() => {
      const mask = MultiHeadAttention.causalMask(3).arraySync();
      assert.deepEqual(
        mask.map((row) => row.map((x) => (x === 0 ? 0 : 1))),
        [
          [0, 1, 1],
          [0, 0, 1],
          [0, 0, 0],
        ],
      );
    });
  });

  it('grouped-query attention has fewer k/v weights and a smaller cache', () => {
    const init = new Initializer(1);
    const gqa = new MultiHeadAttention(8, 4, init, 0.02, undefined, 2);
    const mha = new MultiHeadAttention(8, 4, init, 0.02);
    // q: 8 → 8, k and v: 8 → 2 heads × 2 each, plus biases
    assert.equal(count(mha.variables) - count(gqa.variables), 2 * (8 * 4 + 4));
    assert.throws(() => new MultiHeadAttention(8, 4, init, 0.02, undefined, 3), /% kvHeads/);
    tf.tidy(() => {
      const x = tf.randomNormal([1, 3, 8], 0, 1, 'float32', 3) as tf.Tensor3D;
      const { out, cache } = gqa.attendCached(x);
      assert.deepEqual(out.shape, [1, 3, 8]);
      assert.deepEqual(cache.keys.shape, [1, 2, 3, 2]);
      assert.deepEqual(gqa.attend(x).weights.shape, [1, 4, 3, 3]);
    });
  });

  it('grouped-query attention equals multi-head attention with copied k/v heads', () => {
    const C = 8;
    const hs = 4;
    const gqa = new MultiHeadAttention(C, 2, new Initializer(1), 0.02, undefined, 1);
    const mha = new MultiHeadAttention(C, 2, new Initializer(2), 0.02);
    tf.tidy(() => {
      const [w, b, pw, pb] = gqa.variables;
      // [q | k | v] -> [q | k k | v v]: both query heads see the one shared k/v head.
      const [wq, wk, wv] = tf.split(w, [C, hs, hs], -1);
      const [bq, bk, bv] = tf.split(b, [C, hs, hs], -1);
      const [mw, mb, mpw, mpb] = mha.variables;
      mw.assign(tf.concat([wq, wk, wk, wv, wv], -1));
      mb.assign(tf.concat([bq, bk, bk, bv, bv], -1));
      mpw.assign(pw);
      mpb.assign(pb);
      const x = tf.randomNormal([2, 5, C], 0, 1, 'float32', 3) as tf.Tensor3D;
      const diff = gqa.apply(x).sub(mha.apply(x)).abs().max().dataSync()[0];
      assert.ok(diff < 1e-5, `${diff}`);
    });
  });

  it('MultiHeadAttention keeps the shape, splits C into heads and stays causal', () => {
    const attention = new MultiHeadAttention(8, 2, new Initializer(1), 0.02);
    assert.throws(() => new MultiHeadAttention(8, 3, new Initializer(1), 0.02), /% heads/);
    tf.tidy(() => {
      const x = tf.randomNormal([2, 5, 8], 0, 1, 'float32', 3) as tf.Tensor3D;
      const { out, weights } = attention.attend(x);
      assert.deepEqual(out.shape, [2, 5, 8]);
      assert.deepEqual(weights.shape, [2, 2, 5, 5]);
      const w = weights.arraySync();
      for (const head of w[0]) {
        head.forEach((row, i) => {
          close(
            row.reduce((s, v) => s + v, 0),
            1,
          );
          row.forEach((v, j) => {
            if (j > i) assert.ok(v < 1e-6);
          });
        });
      }
    });
    assert.equal(attention.variables.length, 4);
  });

  it('TransformerBlock output at position t ignores inputs after t', () => {
    const block = new TransformerBlock(8, 2, new Initializer(2), 0.5);
    tf.tidy(() => {
      const x = tf.randomNormal([1, 6, 8], 0, 1, 'float32', 4) as tf.Tensor3D;
      const changed = tf.concat(
        [x.slice([0, 0, 0], [1, 4, 8]), tf.ones([1, 2, 8])],
        1,
      ) as tf.Tensor3D;
      const a = block.apply(x).slice([0, 0, 0], [1, 4, 8]).dataSync();
      const b = block.apply(changed).slice([0, 0, 0], [1, 4, 8]).dataSync();
      a.forEach((v, i) => close(v, b[i]));
      const { out } = block.applyWithWeights(x);
      block
        .apply(x)
        .dataSync()
        .forEach((v, i) => close(v, out.dataSync()[i]));
    });
  });

  it('residual path: a block with zero output projections is the identity', () => {
    const block = new TransformerBlock(8, 2, new Initializer(3), 0);
    tf.tidy(() => {
      const x = tf.randomNormal([1, 3, 8], 0, 1, 'float32', 5) as tf.Tensor3D;
      const y = block.apply(x).dataSync();
      x.dataSync().forEach((v, i) => close(v, y[i]));
    });
  });
});
