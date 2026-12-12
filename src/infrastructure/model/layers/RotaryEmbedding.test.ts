import assert from 'node:assert/strict';
import { before, describe, it } from 'node:test';
import { TensorBackend, tf } from '../../tensor/TensorBackend.js';
import { RotaryEmbedding } from './RotaryEmbedding.js';

const close = (a: number, b: number, eps = 1e-4) =>
  assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);

/** The same vector placed at every position: [1, T, d]. */
const repeated = (v: number[], T: number) => tf.tensor3d([Array.from({ length: T }, () => v)]);

const at0 = (t: tf.Tensor) => t.slice([0, 0, 0, 0], [2, 3, 1, 4]).dataSync();
const norms = (t: tf.Tensor) => t.square().sum(-1).dataSync();

describe('RotaryEmbedding', () => {
  let rope: RotaryEmbedding;

  before(async () => {
    await new TensorBackend().init();
    rope = new RotaryEmbedding(4, 16);
  });

  it('leaves position 0 unchanged and keeps vector lengths', () => {
    tf.tidy(() => {
      const x = tf.randomNormal([2, 3, 5, 4], 0, 1, 'float32', 1);
      const y = rope.apply(x);
      assert.deepEqual(y.shape, [2, 3, 5, 4]);
      at0(x).forEach((v, i) => close(v, at0(y)[i]));
      norms(x).forEach((v, i) => close(v, norms(y)[i], 1e-3));
    });
  });

  it('rotates pair (x[i], x[i + d/2]) at position m by angle m·θ_i', () => {
    tf.tidy(() => {
      const y = rope.apply(repeated([1, 0, 0, 0], 3)).arraySync()[0];
      // pair 0 has θ_0 = 1: position 2 -> (cos 2, sin 2) in coordinates 0 and 2
      close(y[2][0], Math.cos(2));
      close(y[2][2], Math.sin(2));
      close(y[2][1], 0);
    });
  });

  it('makes q·k depend only on the distance between positions', () => {
    tf.tidy(() => {
      const T = 12;
      const q = rope.apply(repeated([0.3, -1.2, 0.7, 2], T)).arraySync()[0];
      const k = rope.apply(repeated([1.5, 0.4, -0.9, 0.2], T)).arraySync()[0];
      const dot = (m: number, n: number) => q[m].reduce((s, v, i) => s + v * k[n][i], 0);
      close(dot(5, 2), dot(9, 6));
      close(dot(3, 3), dot(11, 11));
      assert.ok(Math.abs(dot(5, 2) - dot(5, 4)) > 1e-3);
    });
  });

  it('rejects odd head sizes and too long sequences', () => {
    assert.throws(() => new RotaryEmbedding(3, 8), /even/);
    assert.throws(() => tf.tidy(() => rope.apply(tf.zeros([1, 17, 4]))), /longer/);
  });

  it('keeps cos/sin tables and leaks no intermediate tensors', () => {
    const count = tf.memory().numTensors;
    tf.tidy(() => {
      rope.apply(tf.ones([1, 3, 4]));
    });
    assert.equal(tf.memory().numTensors, count);
  });
});
