import assert from 'node:assert/strict';
import { before, describe, it } from 'node:test';
import { crossEntropy } from '../../domain/autograd/functional.js';
import { Value } from '../../domain/autograd/Value.js';
import { TensorBackend, tf } from './TensorBackend.js';

describe('own autograd vs tfjs', () => {
  before(async () => {
    await new TensorBackend().init();
  });

  it('gives the same gradients for a tanh neuron', () => {
    const xs = [2, 0, -3, 1, 6.88];
    const v = xs.map((x) => new Value(x));
    v[0].mul(v[2]).add(v[1].mul(v[3])).add(v[4]).tanh().backward();
    const g = tf.grads((x1, x2, w1, w2, b) => x1.mul(w1).add(x2.mul(w2)).add(b).tanh())(
      xs.map((x) => tf.scalar(x)),
    );
    v.forEach((value, i) => assert.ok(Math.abs(value.grad - g[i].dataSync()[0]) < 1e-5));
  });

  it('gives the same cross-entropy gradient as tf.losses.softmaxCrossEntropy', () => {
    const logits = [0.5, -1, 2, 0.1];
    const own = logits.map((x) => new Value(x));
    crossEntropy(own, 2).backward();
    const g = tf.grad((z: tf.Tensor) =>
      tf.losses.softmaxCrossEntropy(tf.oneHot([2], 4), z.reshape([1, 4])),
    )(tf.tensor1d(logits));
    const fromTf = g.dataSync();
    own.forEach((value, i) => assert.ok(Math.abs(value.grad - fromTf[i]) < 1e-5));
  });
});
