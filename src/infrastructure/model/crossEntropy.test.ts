import assert from 'node:assert/strict';
import { before, describe, it } from 'node:test';
import { TensorBackend, tf } from '../tensor/TensorBackend.js';
import { crossEntropy } from './crossEntropy.js';

const logits = () => tf.randomNormal([6, 5], 0, 2, 'float32', 7) as tf.Tensor2D;
const targets = () => tf.tensor1d([0, 4, 2, 2, 1, 3], 'int32');
const reference = (l: tf.Tensor2D, t: tf.Tensor1D) =>
  tf.losses.softmaxCrossEntropy(tf.oneHot(t, 5), l) as tf.Scalar;

describe('crossEntropy', () => {
  before(async () => {
    await new TensorBackend().init();
  });

  it('has the same value as the library softmax cross-entropy', () => {
    tf.tidy(() => {
      const [ours, theirs] = [crossEntropy(logits(), targets()), reference(logits(), targets())];
      assert.ok(Math.abs(ours.dataSync()[0] - theirs.dataSync()[0]) < 1e-5);
    });
  });

  it('has the same gradient: (softmax − one-hot) / N', () => {
    tf.tidy(() => {
      const t = targets();
      const ours = tf.grad((l: tf.Tensor) => crossEntropy(l as tf.Tensor2D, t))(logits());
      const theirs = tf.grad((l: tf.Tensor) => reference(l as tf.Tensor2D, t))(logits());
      const diff = ours.sub(theirs).abs().max().dataSync()[0];
      assert.ok(diff < 1e-6, `max gradient difference ${diff}`);
      const rowSums = ours.sum(1).dataSync();
      rowSums.forEach((s) => assert.ok(Math.abs(s) < 1e-6)); // softmax and one-hot both sum to 1
    });
  });
});
