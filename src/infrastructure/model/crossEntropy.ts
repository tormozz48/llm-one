import { tf } from '../tensor/TensorBackend.js';

/**
 * Mean cross-entropy of logits [N, V] against integer targets [N], with a hand-written
 * gradient. Same value as tf.losses.softmaxCrossEntropy with one-hot labels, but far
 * fewer passes over the big [N, V] tensor:
 *
 *   loss     = mean( logSumExp(logits) − logits[target] )
 *   dL/dlogits = (softmax(logits) − oneHot(target)) / N
 *
 * The automatic gradient of the library version builds the same result from a dozen
 * element-wise kernels; with V = 4000 each of them reads and writes 65 MB.
 */
const meanCrossEntropy = tf.customGrad(((
  logits: tf.Tensor2D,
  targets: tf.Tensor1D,
  save: tf.GradSaveFunc,
) => {
  const [N, V] = logits.shape;
  targets = targets.toInt(); // customGrad passes every input as float
  const logSumExp = tf.logSumExp(logits, 1, true);
  // logits[i, target_i], read from the flat tensor at i·V + target_i
  const flat = tf.range(0, N, 1, 'int32').mul(tf.scalar(V, 'int32')).add(targets);
  const picked = tf.gather(logits.reshape([N * V]), flat);
  save([logits, targets, logSumExp]);
  return {
    value: logSumExp.reshape([N]).sub(picked).mean(),
    gradFunc: (dy: tf.Tensor, saved: tf.Tensor[]) => {
      const [l, t, lse] = saved;
      const probabilities = l.sub(lse).exp();
      const grad = probabilities.sub(tf.oneHot(t as tf.Tensor1D, V)).mul(dy.div(N));
      return [grad, tf.zerosLike(t)];
    },
  };
}) as unknown as Parameters<typeof tf.customGrad>[0]);

export function crossEntropy(logits: tf.Tensor2D, targets: tf.Tensor1D): tf.Scalar {
  return meanCrossEntropy(logits, targets) as tf.Scalar;
}
