import type { Batch } from '../../domain/dataset/Batch.js';
import type { LanguageModel } from '../../domain/model/LanguageModel.js';
import { tf } from '../tensor/TensorBackend.js';
import { crossEntropy } from './crossEntropy.js';

/**
 * Base class for models built on tfjs. A subclass only defines `forward`:
 * token ids [B, T] -> logits [B, T, V]. Loss, inference and parameter counting
 * are shared by every model we build later (bigram, GPT, ...).
 */
export abstract class TfjsLanguageModel implements LanguageModel {
  abstract readonly name: string;
  abstract readonly contextSize: number;

  constructor(readonly vocabSize: number) {}

  abstract get variables(): tf.Variable[];

  abstract forward(inputs: tf.Tensor2D): tf.Tensor3D;

  parameterCount(): number {
    return this.variables.reduce((n, v) => n + v.size, 0);
  }

  /** Cross-entropy: -log of the probability the model gave to the correct next token. */
  lossTensor(batch: Batch): tf.Scalar {
    const { batchSize: B, blockSize: T } = batch;
    const logits = this.forward(tf.tensor2d(batch.inputs, [B, T], 'int32'));
    const targets = tf.tensor1d(batch.targets, 'int32');
    return crossEntropy(logits.reshape([B * T, this.vocabSize]), targets);
  }

  /** Copies of all parameter values, in `variables` order. */
  getWeights(): Float32Array[] {
    return this.variables.map((v) => Float32Array.from(v.dataSync()));
  }

  setWeights(weights: Float32Array[]): void {
    tf.tidy(() => this.variables.forEach((v, i) => v.assign(tf.tensor(weights[i], v.shape))));
  }

  /**
   * Loss and dL/dp for every parameter, without updating anything. Async because
   * on the GPU (webgpu backend) results can only be read asynchronously.
   */
  async gradients(batch: Batch): Promise<{ loss: number; grads: Float32Array[] }> {
    const { value, grads } = tf.variableGrads(() => this.lossTensor(batch), this.variables);
    const tensors = [value, ...this.variables.map((v) => grads[v.name])];
    try {
      const [loss, ...rest] = await Promise.all(tensors.map((t) => t.data()));
      return { loss: loss[0], grads: rest.map((g) => Float32Array.from(g)) };
    } finally {
      tf.dispose(tensors);
    }
  }

  /** Same as loss, readable on backends without synchronous reads (webgpu). */
  async lossAsync(batch: Batch): Promise<number> {
    const value = tf.tidy(() => this.lossTensor(batch));
    try {
      return (await value.data())[0];
    } finally {
      value.dispose();
    }
  }

  loss(batch: Batch): number {
    return tf.tidy(() => this.lossTensor(batch).dataSync()[0]);
  }

  nextTokenLogits(context: ArrayLike<number>): Float32Array {
    return tf.tidy(() => {
      const T = context.length;
      const logits = this.forward(tf.tensor2d(Int32Array.from(context), [1, T], 'int32'));
      return logits.slice([0, T - 1, 0], [1, 1, this.vocabSize]).dataSync() as Float32Array;
    });
  }

  /**
   * Embedding lookup: row `id` of `table` for every id. Written as
   * oneHot(ids) x table because tf.gather has no gradient on the WASM backend.
   */
  protected embed(ids: tf.Tensor2D, table: tf.Variable): tf.Tensor3D {
    const [B, T] = ids.shape;
    if (tf.getBackend() === 'webgpu') {
      // The GPU backend has the gradient of gather: no [B·T, V] one-hot matrix needed.
      return tf.gather(table, ids.reshape([B * T])).reshape([B, T, table.shape[1]!]);
    }
    const oneHot = tf.oneHot(ids.reshape([B * T]), this.vocabSize).toFloat();
    return tf.matMul(oneHot, table).reshape([B, T, table.shape[1]!]);
  }
}
