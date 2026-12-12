import type { Batch } from '../../domain/dataset/Batch.js';
import type { LanguageModel } from '../../domain/model/LanguageModel.js';
import { tf } from '../tensor/TensorBackend.js';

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
    const labels = tf.oneHot(tf.tensor1d(batch.targets, 'int32'), this.vocabSize);
    return tf.losses.softmaxCrossEntropy(labels, logits.reshape([B * T, this.vocabSize]));
  }

  /** Copies of all parameter values, in `variables` order. */
  getWeights(): Float32Array[] {
    return this.variables.map((v) => Float32Array.from(v.dataSync()));
  }

  setWeights(weights: Float32Array[]): void {
    tf.tidy(() => this.variables.forEach((v, i) => v.assign(tf.tensor(weights[i], v.shape))));
  }

  /** Loss and dL/dp for every parameter, without updating anything. */
  gradients(batch: Batch): { loss: number; grads: Float32Array[] } {
    return tf.tidy(() => {
      const { value, grads } = tf.variableGrads(() => this.lossTensor(batch), this.variables);
      return {
        loss: value.dataSync()[0],
        grads: this.variables.map((v) => Float32Array.from(grads[v.name].dataSync())),
      };
    });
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
    const oneHot = tf.oneHot(ids.reshape([B * T]), this.vocabSize).toFloat();
    return tf.matMul(oneHot, table).reshape([B, T, table.shape[1]!]);
  }
}
