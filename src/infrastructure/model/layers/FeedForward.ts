import { tf } from '../../tensor/TensorBackend.js';
import { Linear } from './Linear.js';
import type { Initializer, Module } from './Module.js';

/**
 * Position-wise MLP: C -> 4C -> GELU -> C. Attention moves information between
 * positions; this layer processes it within each position.
 */
export class FeedForward implements Module {
  private readonly up: Linear;
  private readonly down: Linear;

  constructor(embedSize: number, init: Initializer, residualStd: number) {
    this.up = new Linear(embedSize, 4 * embedSize, init);
    this.down = new Linear(4 * embedSize, embedSize, init, residualStd);
  }

  get variables(): tf.Variable[] {
    return [...this.up.variables, ...this.down.variables];
  }

  apply(x: tf.Tensor3D): tf.Tensor3D {
    return this.down.apply(FeedForward.gelu(this.up.apply(x)));
  }

  /** GELU (tanh approximation, as in GPT-2): a smooth ReLU. */
  static gelu<T extends tf.Tensor>(x: T): T {
    const inner = x.add(x.pow(3).mul(0.044715)).mul(Math.sqrt(2 / Math.PI));
    return x.mul(0.5).mul(inner.tanh().add(1)) as T;
  }
}
