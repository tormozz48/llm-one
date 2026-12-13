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

/**
 * SwiGLU feed-forward (Shazeer 2020; PaLM, Llama): two parallel projections, one of
 * them passed through SiLU, act as a learned gate on the other:
 *
 *   y = down( silu(gate(x)) ⊙ up(x) ),   silu(z) = z · sigmoid(z)
 *
 * Three matrices instead of two, so the hidden size is 8C/3 instead of 4C to keep the
 * parameter count the same (rounded up to a multiple of 64, as Llama does). No biases.
 */
export class SwiGluFeedForward implements Module {
  readonly hiddenSize: number;
  private readonly gate: Linear;
  private readonly up: Linear;
  private readonly down: Linear;

  constructor(embedSize: number, init: Initializer, residualStd: number) {
    this.hiddenSize = Math.ceil((8 * embedSize) / 3 / 64) * 64;
    this.gate = new Linear(embedSize, this.hiddenSize, init, 0.02, false);
    this.up = new Linear(embedSize, this.hiddenSize, init, 0.02, false);
    this.down = new Linear(this.hiddenSize, embedSize, init, residualStd, false);
  }

  get variables(): tf.Variable[] {
    return [...this.gate.variables, ...this.up.variables, ...this.down.variables];
  }

  apply(x: tf.Tensor3D): tf.Tensor3D {
    return this.down.apply(SwiGluFeedForward.silu(this.gate.apply(x)).mul(this.up.apply(x)));
  }

  /** SiLU (swish): z · sigmoid(z), smooth like GELU. */
  static silu<T extends tf.Tensor>(z: T): T {
    return z.mul(tf.sigmoid(z)) as T;
  }
}

export type FeedForwardKind = 'gelu' | 'swiglu';

export function createFeedForward(
  kind: FeedForwardKind,
  embedSize: number,
  init: Initializer,
  residualStd: number,
): Module & { apply(x: tf.Tensor3D): tf.Tensor3D } {
  return kind === 'swiglu'
    ? new SwiGluFeedForward(embedSize, init, residualStd)
    : new FeedForward(embedSize, init, residualStd);
}
