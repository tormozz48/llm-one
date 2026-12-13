import { tf } from '../../tensor/TensorBackend.js';
import type { Initializer, Module } from './Module.js';

/** y = x·W + b, applied to the last axis of x (any rank). Llama layers have no b. */
export class Linear implements Module {
  readonly weight: tf.Variable;
  readonly bias?: tf.Variable;

  /** @param std weight init; GPT-2 uses 0.02 and scales residual projections down further */
  constructor(
    readonly inputs: number,
    readonly outputs: number,
    init: Initializer,
    std = 0.02,
    bias = true,
  ) {
    this.weight = init.normal([inputs, outputs], std);
    if (bias) this.bias = init.constant([outputs], 0);
  }

  get variables(): tf.Variable[] {
    return this.bias ? [this.weight, this.bias] : [this.weight];
  }

  apply<T extends tf.Tensor>(x: T): T {
    const shape = x.shape;
    const flat = x.reshape([-1, this.inputs]) as tf.Tensor2D;
    const product = tf.matMul(flat, this.weight);
    const y = this.bias ? product.add(this.bias) : product;
    return y.reshape([...shape.slice(0, -1), this.outputs]) as T;
  }
}
