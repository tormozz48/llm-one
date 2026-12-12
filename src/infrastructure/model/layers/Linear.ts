import { tf } from '../../tensor/TensorBackend.js';
import type { Initializer, Module } from './Module.js';

/** y = x·W + b, applied to the last axis of x (any rank). */
export class Linear implements Module {
  readonly weight: tf.Variable;
  readonly bias: tf.Variable;

  /** @param std weight init; GPT-2 uses 0.02 and scales residual projections down further */
  constructor(
    readonly inputs: number,
    readonly outputs: number,
    init: Initializer,
    std = 0.02,
  ) {
    this.weight = init.normal([inputs, outputs], std);
    this.bias = init.constant([outputs], 0);
  }

  get variables(): tf.Variable[] {
    return [this.weight, this.bias];
  }

  apply<T extends tf.Tensor>(x: T): T {
    const shape = x.shape;
    const flat = x.reshape([-1, this.inputs]) as tf.Tensor2D;
    const y = tf.matMul(flat, this.weight).add(this.bias);
    return y.reshape([...shape.slice(0, -1), this.outputs]) as T;
  }
}
