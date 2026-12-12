import { tf } from '../../tensor/TensorBackend.js';

/** A building block with trainable tensors. */
export interface Module {
  readonly variables: tf.Variable[];
}

/** Creates trainable tensors deterministically: every call uses the next seed. */
export class Initializer {
  constructor(private seed: number) {}

  normal(shape: number[], std: number): tf.Variable {
    return tf.variable(tf.randomNormal(shape, 0, std, 'float32', this.seed++));
  }

  constant(shape: number[], value: number): tf.Variable {
    return tf.variable(tf.fill(shape, value));
  }
}
