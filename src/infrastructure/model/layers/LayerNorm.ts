import { tf } from '../../tensor/TensorBackend.js';
import type { Initializer } from './Module.js';
import type { Norm } from './Norm.js';

/**
 * Normalizes every position's vector to mean 0 and variance 1, then rescales
 * with learned gain (γ) and shift (β). Keeps activations in a stable range no
 * matter how deep the network is.
 */
export class LayerNorm implements Norm {
  readonly gain: tf.Variable;
  readonly shift: tf.Variable;

  constructor(
    size: number,
    init: Initializer,
    private readonly epsilon = 1e-5,
  ) {
    this.gain = init.constant([size], 1);
    this.shift = init.constant([size], 0);
  }

  get variables(): tf.Variable[] {
    return [this.gain, this.shift];
  }

  apply<T extends tf.Tensor>(x: T): T {
    const { mean, variance } = tf.moments(x, -1, true);
    const normalized = x.sub(mean).div(variance.add(this.epsilon).sqrt());
    return normalized.mul(this.gain).add(this.shift) as T;
  }
}
