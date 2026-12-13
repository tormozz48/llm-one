import { tf } from '../../tensor/TensorBackend.js';
import type { Initializer } from './Module.js';
import type { Norm } from './Norm.js';

/**
 * RMSNorm (Zhang & Sennrich 2019; Llama, Mistral, Qwen): divides every position's
 * vector by its root mean square and rescales with a learned gain. Unlike LayerNorm it
 * does not subtract the mean and has no shift: fewer operations, same stability.
 *
 *   y = x / sqrt(mean(x²) + ε) · γ
 */
export class RmsNorm implements Norm {
  readonly gain: tf.Variable;

  constructor(
    size: number,
    init: Initializer,
    private readonly epsilon = 1e-5,
  ) {
    this.gain = init.constant([size], 1);
  }

  get variables(): tf.Variable[] {
    return [this.gain];
  }

  apply<T extends tf.Tensor>(x: T): T {
    const meanSquare = x.square().mean(-1, true);
    return x.div(meanSquare.add(this.epsilon).sqrt()).mul(this.gain) as T;
  }
}
