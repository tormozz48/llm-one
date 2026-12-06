import * as tf from '@tensorflow/tfjs';
// oxlint-disable-next-line import/no-unassigned-import -- registers the backend as a side effect
import '@tensorflow/tfjs-backend-wasm';

export { tf };

/**
 * tfjs runtime setup. Default 'wasm' backend: ~40x faster than the
 * pure-JS 'cpu' backend on an M1.
 */
export class TensorBackend {
  constructor(readonly name: 'wasm' | 'cpu' = 'wasm') {}

  async init(): Promise<void> {
    await tf.setBackend(this.name);
    await tf.ready();
  }
}
