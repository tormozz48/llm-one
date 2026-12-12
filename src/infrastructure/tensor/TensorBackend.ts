import * as tf from '@tensorflow/tfjs';
// oxlint-disable-next-line import/no-unassigned-import -- registers the backend as a side effect
import '@tensorflow/tfjs-backend-wasm';

export { tf };

export type BackendName = 'wasm' | 'cpu' | 'webgpu';

/**
 * tfjs runtime setup.
 * - 'wasm' (default): ~40x faster than the pure-JS 'cpu' backend on an M1, one thread.
 * - 'webgpu': runs on the GPU through Dawn (the `webgpu` package). Much faster, but
 *   tensors can only be read asynchronously (`await t.data()`, no `dataSync()`).
 */
export class TensorBackend {
  constructor(readonly name: BackendName = 'wasm') {}

  async init(): Promise<void> {
    if (this.name === 'webgpu') await TensorBackend.installWebGpu();
    await tf.setBackend(this.name);
    await tf.ready();
  }

  /** True when this machine has a GPU that WebGPU can use. */
  static async webgpuAvailable(): Promise<boolean> {
    try {
      const { create } = await import('webgpu');
      return (await create([]).requestAdapter()) !== null;
    } catch {
      return false;
    }
  }

  /**
   * Node has no `navigator.gpu`: provide it from Dawn, then load the tfjs backend,
   * which registers itself only if `navigator.gpu` already exists.
   */
  private static async installWebGpu(): Promise<void> {
    if (!('gpu' in globalThis.navigator)) {
      const { create, globals } = await import('webgpu');
      Object.assign(globalThis, globals);
      Object.defineProperty(globalThis.navigator, 'gpu', { value: create([]), configurable: true });
    }
    await import('@tensorflow/tfjs-backend-webgpu');
  }
}
