import type { BackendName } from '../tensor/TensorBackend.js';
import type { ModelSpec } from './ModelSpec.js';

/** Passed to every worker at start: which model to build and where to compute it. */
export interface WorkerSetup {
  spec: ModelSpec;
  backend: BackendName;
}

/** Messages between ParallelTrainer (main thread) and gradient-worker. */
export interface GradientRequest {
  weights: Float32Array[];
  inputs: Int32Array;
  targets: Int32Array;
  batchSize: number;
  blockSize: number;
}

export type WorkerMessage =
  | { type: 'ready' }
  | { type: 'result'; loss: number; grads: Float32Array[] }
  | { type: 'error'; message: string };
