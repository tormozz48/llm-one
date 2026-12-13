import type { BackendName } from '../tensor/TensorBackend.js';
import type { ModelSpec } from './ModelSpec.js';

/** Passed to every worker at start: which model to build and where to compute it. */
export interface WorkerSetup {
  spec: ModelSpec;
  backend: BackendName;
}

/** Where a worker spent its time on one request, in milliseconds. */
export interface WorkerTimings {
  /** Uploading the received weights into the model's variables. */
  setWeights: number;
  /** Forward + backward pass and reading the gradients back. */
  gradients: number;
}

/** Messages between ParallelTrainer (main thread) and gradient-worker. */
export interface GradientRequest {
  /** 'gradients' (default): loss and gradients; 'loss': forward pass only. */
  kind?: 'gradients' | 'loss';
  weights: Float32Array[];
  inputs: Int32Array;
  targets: Int32Array;
  batchSize: number;
  blockSize: number;
}

export type WorkerMessage =
  | { type: 'ready' }
  | { type: 'result'; loss: number; grads: Float32Array[]; timings: WorkerTimings }
  | { type: 'loss'; loss: number }
  | { type: 'error'; message: string };
