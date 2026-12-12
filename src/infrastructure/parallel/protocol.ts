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
