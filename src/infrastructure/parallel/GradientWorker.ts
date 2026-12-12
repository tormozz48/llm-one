import { Worker } from 'node:worker_threads';
import type { Batch } from '../../domain/dataset/Batch.js';
import type { ModelSpec } from './ModelSpec.js';
import type { GradientRequest, WorkerMessage } from './protocol.js';

/** Main-thread handle of one gradient worker: request/response over postMessage. */
export class GradientWorker {
  private readonly worker: Worker;
  private pending?: { resolve: (m: WorkerMessage) => void; reject: (e: Error) => void };
  readonly ready: Promise<void>;

  constructor(spec: ModelSpec) {
    this.worker = new Worker(new URL('gradient-worker.ts', import.meta.url), { workerData: spec });
    this.ready = new Promise((resolve, reject) => {
      this.pending = { resolve: () => resolve(), reject };
    });
    this.worker.on('message', (m: WorkerMessage) => this.settle((p) => p.resolve(m)));
    this.worker.on('error', (e) => this.settle((p) => p.reject(e)));
  }

  async gradients(
    weights: Float32Array[],
    batch: Batch,
  ): Promise<{ loss: number; grads: Float32Array[] }> {
    const request: GradientRequest = {
      weights,
      inputs: batch.inputs.slice(),
      targets: batch.targets.slice(),
      batchSize: batch.batchSize,
      blockSize: batch.blockSize,
    };
    const reply = await new Promise<WorkerMessage>((resolve, reject) => {
      this.pending = { resolve, reject };
      // oxlint-disable-next-line unicorn/require-post-message-target-origin -- Node worker, not window
      this.worker.postMessage(request);
    });
    if (reply.type === 'error') throw new Error(`gradient worker: ${reply.message}`);
    if (reply.type !== 'result') throw new Error(`gradient worker: unexpected ${reply.type}`);
    return reply;
  }

  async terminate(): Promise<void> {
    await this.worker.terminate();
  }

  private settle(action: (p: NonNullable<GradientWorker['pending']>) => void): void {
    const pending = this.pending;
    this.pending = undefined;
    if (pending) action(pending);
  }
}
