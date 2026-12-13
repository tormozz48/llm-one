import { Worker } from 'node:worker_threads';
import type { Batch } from '../../domain/dataset/Batch.js';
import type { GradientRequest, WorkerMessage, WorkerSetup, WorkerTimings } from './protocol.js';

/** Main-thread handle of one gradient worker: request/response over postMessage. */
export class GradientWorker {
  private readonly worker: Worker;
  private pending?: { resolve: (m: WorkerMessage) => void; reject: (e: Error) => void };
  readonly ready: Promise<void>;

  constructor(setup: WorkerSetup) {
    this.worker = new Worker(new URL('gradient-worker.ts', import.meta.url), { workerData: setup });
    this.ready = new Promise((resolve, reject) => {
      this.pending = { resolve: () => resolve(), reject };
    });
    this.worker.on('message', (m: WorkerMessage) => this.settle((p) => p.resolve(m)));
    this.worker.on('error', (e) => this.settle((p) => p.reject(e)));
  }

  async gradients(
    weights: Float32Array[],
    batch: Batch,
  ): Promise<{ loss: number; grads: Float32Array[]; timings: WorkerTimings }> {
    const reply = await this.request('gradients', weights, batch);
    if (reply.type !== 'result') throw new Error(`gradient worker: unexpected ${reply.type}`);
    return reply;
  }

  /** Loss of the batch with these weights: a forward pass in the worker. */
  async loss(weights: Float32Array[], batch: Batch): Promise<number> {
    const reply = await this.request('loss', weights, batch);
    if (reply.type !== 'loss') throw new Error(`gradient worker: unexpected ${reply.type}`);
    return reply.loss;
  }

  async terminate(): Promise<void> {
    await this.worker.terminate();
  }

  private async request(
    kind: GradientRequest['kind'],
    weights: Float32Array[],
    batch: Batch,
  ): Promise<WorkerMessage> {
    const request: GradientRequest = {
      kind,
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
    return reply;
  }

  private settle(action: (p: NonNullable<GradientWorker['pending']>) => void): void {
    const pending = this.pending;
    this.pending = undefined;
    if (pending) action(pending);
  }
}
