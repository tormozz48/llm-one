import { parentPort, workerData } from 'node:worker_threads';
import { Batch } from '../../domain/dataset/Batch.js';
import { TensorBackend } from '../tensor/TensorBackend.js';
import { createModel, type ModelSpec } from './ModelSpec.js';
import type { GradientRequest, WorkerMessage } from './protocol.js';

// Runs in its own thread with its own tfjs instance: receives current weights and a
// slice of the batch, sends back the loss and the gradients for that slice.
if (!parentPort) throw new Error('gradient-worker must run in a worker thread');
const port = parentPort;

await new TensorBackend().init();
const model = createModel(workerData as ModelSpec);

port.on('message', (request: GradientRequest) => {
  let reply: WorkerMessage;
  try {
    model.setWeights(request.weights);
    const batch = new Batch(request.inputs, request.targets, request.batchSize, request.blockSize);
    reply = { type: 'result', ...model.gradients(batch) };
  } catch (error) {
    reply = { type: 'error', message: String(error) };
  }
  const transfer = reply.type === 'result' ? reply.grads.map((g) => g.buffer as ArrayBuffer) : [];
  port.postMessage(reply, transfer);
});
port.postMessage({ type: 'ready' } satisfies WorkerMessage);
