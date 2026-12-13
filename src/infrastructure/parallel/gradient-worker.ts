import { parentPort, workerData } from 'node:worker_threads';
import { Batch } from '../../domain/dataset/Batch.js';
import { TensorBackend } from '../tensor/TensorBackend.js';
import { createModel } from './ModelSpec.js';
import type { GradientRequest, WorkerMessage, WorkerSetup } from './protocol.js';

// Runs in its own thread with its own tfjs instance: receives current weights and a
// slice of the batch, sends back the loss and the gradients for that slice.
if (!parentPort) throw new Error('gradient-worker must run in a worker thread');
const port = parentPort;

const setup = workerData as WorkerSetup;
await new TensorBackend(setup.backend).init();
const model = createModel(setup.spec);

port.on('message', async (request: GradientRequest) => {
  let reply: WorkerMessage;
  try {
    const started = performance.now();
    model.setWeights(request.weights);
    const weightsSet = performance.now();
    const batch = new Batch(request.inputs, request.targets, request.batchSize, request.blockSize);
    if (request.kind === 'loss') {
      reply = { type: 'loss', loss: await model.lossAsync(batch) };
    } else {
      const result = await model.gradients(batch);
      const timings = {
        setWeights: weightsSet - started,
        gradients: performance.now() - weightsSet,
      };
      reply = { type: 'result', ...result, timings };
    }
  } catch (error) {
    reply = { type: 'error', message: String(error) };
  }
  const transfer = reply.type === 'result' ? reply.grads.map((g) => g.buffer as ArrayBuffer) : [];
  port.postMessage(reply, transfer);
});
port.postMessage({ type: 'ready' } satisfies WorkerMessage);
