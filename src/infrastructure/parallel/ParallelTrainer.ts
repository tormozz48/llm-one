import type { Batch } from '../../domain/dataset/Batch.js';
import type { ModelTrainer } from '../../domain/model/LanguageModel.js';
import type { TfjsLanguageModel } from '../model/TfjsLanguageModel.js';
import { type BackendName, tf } from '../tensor/TensorBackend.js';
import { GradientWorker } from './GradientWorker.js';
import type { ModelSpec } from './ModelSpec.js';

/**
 * Data-parallel training on CPU cores. Every step:
 *
 *   1. split the batch into one slice per worker thread;
 *   2. each worker gets the current weights, computes loss and gradients on its slice;
 *   3. the main thread averages the gradients (weighted by slice size) and applies
 *      one Adam update to its own model.
 *
 * The averaged gradient equals the gradient of the whole batch, so this is the same
 * training as TfjsTrainer, only computed on several cores at once. Workers may use a
 * different tfjs backend than the main thread, e.g. 'webgpu' to compute on the GPU
 * while the main thread (Adam, evaluation, generation) stays on 'wasm'.
 */
export class ParallelTrainer implements ModelTrainer {
  private readonly optimizer: tf.Optimizer;

  private constructor(
    private readonly model: TfjsLanguageModel,
    private readonly workers: GradientWorker[],
    learningRate: number,
  ) {
    this.optimizer = tf.train.adam(learningRate);
  }

  /** @param spec must describe the same model as `model` (workers rebuild it from this) */
  static async create(
    model: TfjsLanguageModel,
    spec: ModelSpec,
    options: { workers: number; learningRate: number; backend?: BackendName },
  ): Promise<ParallelTrainer> {
    const setup = { spec, backend: options.backend ?? 'wasm' };
    const workers = Array.from({ length: options.workers }, () => new GradientWorker(setup));
    await Promise.all(workers.map((w) => w.ready));
    return new ParallelTrainer(model, workers, options.learningRate);
  }

  get workerCount(): number {
    return this.workers.length;
  }

  async step(batch: Batch): Promise<number> {
    const weights = this.model.getWeights();
    const slices = batch.split(Math.min(this.workers.length, batch.batchSize));
    const results = await Promise.all(
      slices.map((slice, i) => this.workers[i].gradients(weights, slice)),
    );

    const shares = slices.map((s) => s.batchSize / batch.batchSize);
    const loss = results.reduce((sum, r, i) => sum + shares[i] * r.loss, 0);
    const averaged = weights.map((w, p) => {
      const sum = new Float32Array(w.length);
      results.forEach((r, i) => {
        const g = r.grads[p];
        for (let j = 0; j < sum.length; j++) sum[j] += shares[i] * g[j];
      });
      return sum;
    });

    tf.tidy(() =>
      this.optimizer.applyGradients(
        this.model.variables.map((v, p) => ({
          name: v.name,
          tensor: tf.tensor(averaged[p], v.shape),
        })),
      ),
    );
    return loss;
  }

  async close(): Promise<void> {
    await Promise.all(this.workers.map((w) => w.terminate()));
  }
}
