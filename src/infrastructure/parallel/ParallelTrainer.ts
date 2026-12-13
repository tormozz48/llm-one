import type { Batch } from '../../domain/dataset/Batch.js';
import type { LossEvaluator, ModelTrainer } from '../../domain/model/LanguageModel.js';
import type { TfjsLanguageModel } from '../model/TfjsLanguageModel.js';
import { AdamW, type AdamWSettings, type AdamWState } from '../../domain/training/AdamW.js';
import { clipByGlobalNorm } from '../../domain/training/gradientClipping.js';
import { WeightAverage } from '../../domain/training/WeightAverage.js';
import {
  ConstantSchedule,
  type LearningRateSchedule,
} from '../../domain/training/LearningRateSchedule.js';
import type { BackendName } from '../tensor/TensorBackend.js';
import { GradientWorker } from './GradientWorker.js';
import type { ModelSpec } from './ModelSpec.js';

/**
 * Data-parallel training on CPU cores. Every step:
 *
 *   1. split the batch into one slice per worker thread;
 *   2. each worker gets the current weights, computes loss and gradients on its slice;
 *   3. the main thread averages the gradients (weighted by slice size), clips them by
 *      global norm and applies one AdamW update with the scheduled learning rate.
 *
 * The averaged gradient equals the gradient of the whole batch, so this is the same
 * training as TfjsTrainer, only computed on several cores at once. Workers may use a
 * different tfjs backend than the main thread, e.g. 'webgpu' to compute on the GPU
 * while the main thread (Adam, evaluation, generation) stays on 'wasm'.
 */
const copy = (xs: Float32Array[]) => xs.map((x) => x.slice());

export interface ParallelTrainerOptions {
  /** Also keep an exponential moving average of the weights with this decay (e.g. 0.999). */
  emaDecay?: number;
  workers: number;
  /** Backend of the worker threads; the main thread keeps its own. Default 'wasm'. */
  backend?: BackendName;
  /** A fixed learning rate or a schedule over optimizer steps. */
  learningRate: number | LearningRateSchedule;
  /** Defaults: β1 0.9, β2 0.999, ε 1e-8, no weight decay (plain Adam). */
  adamW?: Partial<AdamWSettings>;
  /** Clip the global gradient norm to this value. Default: no clipping. */
  clipNorm?: number;
  /** Continue from a checkpoint's optimizer state. */
  optimizerState?: AdamWState;
}

export interface StepStats {
  loss: number;
  learningRate: number;
  /** Global gradient norm before clipping. */
  gradNorm: number;
  /** Where the step's time went, in milliseconds. */
  timings: StepTimings;
}

export interface StepTimings {
  /** Waiting for the workers, including sending weights and receiving gradients. */
  workers: number;
  /** Inside the slowest worker: uploading weights, computing gradients. */
  workerSetWeights: number;
  workerGradients: number;
  /** Main thread: averaging, clipping, AdamW, copying weights into its model. */
  average: number;
  clip: number;
  optimizer: number;
  setWeights: number;
}

export class ParallelTrainer implements ModelTrainer, LossEvaluator {
  /** The current weights; the main thread's model gets a copy after every step. */
  private readonly weights: Float32Array[];
  private stats?: StepStats;
  private readonly average?: WeightAverage;

  private constructor(
    private readonly model: TfjsLanguageModel,
    private readonly workers: GradientWorker[],
    private readonly optimizer: AdamW,
    private readonly schedule: LearningRateSchedule,
    private readonly clipNorm: number,
    emaDecay?: number,
  ) {
    this.weights = model.getWeights();
    if (emaDecay !== undefined) this.average = new WeightAverage(this.weights, emaDecay);
  }

  /** @param spec must describe the same model as `model` (workers rebuild it from this) */
  static async create(
    model: TfjsLanguageModel,
    spec: ModelSpec,
    options: ParallelTrainerOptions,
  ): Promise<ParallelTrainer> {
    const setup = { spec, backend: options.backend ?? 'wasm' };
    const workers = Array.from({ length: options.workers }, () => new GradientWorker(setup));
    await Promise.all(workers.map((w) => w.ready));
    const { variables } = model;
    const optimizer = new AdamW(
      { beta1: 0.9, beta2: 0.999, epsilon: 1e-8, weightDecay: 0, ...options.adamW },
      // Decay matrices (rank ≥ 2), not biases or LayerNorm gains and shifts.
      variables.map((v) => v.rank >= 2),
      variables.map((v) => v.size),
      options.optimizerState,
    );
    const { learningRate } = options;
    const schedule =
      typeof learningRate === 'number' ? new ConstantSchedule(learningRate) : learningRate;
    return new ParallelTrainer(
      model,
      workers,
      optimizer,
      schedule,
      options.clipNorm ?? Infinity,
      options.emaDecay,
    );
  }

  get workerCount(): number {
    return this.workers.length;
  }

  /** Loss, learning rate and gradient norm of the last step. */
  get lastStep(): StepStats | undefined {
    return this.stats;
  }

  /** Copies of the weights and optimizer state, for a checkpoint. */
  snapshot(): { weights: Float32Array[]; optimizer: AdamWState } {
    const { step, m, v } = this.optimizer.state;
    return { weights: copy(this.weights), optimizer: { step, m: copy(m), v: copy(v) } };
  }

  async step(batch: Batch): Promise<number> {
    const t0 = performance.now();
    const slices = batch.split(Math.min(this.workers.length, batch.batchSize));
    const results = await Promise.all(
      slices.map((slice, i) => this.workers[i].gradients(this.weights, slice)),
    );
    const t1 = performance.now();

    const shares = slices.map((s) => s.batchSize / batch.batchSize);
    const loss = results.reduce((sum, r, i) => sum + shares[i] * r.loss, 0);
    const averaged = this.weights.map((w, p) => {
      const sum = new Float32Array(w.length);
      results.forEach((r, i) => {
        const g = r.grads[p];
        for (let j = 0; j < sum.length; j++) sum[j] += shares[i] * g[j];
      });
      return sum;
    });

    const t2 = performance.now();
    const gradNorm = clipByGlobalNorm(averaged, this.clipNorm);
    const t3 = performance.now();
    const learningRate = this.schedule.at(this.optimizer.stepCount);
    this.optimizer.step(this.weights, averaged, learningRate);
    this.average?.update(this.weights);
    const t4 = performance.now();
    this.model.setWeights(this.weights);
    const t5 = performance.now();
    const slowest = results.reduce((a, b) =>
      a.timings.setWeights + a.timings.gradients > b.timings.setWeights + b.timings.gradients
        ? a
        : b,
    ).timings;
    const timings = {
      workers: t1 - t0,
      workerSetWeights: slowest.setWeights,
      workerGradients: slowest.gradients,
      average: t2 - t1,
      clip: t3 - t2,
      optimizer: t4 - t3,
      setWeights: t5 - t4,
    };
    this.stats = { loss, learningRate, gradNorm, timings };
    return loss;
  }

  /**
   * Loss of a batch with the current weights, computed by the first worker (on the GPU
   * when the workers use it) instead of the main thread.
   */
  loss(batch: Batch): Promise<number> {
    return this.workers[0].loss(this.weights, batch);
  }

  /** A copy of the averaged weights, when emaDecay was given. */
  averagedWeights(): Float32Array[] | undefined {
    return this.average && copy(this.average.weights);
  }

  /** Evaluates the averaged weights in the first worker, like loss() does the current ones. */
  averageEvaluator(): LossEvaluator | undefined {
    const average = this.average;
    return average && { loss: (batch) => this.workers[0].loss(average.weights, batch) };
  }

  async close(): Promise<void> {
    await Promise.all(this.workers.map((w) => w.terminate()));
  }
}
