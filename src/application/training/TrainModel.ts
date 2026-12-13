import type { Random } from '../../domain/dataset/Random.js';
import type { TokenDataset } from '../../domain/dataset/TokenDataset.js';
import type {
  LanguageModel,
  LossEvaluator,
  ModelTrainer,
} from '../../domain/model/LanguageModel.js';
import type { LossEstimator } from '../../domain/model/LossEstimator.js';

export interface TrainingSettings {
  steps: number;
  batchSize: number;
  blockSize: number;
  evalInterval: number;
}

export interface TrainingReport {
  step: number;
  trainLoss: number;
  valLoss: number;
  msPerStep: number;
}

/** Use case: the training loop. Sample a batch, take a gradient step, repeat; evaluate now and then. */
export class TrainModel {
  constructor(
    private readonly model: LanguageModel,
    private readonly trainer: ModelTrainer,
    private readonly estimator: LossEstimator,
    private readonly settings: TrainingSettings,
    /** Computes evaluation losses; default the model itself, on this thread. */
    private readonly evaluator: LossEvaluator = model,
  ) {}

  async execute(
    data: { train: TokenDataset; val: TokenDataset },
    random: Random,
    onReport: (r: TrainingReport) => unknown,
    /** Continue a run from this step (e.g. after loading a checkpoint). */
    startStep = 0,
  ): Promise<void> {
    const { steps, batchSize, blockSize, evalInterval } = this.settings;
    let start = performance.now();
    for (let step = startStep; step <= steps; step++) {
      if (step % evalInterval === 0 || step === steps) {
        const msPerStep = step === startStep ? 0 : (performance.now() - start) / evalInterval;
        await onReport({
          step,
          trainLoss: await this.estimator.estimateAsync(this.evaluator, data.train, random),
          valLoss: await this.estimator.estimateAsync(this.evaluator, data.val, random),
          msPerStep,
        });
        start = performance.now();
      }
      if (step < steps)
        await this.trainer.step(data.train.sampleBatch(batchSize, blockSize, random));
    }
  }
}
