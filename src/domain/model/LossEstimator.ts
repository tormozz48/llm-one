import type { TokenDataset } from '../dataset/TokenDataset.js';
import type { Random } from '../dataset/Random.js';
import type { LanguageModel, LossEvaluator } from './LanguageModel.js';

/** Averages a model's loss over several random batches: one batch is too noisy. */
export class LossEstimator {
  constructor(
    private readonly batches: number,
    private readonly batchSize: number,
    private readonly blockSize: number,
  ) {}

  estimate(model: LanguageModel, dataset: TokenDataset, random: Random): number {
    let total = 0;
    for (let i = 0; i < this.batches; i++) {
      total += model.loss(dataset.sampleBatch(this.batchSize, this.blockSize, random));
    }
    return total / this.batches;
  }

  /** Same, for an evaluator that may be asynchronous. */
  async estimateAsync(
    evaluator: LossEvaluator,
    dataset: TokenDataset,
    random: Random,
  ): Promise<number> {
    let total = 0;
    for (let i = 0; i < this.batches; i++) {
      total += await evaluator.loss(dataset.sampleBatch(this.batchSize, this.blockSize, random));
    }
    return total / this.batches;
  }
}
