import type { Batch } from '../dataset/Batch.js';
import type { TokenDataset } from '../dataset/TokenDataset.js';
import type { LanguageModel } from './LanguageModel.js';

/**
 * Bigram model without any training: P(next | current) is just how often `next`
 * followed `current` in the training text. It is the best a bigram model can do,
 * so it is the target the trained (gradient-descent) bigram should reach.
 */
export class CountingBigramModel implements LanguageModel {
  readonly name = 'counting bigram';
  readonly contextSize = 1;
  /** logProbs[a * V + b] = log P(b | a) */
  private readonly logProbs: Float32Array;

  /** @param smoothing added to every count so unseen pairs keep a small probability */
  constructor(
    readonly vocabSize: number,
    dataset: TokenDataset,
    smoothing = 1,
  ) {
    const V = vocabSize;
    const counts = new Float64Array(V * V).fill(smoothing);
    const { tokens } = dataset;
    for (let i = 0; i + 1 < tokens.length; i++) counts[tokens[i] * V + tokens[i + 1]]++;

    this.logProbs = new Float32Array(V * V);
    for (let a = 0; a < V; a++) {
      let rowSum = 0;
      for (let b = 0; b < V; b++) rowSum += counts[a * V + b];
      for (let b = 0; b < V; b++) this.logProbs[a * V + b] = Math.log(counts[a * V + b] / rowSum);
    }
  }

  parameterCount(): number {
    return this.vocabSize * this.vocabSize;
  }

  nextTokenLogits(context: ArrayLike<number>): Float32Array {
    const a = context[context.length - 1];
    // Log-probabilities are valid logits: softmax(log p) = p.
    return this.logProbs.slice(a * this.vocabSize, (a + 1) * this.vocabSize);
  }

  loss(batch: Batch): number {
    let total = 0;
    for (let i = 0; i < batch.inputs.length; i++) {
      total -= this.logProbs[batch.inputs[i] * this.vocabSize + batch.targets[i]];
    }
    return total / batch.inputs.length;
  }
}
