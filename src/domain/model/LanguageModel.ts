import type { Batch } from '../dataset/Batch.js';

/** Anything that scores the next token given the previous ones. */
export interface LanguageModel {
  readonly name: string;
  readonly vocabSize: number;
  /** Longest context the model looks at; longer contexts are cropped from the left. */
  readonly contextSize: number;

  parameterCount(): number;

  /** Unnormalized scores (logits) for every possible next token after `context`. */
  nextTokenLogits(context: ArrayLike<number>): Float32Array;

  /** Mean cross-entropy of predicting `batch.targets` from `batch.inputs`. */
  loss(batch: Batch): number;
}

/** Updates a model's parameters from one batch. */
export interface ModelTrainer {
  /**
   * One gradient step; returns the batch loss before the update. May be async when
   * the work runs elsewhere (for example in worker threads).
   */
  step(batch: Batch): number | Promise<number>;
}
