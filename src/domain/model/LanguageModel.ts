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

/**
 * Generation state that remembers what the model has already read: for a transformer,
 * the keys and values of every layer (the KV cache). Reading one more token then costs
 * one position of work instead of the whole context.
 */
export interface InferenceSession {
  /** Tokens read so far; at most the model's contextSize. */
  readonly length: number;
  /** Reads `ids` after everything read before; returns logits for the token that follows. */
  feed(ids: ArrayLike<number>): Float32Array;
  /** Frees the cache. */
  dispose(): void;
}

/** A model that can generate incrementally with a cache. */
export interface CachingLanguageModel extends LanguageModel {
  startSession(): InferenceSession;
}

export function canCache(model: LanguageModel): model is CachingLanguageModel {
  return typeof (model as Partial<CachingLanguageModel>).startSession === 'function';
}

/** Anything that can compute the loss of a batch, possibly elsewhere (e.g. on a GPU worker). */
export interface LossEvaluator {
  loss(batch: Batch): number | Promise<number>;
}

/** Updates a model's parameters from one batch. */
export interface ModelTrainer {
  /**
   * One gradient step; returns the batch loss before the update. May be async when
   * the work runs elsewhere (for example in worker threads).
   */
  step(batch: Batch): number | Promise<number>;
}
