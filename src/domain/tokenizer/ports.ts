import type { Tokenizer } from './Tokenizer.js';

/** Where a trained tokenizer (its vocabulary and rules) is stored. */
export interface TokenizerRepository {
  save(tokenizer: Tokenizer): Promise<void>;
  load(): Promise<Tokenizer>;
}

/** Builds a tokenizer from a training text (char vocabulary, BPE merges, ...). */
export interface TokenizerTrainer {
  train(text: string): Tokenizer;
}
