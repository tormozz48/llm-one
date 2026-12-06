import type { CharTokenizer } from './CharTokenizer.js';

/** Where the trained tokenizer (its vocabulary) is stored. */
export interface TokenizerRepository {
  save(tokenizer: CharTokenizer): Promise<void>;
  load(): Promise<CharTokenizer>;
}
