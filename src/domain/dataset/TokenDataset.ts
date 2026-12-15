import type { TokenIds } from '../tokenizer/Tokenizer.js';
import { Batch } from './Batch.js';
import type { Random } from './Random.js';

/** A token sequence the model trains or validates on. */
export class TokenDataset {
  constructor(readonly tokens: TokenIds) {}

  get length(): number {
    return this.tokens.length;
  }

  /**
   * Splits the text into chunks of `chunkSize` tokens and sends every
   * `valEvery`-th chunk to validation. Interleaving keeps both parts similar
   * (every author ends up in both), while big chunks keep validation text
   * unseen in training.
   */
  split(chunkSize: number, valEvery: number): { train: TokenDataset; val: TokenDataset } {
    const train: TokenIds[] = [];
    const val: TokenIds[] = [];
    for (let start = 0, i = 0; start < this.tokens.length; start += chunkSize, i++) {
      const chunk = this.tokens.subarray(start, start + chunkSize);
      (i % valEvery === valEvery - 1 ? val : train).push(chunk);
    }
    return { train: TokenDataset.concat(train), val: TokenDataset.concat(val) };
  }

  /**
   * split() restricted to tokens [from, to): the train and validation parts of the same
   * chunks that lie in that range. Used to train on or evaluate one source of the corpus.
   */
  splitRange(
    chunkSize: number,
    valEvery: number,
    from: number,
    to: number,
  ): { train: TokenDataset; val: TokenDataset } {
    const train: TokenIds[] = [];
    const val: TokenIds[] = [];
    for (let start = 0, i = 0; start < to; start += chunkSize, i++) {
      const begin = Math.max(start, from);
      const end = Math.min(start + chunkSize, to);
      if (begin >= end) continue;
      (i % valEvery === valEvery - 1 ? val : train).push(this.tokens.subarray(begin, end));
    }
    return { train: TokenDataset.concat(train), val: TokenDataset.concat(val) };
  }

  /** Random windows of `blockSize + 1` tokens: inputs are the first T, targets the last T. */
  sampleBatch(batchSize: number, blockSize: number, random: Random): Batch {
    const inputs = new Int32Array(batchSize * blockSize);
    const targets = new Int32Array(batchSize * blockSize);
    for (let b = 0; b < batchSize; b++) {
      const start = random.int(this.tokens.length - blockSize - 1);
      for (let t = 0; t < blockSize; t++) {
        inputs[b * blockSize + t] = this.tokens[start + t];
        targets[b * blockSize + t] = this.tokens[start + t + 1];
      }
    }
    return new Batch(inputs, targets, batchSize, blockSize);
  }

  private static concat(parts: TokenIds[]): TokenDataset {
    const tokens = new Uint16Array(parts.reduce((n, p) => n + p.length, 0));
    let offset = 0;
    for (const p of parts) {
      tokens.set(p, offset);
      offset += p.length;
    }
    return new TokenDataset(tokens);
  }
}
