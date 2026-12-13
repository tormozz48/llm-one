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
   * The validation tokens of [from, to): the part of the chunks that split() sends to
   * validation which lies in that range. Used to evaluate one source of the corpus.
   */
  valPart(chunkSize: number, valEvery: number, from: number, to: number): TokenDataset {
    const parts: TokenIds[] = [];
    for (let start = 0, i = 0; start < to; start += chunkSize, i++) {
      if (i % valEvery !== valEvery - 1) continue;
      const begin = Math.max(start, from);
      const end = Math.min(start + chunkSize, to);
      if (begin < end) parts.push(this.tokens.subarray(begin, end));
    }
    return TokenDataset.concat(parts);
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
