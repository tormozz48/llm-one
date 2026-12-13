import { CharTokenizer } from './CharTokenizer.js';
import { preTokenize } from './preTokenize.js';
import type { TokenIds, Tokenizer } from './Tokenizer.js';

/** A merge rule: tokens `left` and `right` next to each other become one new token. */
export type Merge = readonly [left: number, right: number];

/**
 * Byte-pair encoding (BPE) tokenizer, the kind used by GPT-2/3/4 and Llama.
 *
 * Starts from characters (ids of `base`) and applies learned merges: merge number r
 * creates token `base.vocabSize + r` from two existing tokens. Frequent words become a
 * single token, rare ones are spelled from frequent pieces, so there is never an
 * unknown word (only unknown characters, as in the char tokenizer).
 *
 * Our base alphabet is characters, not bytes: GPT-2 starts from the 256 byte values,
 * which covers every possible text but spells a Cyrillic letter with two bytes.
 */
export class BpeTokenizer implements Tokenizer {
  /** Text of every token, by id. */
  readonly pieces: readonly string[];
  private readonly rankByPair: Map<number, number>;
  private readonly cache = new Map<string, number[]>();
  private static readonly CACHE_LIMIT = 500_000;

  constructor(
    readonly base: CharTokenizer,
    readonly merges: readonly Merge[],
  ) {
    const pieces = [CharTokenizer.UNK_TEXT, ...base.chars];
    for (const [left, right] of merges) pieces.push(pieces[left] + pieces[right]);
    this.pieces = pieces;
    this.rankByPair = new Map(merges.map(([l, r], rank) => [pairKey(l, r), rank]));
  }

  get vocabSize(): number {
    return this.pieces.length;
  }

  /**
   * Encodes piece by piece (about a million characters each, cut before a space) so
   * that a corpus of hundreds of millions of characters never becomes one array of
   * words or of JS numbers.
   */
  encode(text: string): TokenIds {
    let ids = new Uint16Array(Math.max(16, Math.ceil(text.length / 2)));
    let n = 0;
    for (const piece of textPieces(text, 1 << 20)) {
      for (const word of preTokenize(piece)) {
        for (const id of this.encodeWord(word)) {
          if (n === ids.length) {
            const grown = new Uint16Array(ids.length * 2);
            grown.set(ids);
            ids = grown;
          }
          ids[n++] = id;
        }
      }
    }
    return ids.slice(0, n);
  }

  decode(ids: ArrayLike<number>): string {
    let text = '';
    for (let i = 0; i < ids.length; i++) text += this.pieces[ids[i]];
    return text;
  }

  /**
   * Applies merges in the order they were learned: repeatedly merge the adjacent pair
   * with the lowest rank, until no pair has a rule. Results are cached per word.
   */
  private encodeWord(word: string): number[] {
    const cached = this.cache.get(word);
    if (cached) return cached;
    let ids = [...this.base.encode(word)];
    for (;;) {
      let best = -1;
      let bestRank = Infinity;
      for (let i = 0; i + 1 < ids.length; i++) {
        const rank = this.rankByPair.get(pairKey(ids[i], ids[i + 1]));
        if (rank !== undefined && rank < bestRank) [best, bestRank] = [i, rank];
      }
      if (best < 0) break;
      const merged = this.base.vocabSize + bestRank;
      ids = mergePair(ids, ids[best], ids[best + 1], merged);
    }
    if (this.cache.size >= BpeTokenizer.CACHE_LIMIT) this.cache.clear();
    this.cache.set(word, ids);
    return ids;
  }
}

/**
 * Splits text into pieces of about `size` characters, each cut just before a space
 * that follows a non-space character, so preTokenize gives the same words as on the
 * whole text.
 */
export function* textPieces(text: string, size: number): Generator<string> {
  let start = 0;
  while (start < text.length) {
    let end = Math.min(start + size, text.length);
    while (end < text.length && !(text[end] === ' ' && !/\s/.test(text[end - 1]))) end++;
    yield text.slice(start, end);
    start = end;
  }
}

/** One number per pair of ids (ids are < 65 536). */
export function pairKey(left: number, right: number): number {
  return left * 65_536 + right;
}

/** Replaces every adjacent (left, right) in `ids` with `merged`, left to right. */
export function mergePair(
  ids: readonly number[],
  left: number,
  right: number,
  merged: number,
): number[] {
  const out: number[] = [];
  for (let i = 0; i < ids.length; i++) {
    if (i + 1 < ids.length && ids[i] === left && ids[i + 1] === right) {
      out.push(merged);
      i++;
    } else {
      out.push(ids[i]);
    }
  }
  return out;
}
