import { BpeTokenizer, type Merge, mergePair, pairKey, textPieces } from './BpeTokenizer.js';
import { CharTokenizer } from './CharTokenizer.js';
import type { TokenizerTrainer } from './ports.js';
import { preTokenize } from './preTokenize.js';

export interface BpeSettings {
  /** Final vocabulary size: characters + <unk> + merges. */
  vocabSize: number;
  /** Characters seen fewer times become <unk>. */
  minCharCount: number;
  /**
   * Learn merges from a sample of this many characters (evenly spaced windows of the
   * text) instead of all of it. Merges are about frequent words, and a large sample
   * finds the same ones; counting every word of a 250M-character corpus would need
   * gigabytes of memory. Default: the whole text.
   */
  sampleChars?: number;
}

/**
 * Learns BPE merges from a text:
 *
 *   1. split the text into words (preTokenize), count each distinct word once;
 *   2. spell every word in characters;
 *   3. find the most frequent adjacent pair of tokens over all words, weighted by
 *      word count; make it a new token and rewrite the words that contain it;
 *   4. repeat until the vocabulary has `vocabSize` tokens.
 *
 * Counting all pairs from scratch for every merge would be slow, so pair counts are
 * updated incrementally: only words containing the merged pair change. The most
 * frequent pair is taken from a max-heap; stale heap entries are skipped.
 */
export class BpeTrainer implements TokenizerTrainer {
  constructor(private readonly settings: BpeSettings) {}

  train(text: string, onProgress?: (merges: number, total: number) => void): BpeTokenizer {
    const base = CharTokenizer.fromText(text, this.settings.minCharCount);
    const total = this.settings.vocabSize - base.vocabSize;
    if (total < 0)
      throw new Error(`vocabSize ${this.settings.vocabSize} < alphabet ${base.vocabSize}`);

    const counts = new Map<string, number>();
    const sample = sampleText(text, this.settings.sampleChars ?? Infinity);
    for (const piece of textPieces(sample, 1 << 20)) {
      for (const w of preTokenize(piece)) counts.set(w, (counts.get(w) ?? 0) + 1);
    }
    const words = [...counts.keys()].map((w) => [...base.encode(w)]);
    const freq = [...counts.values()];

    const pairs = new PairCounts();
    words.forEach((ids, w) => pairs.addWord(ids, w, freq[w]));

    const merges: Merge[] = [];
    while (merges.length < total) {
      const top = pairs.mostFrequent();
      if (!top) break; // every word is a single token already
      const [left, right] = [Math.floor(top / 65_536), top % 65_536];
      const merged = base.vocabSize + merges.length;
      for (const w of pairs.wordsWith(top)) {
        pairs.removeWord(words[w], w, freq[w]);
        words[w] = mergePair(words[w], left, right, merged);
        pairs.addWord(words[w], w, freq[w]);
      }
      merges.push([left, right]);
      onProgress?.(merges.length, total);
    }
    return new BpeTokenizer(base, merges);
  }
}

/** `windows` evenly spaced slices of `text`, `maxChars` in total, each cut at spaces. */
export function sampleText(text: string, maxChars: number, windows = 500): string {
  if (text.length <= maxChars) return text;
  const size = Math.floor(maxChars / windows);
  const stride = Math.floor(text.length / windows);
  const parts: string[] = [];
  for (let w = 0; w < windows; w++) {
    const from = text.indexOf(' ', w * stride);
    if (from < 0) break;
    const to = text.lastIndexOf(' ', from + size);
    parts.push(text.slice(from, to > from ? to : from + size));
  }
  return parts.join('');
}

/** Pair counts weighted by word frequency, which words contain a pair, and a max-heap. */
class PairCounts {
  private readonly count = new Map<number, number>();
  private readonly where = new Map<number, Set<number>>();
  private readonly heap = new MaxHeap();

  addWord(ids: readonly number[], word: number, freq: number): void {
    for (let i = 0; i + 1 < ids.length; i++) {
      if (ids[i] === CharTokenizer.UNK_ID || ids[i + 1] === CharTokenizer.UNK_ID) continue;
      const key = pairKey(ids[i], ids[i + 1]);
      const n = (this.count.get(key) ?? 0) + freq;
      this.count.set(key, n);
      this.heap.push(n, key);
      let set = this.where.get(key);
      if (!set) this.where.set(key, (set = new Set()));
      set.add(word);
    }
  }

  removeWord(ids: readonly number[], word: number, freq: number): void {
    for (let i = 0; i + 1 < ids.length; i++) {
      if (ids[i] === CharTokenizer.UNK_ID || ids[i + 1] === CharTokenizer.UNK_ID) continue;
      const key = pairKey(ids[i], ids[i + 1]);
      const n = (this.count.get(key) ?? 0) - freq;
      if (n > 0) {
        this.count.set(key, n);
        this.heap.push(n, key);
      } else {
        this.count.delete(key);
      }
      this.where.get(key)?.delete(word);
    }
  }

  /** Words that contain the pair; a copy, safe to iterate while counts change. */
  wordsWith(key: number): number[] {
    return [...(this.where.get(key) ?? [])];
  }

  mostFrequent(): number | undefined {
    for (;;) {
      const top = this.heap.pop();
      if (!top) return undefined;
      if (this.count.get(top.key) === top.count) return top.key; // not stale
    }
  }
}

/** Binary max-heap of (count, key); ties go to the smaller key, for determinism. */
class MaxHeap {
  private readonly counts: number[] = [];
  private readonly keys: number[] = [];

  push(count: number, key: number): void {
    this.counts.push(count);
    this.keys.push(key);
    let i = this.counts.length - 1;
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (!this.before(i, parent)) break;
      this.swap(i, parent);
      i = parent;
    }
  }

  pop(): { count: number; key: number } | undefined {
    if (this.counts.length === 0) return undefined;
    const top = { count: this.counts[0], key: this.keys[0] };
    const lastCount = this.counts.pop()!;
    const lastKey = this.keys.pop()!;
    if (this.counts.length > 0) {
      this.counts[0] = lastCount;
      this.keys[0] = lastKey;
      let i = 0;
      for (;;) {
        const [l, r] = [2 * i + 1, 2 * i + 2];
        let largest = i;
        if (l < this.counts.length && this.before(l, largest)) largest = l;
        if (r < this.counts.length && this.before(r, largest)) largest = r;
        if (largest === i) break;
        this.swap(i, largest);
        i = largest;
      }
    }
    return top;
  }

  private before(a: number, b: number): boolean {
    return (
      this.counts[a] > this.counts[b] ||
      (this.counts[a] === this.counts[b] && this.keys[a] < this.keys[b])
    );
  }

  private swap(a: number, b: number): void {
    [this.counts[a], this.counts[b]] = [this.counts[b], this.counts[a]];
    [this.keys[a], this.keys[b]] = [this.keys[b], this.keys[a]];
  }
}
