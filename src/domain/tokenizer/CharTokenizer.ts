import type { TokenizerTrainer } from './ports.js';
import type { TokenIds, Tokenizer } from './Tokenizer.js';

/**
 * Character-level tokenizer: one token = one character.
 * Id 0 is reserved for characters outside the vocabulary (<unk>).
 */
export class CharTokenizer implements Tokenizer {
  static readonly UNK_ID = 0;
  static readonly UNK_TEXT = '�';

  private readonly idByChar: Map<string, number>;

  /** @param chars vocabulary; chars[i] gets id i + 1. */
  constructor(readonly chars: readonly string[]) {
    this.idByChar = new Map(chars.map((ch, i) => [ch, i + 1]));
  }

  /** Keeps every character seen at least `minCount` times, ordered by code point. */
  static fromText(text: string, minCount: number): CharTokenizer {
    const counts = new Map<string, number>();
    for (const ch of text) counts.set(ch, (counts.get(ch) ?? 0) + 1);
    const chars = [...counts]
      .filter(([, n]) => n >= minCount)
      .map(([ch]) => ch)
      .toSorted((a, b) => a.codePointAt(0)! - b.codePointAt(0)!);
    return new CharTokenizer(chars);
  }

  get vocabSize(): number {
    return this.chars.length + 1;
  }

  encode(text: string): TokenIds {
    const ids = new Uint16Array(text.length);
    let n = 0;
    for (const ch of text) ids[n++] = this.idByChar.get(ch) ?? CharTokenizer.UNK_ID;
    return ids.subarray(0, n);
  }

  decode(ids: ArrayLike<number>): string {
    let text = '';
    for (let i = 0; i < ids.length; i++) {
      text += ids[i] === CharTokenizer.UNK_ID ? CharTokenizer.UNK_TEXT : this.chars[ids[i] - 1];
    }
    return text;
  }
}

/** Trains a CharTokenizer: keeps characters seen at least `minCount` times. */
export class CharTokenizerTrainer implements TokenizerTrainer {
  constructor(private readonly minCount: number) {}

  train(text: string): CharTokenizer {
    return CharTokenizer.fromText(text, this.minCount);
  }
}
