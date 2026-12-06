/** Token ids of a text. Uint16 is enough while the vocabulary has < 65 536 entries. */
export type TokenIds = Uint16Array;

/** Turns text into a sequence of integer ids and back. */
export interface Tokenizer {
  readonly vocabSize: number;
  encode(text: string): TokenIds;
  decode(ids: ArrayLike<number>): string;
}
