/**
 * Splits text into "words" before BPE, as GPT-2 does: a word keeps its leading space,
 * letters, digits and punctuation go to separate pieces, runs of whitespace stay
 * together. BPE merges never cross these boundaries, so a token is never "end of one
 * word + start of the next", and the same word always gets the same tokens.
 *
 *   "Князь Андрей, 1805." -> ["Князь", " Андрей", ",", " 1805", "."]
 */
const WORD = / ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

export function preTokenize(text: string): string[] {
  return text.match(WORD) ?? [];
}
