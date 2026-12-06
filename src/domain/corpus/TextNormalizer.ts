/**
 * Light cleanup only: the model should still learn real punctuation,
 * paragraphs and line breaks.
 */
export class TextNormalizer {
  normalize(text: string): string {
    return text
      .normalize('NFC')
      .replace(/\r\n?/g, '\n')
      .replace(/[   ]/g, ' ')
      .replace(/[ \t]+\n/g, '\n')
      .replace(/\n{3,}/g, '\n\n')
      .trim();
  }
}
