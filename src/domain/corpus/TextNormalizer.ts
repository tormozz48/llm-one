/**
 * Light cleanup only: the model should still learn real punctuation,
 * paragraphs and line breaks.
 */
export class TextNormalizer {
  normalize(text: string): string {
    return (
      text
        .normalize('NFC')
        // Stress marks (Фотоколори́метр) are combining characters: drop them.
        .replace(/[\u0300\u0301]/g, '')
        .replace(/\r\n?/g, '\n')
        .replace(/[   ]/g, ' ')
        .replace(/[ \t]+\n/g, '\n')
        .replace(/\n{3,}/g, '\n\n')
        .trim()
    );
  }
}
