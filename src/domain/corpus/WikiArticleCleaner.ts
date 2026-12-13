export interface WikiCleanerSettings {
  /** Shorter articles are stubs. */
  minChars: number;
  /**
   * Share of the article's characters that must be in paragraphs (lines of at least
   * `paragraphChars`). Lists, tables and date pages ("25 августа", "1178 год") are
   * mostly short lines and fall below it.
   */
  minProseShare: number;
  paragraphChars: number;
}

/**
 * Prepares a Wikipedia article for the corpus: drops the trailing reference sections
 * and category links (sources and links, not prose) and rejects stubs and list-like
 * articles.
 */
export class WikiArticleCleaner {
  /** A line with exactly one of these titles starts the end matter of an article. */
  static readonly END_SECTIONS = [
    'См. также',
    'Примечания',
    'Литература',
    'Ссылки',
    'Источники',
    'Комментарии',
  ];

  constructor(private readonly settings: WikiCleanerSettings) {}

  /** The cleaned article, or undefined if it should be skipped. */
  clean(text: string): string | undefined {
    const lines = text.split('\n');
    const end = lines.findIndex((l) => WikiArticleCleaner.END_SECTIONS.includes(l.trim()));
    const body = (end < 0 ? lines : lines.slice(0, end)).filter((l) => !l.includes('Категория:'));
    const article = body.join('\n').trim();
    if (article.length < this.settings.minChars) return undefined;
    const prose = body
      .filter((l) => l.length >= this.settings.paragraphChars)
      .reduce((sum, l) => sum + l.length, 0);
    return prose >= this.settings.minProseShare * article.length ? article : undefined;
  }
}
