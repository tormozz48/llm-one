import { CorpusStats } from './CorpusStats.js';
import type { Document } from './Document.js';

/** A contiguous part of the corpus text from one source, [start, end) in characters. */
export interface CorpusSource {
  name: string;
  start: number;
  end: number;
}

/** All training text as one string, with the character ranges of its sources. */
export class Corpus {
  static readonly DOCUMENT_SEPARATOR = '\n\n\n';

  constructor(
    readonly text: string,
    /** Cover the whole text in order; empty when sources are unknown. */
    readonly sources: readonly CorpusSource[] = [],
  ) {}

  /**
   * Joins documents with the separator. With `sourceOf`, consecutive documents of the
   * same source form one range; a separator belongs to the range of the document after it.
   */
  static fromDocuments(documents: readonly Document[], sourceOf?: (d: Document) => string): Corpus {
    const text = documents.map((d) => d.text).join(Corpus.DOCUMENT_SEPARATOR);
    const sources: CorpusSource[] = [];
    if (sourceOf) {
      let offset = 0;
      for (const d of documents) {
        const name = sourceOf(d);
        const end = offset + d.text.length;
        const last = sources.at(-1);
        if (last?.name === name) last.end = end;
        else sources.push({ name, start: last?.end ?? 0, end });
        offset = end + Corpus.DOCUMENT_SEPARATOR.length;
      }
    }
    return new Corpus(text, sources);
  }

  get length(): number {
    return this.text.length;
  }

  stats(): CorpusStats {
    return new CorpusStats(this.text);
  }
}
