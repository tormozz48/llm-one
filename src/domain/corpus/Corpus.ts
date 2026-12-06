import { CorpusStats } from './CorpusStats.js';
import type { Document } from './Document.js';

/** All training text as one string. */
export class Corpus {
  static readonly DOCUMENT_SEPARATOR = '\n\n\n';

  constructor(readonly text: string) {}

  static fromDocuments(documents: readonly Document[]): Corpus {
    return new Corpus(documents.map((d) => d.text).join(Corpus.DOCUMENT_SEPARATOR));
  }

  get length(): number {
    return this.text.length;
  }

  stats(): CorpusStats {
    return new CorpusStats(this.text);
  }
}
