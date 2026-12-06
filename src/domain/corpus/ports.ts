import type { Corpus } from './Corpus.js';
import type { Document } from './Document.js';

/** Where raw documents come from (network, disk, ...). */
export interface DocumentSource {
  listIds(): Promise<string[]>;
  load(id: string): Promise<Document>;
}

/** Where the assembled corpus is stored. */
export interface CorpusRepository {
  save(corpus: Corpus): Promise<void>;
  load(): Promise<Corpus>;
}
