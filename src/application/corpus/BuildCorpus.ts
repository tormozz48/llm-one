import { Corpus } from '../../domain/corpus/Corpus.js';
import type { Document } from '../../domain/corpus/Document.js';
import type { CorpusRepository, DocumentSource } from '../../domain/corpus/ports.js';
import type { TextNormalizer } from '../../domain/corpus/TextNormalizer.js';

export interface BuildCorpusProgress {
  loaded: number;
  total: number;
}

/** Use case: fetch every document, normalize it, assemble and save the corpus. */
export class BuildCorpus {
  constructor(
    private readonly source: DocumentSource,
    private readonly normalizer: TextNormalizer,
    private readonly repository: CorpusRepository,
    private readonly concurrency = 8,
  ) {}

  async execute(
    onProgress?: (p: BuildCorpusProgress) => void,
    /** Optional: the source of a document, to record each source's range in the corpus. */
    sourceOf?: (d: Document) => string,
  ): Promise<Corpus> {
    const ids = await this.source.listIds();
    const documents = await this.loadAll(ids, onProgress);
    const normalized = documents.map((d) => d.withText(this.normalizer.normalize(d.text)));
    const corpus = Corpus.fromDocuments(normalized, sourceOf);
    await this.repository.save(corpus);
    return corpus;
  }

  private async loadAll(
    ids: readonly string[],
    onProgress?: (p: BuildCorpusProgress) => void,
  ): Promise<Document[]> {
    const documents: Document[] = Array.from({ length: ids.length });
    let next = 0;
    let loaded = 0;
    const worker = async () => {
      while (next < ids.length) {
        const index = next++;
        documents[index] = await this.source.load(ids[index]);
        onProgress?.({ loaded: ++loaded, total: ids.length });
      }
    };
    await Promise.all(Array.from({ length: this.concurrency }, worker));
    return documents;
  }
}
