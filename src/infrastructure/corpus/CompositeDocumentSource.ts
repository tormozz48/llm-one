import type { Document } from '../../domain/corpus/Document.js';
import type { DocumentSource } from '../../domain/corpus/ports.js';

/** Several sources as one: documents of the first, then of the second, and so on. */
export class CompositeDocumentSource implements DocumentSource {
  private readonly owner = new Map<string, DocumentSource>();

  constructor(private readonly sources: readonly DocumentSource[]) {}

  async listIds(): Promise<string[]> {
    const ids: string[] = [];
    for (const source of this.sources) {
      for (const id of await source.listIds()) {
        if (this.owner.has(id)) throw new Error(`duplicate document id ${id}`);
        this.owner.set(id, source);
        ids.push(id);
      }
    }
    return ids;
  }

  load(id: string): Promise<Document> {
    const source = this.owner.get(id);
    if (!source) throw new Error(`unknown document ${id}: call listIds first`);
    return source.load(id);
  }
}
