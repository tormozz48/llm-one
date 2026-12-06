import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { Document } from '../../domain/corpus/Document.js';
import type { DocumentSource } from '../../domain/corpus/ports.js';

/** Decorator: keeps a local copy of every document so it is downloaded once. */
export class CachedDocumentSource implements DocumentSource {
  constructor(
    private readonly inner: DocumentSource,
    private readonly cacheDir: string,
  ) {}

  listIds(): Promise<string[]> {
    return this.inner.listIds();
  }

  async load(id: string): Promise<Document> {
    const file = path.join(this.cacheDir, id);
    try {
      return new Document(id, id.split('/')[1], await readFile(file, 'utf8'));
    } catch {
      const document = await this.inner.load(id);
      await mkdir(path.dirname(file), { recursive: true });
      await writeFile(file, document.text);
      return document;
    }
  }
}
