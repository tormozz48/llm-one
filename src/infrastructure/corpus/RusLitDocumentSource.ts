import { Document } from '../../domain/corpus/Document.js';
import type { DocumentSource } from '../../domain/corpus/ports.js';

/**
 * Public-domain Russian literature from https://github.com/d0rj/RusLit.
 * Document id = path in the repository, e.g. "prose/Chekhov/Альбом.txt".
 */
export class RusLitDocumentSource implements DocumentSource {
  private static readonly REPO = 'd0rj/RusLit';
  private static readonly BRANCH = 'main';

  /** @param folders path prefixes to include, e.g. "prose/" or "prose/Chekhov/" */
  constructor(private readonly folders: readonly string[]) {}

  async listIds(): Promise<string[]> {
    const { REPO, BRANCH } = RusLitDocumentSource;
    const url = `https://api.github.com/repos/${REPO}/git/trees/${BRANCH}?recursive=1`;
    const res = await fetch(url);
    if (!res.ok) throw new Error(`GitHub API ${res.status}: ${await res.text()}`);
    const { tree } = (await res.json()) as { tree: { path: string; type: string }[] };
    return tree
      .filter((e) => e.type === 'blob' && e.path.endsWith('.txt'))
      .map((e) => e.path)
      .filter((p) => this.folders.some((f) => p.startsWith(f)))
      .toSorted();
  }

  async load(id: string): Promise<Document> {
    const { REPO, BRANCH } = RusLitDocumentSource;
    const url = `https://raw.githubusercontent.com/${REPO}/${BRANCH}/${encodeURI(id)}`;
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${res.status} for ${url}`);
    return new Document(id, id.split('/')[1], await res.text());
  }
}
