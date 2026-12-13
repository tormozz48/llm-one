import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { Corpus, type CorpusSource } from '../../domain/corpus/Corpus.js';
import type { CorpusRepository } from '../../domain/corpus/ports.js';

/** The text in `file` (e.g. corpus.txt), its source ranges in `corpus.sources.json` next to it. */
export class FileCorpusRepository implements CorpusRepository {
  constructor(private readonly file: string) {}

  private get sourcesFile(): string {
    return this.file.replace(/\.txt$/, '') + '.sources.json';
  }

  async save(corpus: Corpus): Promise<void> {
    await mkdir(path.dirname(this.file), { recursive: true });
    await writeFile(this.file, corpus.text);
    await writeFile(this.sourcesFile, JSON.stringify(corpus.sources, null, 2));
  }

  async load(): Promise<Corpus> {
    const text = await readFile(this.file, 'utf8');
    let sources: CorpusSource[] = [];
    try {
      sources = JSON.parse(await readFile(this.sourcesFile, 'utf8')) as CorpusSource[];
    } catch {
      // a corpus built before sources were recorded
    }
    return new Corpus(text, sources);
  }
}
