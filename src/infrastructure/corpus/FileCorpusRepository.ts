import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { Corpus } from '../../domain/corpus/Corpus.js';
import type { CorpusRepository } from '../../domain/corpus/ports.js';

export class FileCorpusRepository implements CorpusRepository {
  constructor(private readonly file: string) {}

  async save(corpus: Corpus): Promise<void> {
    await mkdir(path.dirname(this.file), { recursive: true });
    await writeFile(this.file, corpus.text);
  }

  async load(): Promise<Corpus> {
    return new Corpus(await readFile(this.file, 'utf8'));
  }
}
