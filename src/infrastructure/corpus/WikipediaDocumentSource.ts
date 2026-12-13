import { createWriteStream } from 'node:fs';
import { access, mkdir, rename } from 'node:fs/promises';
import path from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { asyncBufferFromFile, parquetMetadataAsync, parquetReadObjects } from 'hyparquet';
import { Document } from '../../domain/corpus/Document.js';
import type { DocumentSource } from '../../domain/corpus/ports.js';
import type { WikiArticleCleaner } from '../../domain/corpus/WikiArticleCleaner.js';

export interface WikipediaSettings {
  /** A parquet shard of the Hugging Face `wikimedia/wikipedia` dataset. */
  url: string;
  /** Local copy of the shard: downloaded once. */
  file: string;
  /** Stop after this many characters of cleaned articles. */
  maxChars: number;
}

/**
 * Russian Wikipedia articles from one parquet shard. Reading a parquet file per
 * document would be slow, so listIds reads the shard once, keeps the selected
 * articles in memory and load() serves them. Document id = "wikipedia/<n>".
 */
export class WikipediaDocumentSource implements DocumentSource {
  private readonly articles = new Map<string, string>();

  constructor(
    private readonly settings: WikipediaSettings,
    private readonly cleaner: WikiArticleCleaner,
  ) {}

  async listIds(): Promise<string[]> {
    await this.download();
    const file = await asyncBufferFromFile(this.settings.file);
    const metadata = await parquetMetadataAsync(file);
    const rows = Number(metadata.num_rows);
    const chunk = 2000;
    let chars = 0;
    for (let start = 0; start < rows && chars < this.settings.maxChars; start += chunk) {
      const objects = (await parquetReadObjects({
        file,
        metadata,
        columns: ['text'],
        rowStart: start,
        rowEnd: Math.min(start + chunk, rows),
      })) as { text: string }[];
      for (const { text } of objects) {
        const article = this.cleaner.clean(text);
        if (!article || chars >= this.settings.maxChars) continue;
        this.articles.set(`wikipedia/${this.articles.size}`, article);
        chars += article.length;
      }
    }
    return [...this.articles.keys()];
  }

  async load(id: string): Promise<Document> {
    const text = this.articles.get(id);
    if (text === undefined) throw new Error(`unknown article ${id}: call listIds first`);
    return new Document(id, 'Wikipedia', text);
  }

  private async download(): Promise<void> {
    const { url, file } = this.settings;
    try {
      await access(file);
      return;
    } catch {
      // not downloaded yet
    }
    await mkdir(path.dirname(file), { recursive: true });
    const res = await fetch(url);
    if (!res.ok || !res.body) throw new Error(`${res.status} for ${url}`);
    const body = Readable.fromWeb(res.body as import('node:stream/web').ReadableStream<Uint8Array>);
    await pipeline(body, createWriteStream(`${file}.part`));
    await rename(`${file}.part`, file);
  }
}
