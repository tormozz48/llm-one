import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { parquetWriteBuffer } from 'hyparquet-writer';
import { Document } from '../../domain/corpus/Document.js';
import { WikiArticleCleaner } from '../../domain/corpus/WikiArticleCleaner.js';
import { InMemoryDocumentSource } from '../../testing/fakes.js';
import { CompositeDocumentSource } from './CompositeDocumentSource.js';
import { WikipediaDocumentSource } from './WikipediaDocumentSource.js';

describe('CompositeDocumentSource', () => {
  it('lists the documents of every source and loads each from its own source', async () => {
    const first = new InMemoryDocumentSource([new Document('a', 'A', 'один')]);
    const second = new InMemoryDocumentSource([new Document('b', 'B', 'два')]);
    const source = new CompositeDocumentSource([first, second]);
    assert.deepEqual(await source.listIds(), ['a', 'b']);
    assert.equal((await source.load('b')).text, 'два');
    assert.deepEqual(second.loaded, ['b']);
  });

  it('rejects duplicate ids', async () => {
    const doc = new Document('a', 'A', 'один');
    const source = new CompositeDocumentSource([
      new InMemoryDocumentSource([doc]),
      new InMemoryDocumentSource([doc]),
    ]);
    await assert.rejects(source.listIds(), /duplicate document id a/);
  });
});

describe('WikipediaDocumentSource', () => {
  let dir: string;
  let file: string;
  const articles = ['Первая статья.\nСсылки\nx', 'Коротко', 'Вторая статья.', 'Третья статья.'];

  before(async () => {
    dir = await mkdtemp(path.join(tmpdir(), 'llm-one-wiki-'));
    file = path.join(dir, 'shard.parquet');
    const buffer = parquetWriteBuffer({
      columnData: [{ name: 'text', data: articles, type: 'STRING' }],
    });
    await writeFile(file, new Uint8Array(buffer));
  });
  after(() => rm(dir, { recursive: true }));

  const source = (maxChars: number) =>
    new WikipediaDocumentSource(
      { url: 'http://unused.invalid', file, maxChars },
      new WikiArticleCleaner({ minChars: 10, minProseShare: 0, paragraphChars: 1 }),
    );

  it('reads a local shard, cleans articles and skips short ones', async () => {
    const wiki = source(1000);
    const ids = await wiki.listIds();
    assert.deepEqual(ids, ['wikipedia/0', 'wikipedia/1', 'wikipedia/2']);
    const doc = await wiki.load('wikipedia/0');
    assert.equal(doc.text, 'Первая статья.');
    assert.equal(doc.author, 'Wikipedia');
  });

  it('stops after maxChars characters', async () => {
    assert.equal((await source(20).listIds()).length, 2);
  });
});
