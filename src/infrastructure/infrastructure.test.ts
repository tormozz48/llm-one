import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { Corpus } from '../domain/corpus/Corpus.js';
import { Document } from '../domain/corpus/Document.js';
import { CharTokenizer } from '../domain/tokenizer/CharTokenizer.js';
import { InMemoryDocumentSource } from '../testing/fakes.js';
import { CachedDocumentSource } from './corpus/CachedDocumentSource.js';
import { FileCorpusRepository } from './corpus/FileCorpusRepository.js';
import { FileTokenizerRepository } from './tokenizer/FileTokenizerRepository.js';

describe('file-based infrastructure', () => {
  let dir = '';
  before(async () => {
    dir = await mkdtemp(path.join(tmpdir(), 'llm-one-'));
  });
  after(async () => {
    await rm(dir, { recursive: true, force: true });
  });

  it('FileCorpusRepository round-trips the corpus', async () => {
    const repo = new FileCorpusRepository(path.join(dir, 'nested', 'corpus.txt'));
    await repo.save(new Corpus('Мой дядя\nсамых честных'));
    assert.equal((await repo.load()).text, 'Мой дядя\nсамых честных');
  });

  it('FileTokenizerRepository round-trips the vocabulary', async () => {
    const repo = new FileTokenizerRepository(path.join(dir, 'tokenizer.json'));
    await repo.save(new CharTokenizer(['\n', 'а', 'ё']));
    const loaded = await repo.load();
    assert.deepEqual(loaded.chars, ['\n', 'а', 'ё']);
    assert.equal(loaded.decode(loaded.encode('ёа')), 'ёа');
  });

  it('CachedDocumentSource downloads once and then reads from disk', async () => {
    const inner = new InMemoryDocumentSource([
      new Document('prose/Chekhov/x.txt', 'Chekhov', 'текст'),
    ]);
    const source = new CachedDocumentSource(inner, path.join(dir, 'raw'));
    const first = await source.load('prose/Chekhov/x.txt');
    const second = await source.load('prose/Chekhov/x.txt');
    assert.equal(inner.loaded.length, 1);
    assert.equal(second.text, 'текст');
    assert.equal(second.author, first.author);
    assert.equal(await readFile(path.join(dir, 'raw', 'prose/Chekhov/x.txt'), 'utf8'), 'текст');
    assert.deepEqual(await source.listIds(), ['prose/Chekhov/x.txt']);
  });
});
