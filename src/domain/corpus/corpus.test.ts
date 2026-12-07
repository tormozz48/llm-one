import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { Corpus } from './Corpus.js';
import { CorpusStats } from './CorpusStats.js';
import { Document } from './Document.js';
import { TextNormalizer } from './TextNormalizer.js';

const normalize = (s: string) => new TextNormalizer().normalize(s);

describe('TextNormalizer', () => {
  it('converts line endings and non-breaking spaces', () => {
    assert.equal(normalize('а\r\nб\rв г'), 'а\nб\nв г');
  });

  it('removes trailing spaces and collapses blank lines', () => {
    assert.equal(normalize('  а  \n\n\n\nб \n'), 'а\n\nб');
  });

  it('applies NFC so й is one code point', () => {
    assert.equal(normalize('й').length, 1);
  });
});

describe('Document', () => {
  it('withText returns a copy with new text', () => {
    const doc = new Document('id', 'Author', 'old');
    const copy = doc.withText('new');
    assert.equal(copy.text, 'new');
    assert.equal(copy.author, 'Author');
    assert.equal(doc.text, 'old');
  });
});

describe('Corpus', () => {
  it('joins documents with the separator', () => {
    const corpus = Corpus.fromDocuments([new Document('1', 'A', 'x'), new Document('2', 'A', 'y')]);
    assert.equal(corpus.text, `x${Corpus.DOCUMENT_SEPARATOR}y`);
    assert.equal(corpus.length, corpus.text.length);
  });
});

describe('CorpusStats', () => {
  it('counts characters by frequency', () => {
    const stats = new CorpusStats('ааабб в');
    assert.equal(stats.uniqueChars, 4);
    assert.deepEqual(stats.mostFrequent(2), [
      ['а', 3],
      ['б', 2],
    ]);
    assert.equal(stats.rarest(2).length, 2);
  });
});
