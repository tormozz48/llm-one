import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { Corpus } from './Corpus.js';
import { CorpusStats } from './CorpusStats.js';
import { Document } from './Document.js';
import { TextNormalizer } from './TextNormalizer.js';
import { WikiArticleCleaner } from './WikiArticleCleaner.js';

const normalize = (s: string) => new TextNormalizer().normalize(s);

describe('TextNormalizer', () => {
  it('converts line endings and non-breaking spaces', () => {
    assert.equal(normalize('а\r\nб\rв г'), 'а\nб\nв г');
  });

  it('removes trailing spaces and collapses blank lines', () => {
    assert.equal(normalize('  а  \n\n\n\nб \n'), 'а\n\nб');
  });

  it('drops stress marks', () => {
    assert.equal(new TextNormalizer().normalize('Фотоколори\u0301метр'), 'Фотоколориметр');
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

describe('WikiArticleCleaner', () => {
  const paragraph = 'Длинный абзац статьи, в котором достаточно символов, чтобы считаться прозой. '
    .repeat(2)
    .trim();
  const cleaner = new WikiArticleCleaner({ minChars: 20, minProseShare: 0.7, paragraphChars: 100 });

  it('cuts the article at the first reference section and drops category links', () => {
    const text = `${paragraph}\nСм. :Категория:Люди\n${paragraph}\nПримечания\n1. Источник`;
    assert.equal(cleaner.clean(text), `${paragraph}\n${paragraph}`);
  });

  it('keeps a line that only mentions a section name', () => {
    const text = `${paragraph}\nСсылки на источники\n${paragraph}`;
    assert.equal(cleaner.clean(text), text);
  });

  it('rejects stubs and list-like articles', () => {
    assert.equal(cleaner.clean('Короткая.\nСсылки\nочень много ссылок'), undefined);
    const list = `${paragraph}\n${'1178 — событие года\n'.repeat(20)}`;
    assert.equal(cleaner.clean(list), undefined);
  });
});
