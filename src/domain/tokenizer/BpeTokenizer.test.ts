import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { BpeTokenizer, mergePair, textPieces } from './BpeTokenizer.js';
import { BpeTrainer, sampleText } from './BpeTrainer.js';
import { CharTokenizer } from './CharTokenizer.js';
import { preTokenize } from './preTokenize.js';

const pieces = (t: BpeTokenizer, text: string) => [...t.encode(text)].map((id) => t.pieces[id]);

describe('preTokenize', () => {
  it('keeps the leading space with a word, separates digits and punctuation', () => {
    assert.deepEqual(preTokenize('Князь Андрей, 1805.'), ['Князь', ' Андрей', ',', ' 1805', '.']);
    assert.deepEqual(preTokenize('а\n\n  б'), ['а', '\n\n ', ' б']);
    assert.equal(
      preTokenize('Мой дядя  самых\tчестных правил').join(''),
      'Мой дядя  самых\tчестных правил',
    );
  });
});

describe('mergePair', () => {
  it('replaces non-overlapping pairs left to right', () => {
    assert.deepEqual(mergePair([1, 1, 1, 2, 1, 1], 1, 1, 9), [9, 1, 2, 9]);
  });
});

describe('BpeTrainer', () => {
  const text = 'да да да дадада нет нет';

  it('merges the most frequent pair first and stops at vocabSize', () => {
    const bpe = new BpeTrainer({ vocabSize: 12, minCharCount: 1 }).train(text);
    // alphabet: <unk> ' ' а д е н т = 7 tokens, so 5 merges
    assert.equal(bpe.base.vocabSize, 7);
    assert.equal(bpe.vocabSize, 12);
    assert.equal(bpe.merges.length, 5);
    assert.equal(bpe.pieces[7], 'да'); // 6 occurrences, more than any other pair
    assert.deepEqual(pieces(bpe, 'да нет'), ['да', ' нет']);
  });

  it('never merges across words or with <unk>', () => {
    const bpe = new BpeTrainer({ vocabSize: 40, minCharCount: 2 }).train('аб аб аб жж');
    assert.ok(bpe.pieces.every((p) => !p.includes('�') || p === '�'));
    assert.ok(bpe.pieces.every((p) => p.trim() === p.trimEnd() || !p.trim().includes(' ')));
    assert.deepEqual(pieces(bpe, 'аб'), ['аб']);
  });

  it('reports progress and stops early when every word is one token', () => {
    const progress: number[] = [];
    const bpe = new BpeTrainer({ vocabSize: 100, minCharCount: 1 }).train('ааа ааа', (n) =>
      progress.push(n),
    );
    assert.ok(bpe.vocabSize < 100);
    assert.deepEqual(
      progress,
      bpe.merges.map((_, i) => i + 1),
    );
    assert.throws(() => new BpeTrainer({ vocabSize: 2, minCharCount: 1 }).train(text), /alphabet/);
  });
});

describe('BpeTokenizer', () => {
  const bpe = new BpeTrainer({ vocabSize: 30, minCharCount: 1 }).train(
    'мама мыла раму, мама мыла раму. рама мама',
  );

  it('decode(encode(x)) == x for text made of known characters', () => {
    for (const s of ['мама мыла раму', 'рама, мыла', 'ум', '']) {
      assert.equal(bpe.decode(bpe.encode(s)), s);
    }
  });

  it('frequent words become single tokens, rare ones are spelled from pieces', () => {
    assert.deepEqual(pieces(bpe, ' мама'), [' мама']);
    assert.ok(pieces(bpe, ' ум').length > 1);
    assert.ok(bpe.encode('мама мыла раму').length < 'мама мыла раму'.length);
  });

  it('unknown characters become <unk>; the same word always encodes the same way', () => {
    assert.deepEqual(pieces(bpe, 'ж'), ['�']);
    assert.deepEqual(
      [...bpe.encode(' мама мама')],
      [...bpe.encode(' мама')].concat([...bpe.encode(' мама')]),
    );
  });

  it('applies merges by rank, as learned', () => {
    const base = new CharTokenizer(['а', 'б']); // ids: а=1, б=2
    // rank 0: (б, а) -> 3; rank 1: (а, б) -> 4
    const t = new BpeTokenizer(base, [
      [2, 1],
      [1, 2],
    ]);
    // "аба": pairs (а,б) rank 1 and (б,а) rank 0 -> merge (б,а) first: а + ба
    assert.deepEqual(pieces(t, 'аба'), ['а', 'ба']);
    assert.equal(t.vocabSize, 5);
  });
});

describe('large texts', () => {
  const text = 'Мой дядя самых честных правил,  когда не в шутку занемог.\n'.repeat(40);

  it('textPieces cuts only before a space that follows a non-space', () => {
    const parts = [...textPieces(text, 30)];
    assert.equal(parts.join(''), text);
    assert.deepEqual(
      parts.flatMap((p) => preTokenize(p)),
      preTokenize(text),
    );
    for (let i = 1; i < parts.length; i++) {
      assert.ok(parts[i].startsWith(' ') && !/\s/.test(parts[i - 1].at(-1) ?? ''), parts[i]);
    }
  });

  it('encodes a text the same as before splitting it into pieces', () => {
    const bpe = new BpeTrainer({ vocabSize: 80, minCharCount: 1 }).train(text);
    const words = preTokenize(text).flatMap((w) => [...bpe.encode(w)]);
    assert.deepEqual([...bpe.encode(text)], words);
  });

  it('sampleText takes evenly spaced windows that start at spaces', () => {
    const sample = sampleText(text, 300, 5);
    assert.ok(sample.length <= 300 && sample.length > 200, `${sample.length}`);
    assert.ok(sample.startsWith(' '));
    assert.equal(sampleText(text, text.length), text);
  });
});
