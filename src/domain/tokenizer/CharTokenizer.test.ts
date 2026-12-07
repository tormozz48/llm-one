import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { CharTokenizer } from './CharTokenizer.js';

describe('CharTokenizer', () => {
  const tokenizer = new CharTokenizer(['а', 'б', ' ']);

  it('reserves id 0 for <unk> and counts it in the vocabulary', () => {
    assert.equal(tokenizer.vocabSize, 4);
    assert.equal(CharTokenizer.UNK_ID, 0);
  });

  it('encodes characters to 1-based ids', () => {
    assert.deepEqual([...tokenizer.encode('аб ба')], [1, 2, 3, 2, 1]);
  });

  it('decodes back to the same text', () => {
    assert.equal(tokenizer.decode(tokenizer.encode('ба аб')), 'ба аб');
  });

  it('maps unknown characters to <unk>', () => {
    assert.deepEqual([...tokenizer.encode('аx')], [1, 0]);
    assert.equal(tokenizer.decode([1, 0]), `а${CharTokenizer.UNK_TEXT}`);
  });

  it('treats a surrogate pair as one character', () => {
    const emoji = new CharTokenizer(['😀']);
    assert.deepEqual([...emoji.encode('😀😀')], [1, 1]);
  });

  describe('fromText', () => {
    it('keeps characters seen at least minCount times, sorted by code point', () => {
      const t = CharTokenizer.fromText('вввбба', 2);
      assert.deepEqual(t.chars, ['б', 'в']);
    });

    it('builds an empty vocabulary from empty text', () => {
      assert.equal(CharTokenizer.fromText('', 1).vocabSize, 1);
    });
  });
});
