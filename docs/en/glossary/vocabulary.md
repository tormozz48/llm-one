---
term: 'Vocabulary'
short: 'The set of all tokens the model knows.'
---

## In plain words

The vocabulary is the set of all tokens the model knows. Its size sets the "width" of the model at input and output: at each step it rates every token of the vocabulary as a possible continuation.

Our first vocabulary has 161 tokens (letters, digits, signs). The BPE vocabulary has 4000 tokens: letters, syllables and whole frequent words. A larger vocabulary writes a text shorter but makes the model heavier.

## A real-life example

The letter tiles in Scrabble: from the tiles in the bag any words can be made. If the set also had ready syllables and words, phrases would be assembled faster but the bag would be heavier.

## Technically

The vocabulary size V sets the size of the input and output layers: at every step the model emits V numbers, one for each possible next token. Our character vocabulary has 161 tokens.

## In science and AI more broadly

The notion of a vocabulary moved into AI from linguistics and text processing: a list of the units a system can work with. It used to be compiled by hand or taken as the most frequent words of a language. In neural networks every entry of the vocabulary corresponds to its own row in a table of numbers, so the vocabulary directly determines the size of part of the model.

Choosing the vocabulary size is a compromise. A small vocabulary handles unfamiliar words more reliably, but texts get long and the model has to read more tokens. A large vocabulary writes text more briefly, but rare tokens appear in the data so seldom that the model learns them badly, and the tables get heavier. Large modern models have vocabularies from tens of thousands to a few hundred thousand tokens.

A common misconception is that a model's vocabulary is a list of all the words it knows. In reality it is a set of pieces, while knowledge about language and the world is stored in the parameters. A model can write a word that is not in the vocabulary as a whole, assembling it from parts.
