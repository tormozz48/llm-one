---
term: 'Tokenizer'
short: 'Turns text into a sequence of token ids and back.'
---

## In plain words

A tokenizer is a translator between ordinary text and token numbers. In one direction it turns text into a sequence of numbers (encode) and in the other it returns numbers to text (decode). The model itself does not work with letters: it only needs numbers.

How the tokenizer cuts text affects a lot: how much text fits in the model's "field of view" and how easily it meets new words.

## A real-life example

Morse code: rules by which letters turn into dots and dashes and back. You need to know the rules in both directions.

## Technically

The functions encode (text → ids) and decode (ids → text). A character tokenizer is the simplest and never loses a word, but produces long sequences; later we replace it with our own BPE.

## In science and AI more broadly

The tokenizer is an old and modest-looking but very influential component. In classical language processing, text was always first split into words and reduced to a normal form. The early neural era worked with vocabularies of whole words, but it turned out that such a model is helpless against typos, names and new words.

That led to subword tokenizers and later to ones that work on bytes: they can encode literally any string, including emoji and rare languages. A tokenizer is usually trained separately from the model, before it, and then stays fixed: if you replace it, the model has to be trained again.

A common misconception is that the tokenizer understands text. It only mechanically cuts and numbers. Yet its design matters a lot: how much text fits in the window, how the model handles numbers, and how much it costs to work with different languages. Tokenizers trained mostly on English are known to do worse on other languages, which is part of why models handle those languages less efficiently.
