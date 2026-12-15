---
term: 'BPE'
short: 'A tokenizer that greedily merges the most frequent pairs into new tokens.'
---

## In plain words

BPE is a way to invent a good vocabulary of tokens out of the text itself. Start with single letters, see which pair of neighbouring tokens occurs most often ("␣с", "то", "ал"), glue it into a new token and repeat. After thousands of merges frequent words become one token while rare ones remain assembled from pieces.

No word is ever "unknown": any word can be assembled from letters. And important words like " самых" or " князь" take just one place.

## A real-life example

Abbreviations in text messages: we write "thx" instead of "thanks" most of the time. Frequent words get a short form while rare ones are written out in full.

## Technically

Start from characters, find the most frequent pair, make it a token and repeat until the vocabulary has 4000 entries. Frequent words become one token, rare ones are split. We get 3.13 characters per token.

## In science and AI more broadly

Byte Pair Encoding was not invented for neural networks but for data compression: in the 1990s a trick was described that replaces the most frequent pair of neighbouring symbols with a new symbol, and step by step the file gets shorter. Later, in the mid-2010s, machine translation researchers noticed that the same trick solves an old problem: what to do with rare and new words.

Before that, models worked either with whole words (and gave up on unfamiliar ones) or with single letters (and got very long texts). BPE gives a middle path: pieces of words. Today its variants, including ones that work on bytes, sit under the tokenizers of many well-known language models.

A common misconception is that tokens match words or syllables. In reality the boundaries come from statistics, not grammar, so the split sometimes looks odd. Other methods exist, such as Unigram and WordPiece, but the idea is the same: build a vocabulary out of the most useful pieces.
