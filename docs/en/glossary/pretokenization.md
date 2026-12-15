---
term: 'Pre-tokenisation'
short: 'Before BPE the text is cut into "words" by a regular expression.'
---

## In plain words

Pre-tokenisation is a rough cut of the text into words before the tokenizer starts working. A simple rule separates words from each other, and numbers and punctuation from letters.

Why bother: so that tokens are not glued from pieces of different words. Then a word like house always looks the same, and a word boundary stays a token boundary.

## A real-life example

Before cutting a cake into small slivers you first cut it into portions for each guest. Then each portion is divided separately, and slivers of different portions do not get mixed.

## Technically

A space is glued to the start of a word, digits and punctuation are separated. Merges never cross word boundaries, so a word is always encoded the same way. A side effect: a prompt ending with a space breaks generation.

## In science and AI more broadly

Splitting text into words seems simple, but in linguistics it has always been a tricky task. English words are separated by spaces, yet there are contractions like don't, hyphens and numbers. Chinese and Japanese have no spaces between words at all. For computer text processing people have long used regular expressions: short patterns that describe how to find and cut strings.

In modern tokenizers a pre-splitting step solves two problems at once. First, it stops a method like BPE from gluing pieces of different words and punctuation into absurd tokens. Second, it speeds things up: words can be processed independently and the results cached. Different models use different patterns, which is one reason tokenizers are not interchangeable.

A common misconception is that tokenization is neutral. In fact small decisions, such as whether to attach the space to a word or how to cut numbers, noticeably affect how a model does arithmetic, writes code and handles different languages.
