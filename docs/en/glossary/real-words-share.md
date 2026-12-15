---
term: 'Share of real words'
short: 'The share of words in generated text that occur in the corpus at least 3 times.'
---

## In plain words

A small model in the early stages of training often produces "words" that do not exist in the language, something like "karaburdel". The share of real words shows what portion of the words in its text are real ones that occur in the training books.

It is a simple common-sense check: if the share grows, the model has learned what language is made of, even if it cannot yet connect words into thoughts.

## A real-life example

It is like listening to a child who is just learning to talk. At first their speech is full of invented words, then more and more real ones. They are not yet telling stories, but the vocabulary is already right.

## Technically

8 texts of 200 tokens, T 0.8, top-p 0.95. Baseline 84.6%, after stage 23 96.7%, the 12.2M model 97.6%. By this measure models hit a ceiling; further differences show in the text itself.

## In science and AI more broadly

Judging the quality of generated text is much harder than judging prediction quality. For translation and summarisation, metrics were invented that compare the output with a reference, but for free writing there is no reference. So researchers use simple "sanity" checks: how many of the words really exist, how repetitive the text is, how varied it is.

The idea resembles a spell check: catch obvious defects without trying to judge beauty. Such metrics are crude, but they are easy to compute automatically and catch typical ailments of small models well: inventing non-existent words and getting stuck in loops.

The limitation is that real words do not yet mean meaningful text. A model can write grammatical nonsense made of perfectly valid words, and this metric will not catch it.
