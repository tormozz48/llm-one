---
term: 'The <unk> token'
short: 'A special token for rare characters that are not in the vocabulary.'
---

## In plain words

\<unk> is a special placeholder token, short for unknown. If the text contains a symbol that is not in the model's vocabulary, it is replaced with this mark so that the program does not break.

The model does not learn what was actually there; it only sees a note saying something unclear stood here. That is why it matters that there are very few such replacements.

## A real-life example

In film subtitles you sometimes see [inaudible]: words were spoken but could not be made out. The viewer knows there is a gap, but what was in it cannot be recovered.

## Technically

A character seen fewer than 50 times cannot be learned, yet it takes a slot in the vocabulary. All such characters are replaced with \<unk> (id 0): 417 characters out of 17 million in our corpus.

## In science and AI more broadly

A token for the unknown word is a legacy of the era when models worked with a fixed vocabulary of whole words. Anything not in the vocabulary was replaced with a single special mark, most often written UNK. This was done in machine translation and in the first neural language models.

The method had obvious drawbacks. Names, rare terms, typos and new words all turned into the same blank, and the meaning was lost. The model could even produce this mark in its answer, which looked absurd. So researchers invented subword tokens and byte-level vocabularies: if any word can be assembled from small parts, there are simply no unknown words left.

Today large models usually have little need for a special unknown token, although other service tokens remain: start of text, end of text, separators. A common misconception is that the model does not know the word when it sees such a mark. In fact the information was lost before the model, at the encoding step.
