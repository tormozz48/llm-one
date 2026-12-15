---
term: 'Merge rule'
short: 'A record "pair A + B → new token" learned by BPE.'
---

## In plain words

A merge rule is one short entry of the form: if these two tokens stand next to each other, treat them as one. The tokenizer learns such rules by looking at frequent neighbours in the text and remembers them in the order it learned them.

To encode a new text it is enough to break it into letters and apply all the rules one by one. The result matches what happened during learning, and it is the same every time.

## A real-life example

Rules in a kitchen: if a recipe lists flour and sugar one after another, mix them in advance into one blend. Later that blend goes into other recipes as a single ingredient.

## Technically

Rules are applied during encoding strictly in the order they were learned. 4000 rules give a 4000 vocabulary: the first ones glue frequent space+letter pairs and syllables, the last ones whole words.

## In science and AI more broadly

The idea of writing a transformation as a rule where a pair becomes one symbol comes from data compression and from the theory of strings: a set of simple substitutions applied in a strict order can describe surprisingly complex behaviour. Similar rewriting systems appear in linguistics and programming, for example in grammars and compilers.

In tokenizers the table of merge rules is essentially the whole brain of the method. It is learned once from a large text and then used as a recipe: to encode a new word you take its letters and apply the rules one after another in the order they were learned. That is why the same text is always encoded the same way.

A common misconception is that the rules somehow understand language. They only reflect statistics: which neighbours often occurred together. Useful prefixes and endings appear by themselves, but random and odd pieces appear too. The order of the rules matters: shuffle it and the encoded text changes.
