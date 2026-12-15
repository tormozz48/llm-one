---
term: 'Bigram model'
short: 'Predicts the next character from the current one only.'
---

## In plain words

A bigram is the simplest "language model": to guess the next letter it looks only at one, the current letter. After "п" an "о" or "р" is more frequent, after "ь" a space is more frequent, and it knows nothing else.

The text of such a model is incoherent: correct pairs of letters but not words. We started with it because it makes it easy to see how training works, and then built smarter models.

## A real-life example

Like a phone keyboard suggestion that sees only the last letter: it offers something plausible for two letters but cannot assemble a whole word.

## Technically

A V×V table of logits. There is no context so the text is incoherent, but it shows every mechanism that carries over to GPT. The best possible bigram on our text reaches val loss 2.602.

## In science and AI more broadly

The idea of counting which letters or words tend to follow each other is very old. In the early twentieth century Andrey Markov studied sequences of letters in a poem and showed that text can be modelled as a chain in which the next symbol depends on the previous one. Such chains are now called Markov chains.

Later Claude Shannon, the founder of information theory, showed how tables of word-pair and word-triple frequencies can generate pseudo-text that looks more and more like real language. Models based on n-grams (pairs, triples, quadruples of words) underpinned speech recognition, machine translation and phone keyboard suggestions for decades.

The limitation is obvious: such a model remembers only the last symbol or two and has no grasp of meaning, so it quickly slides into gibberish. But as a starting point it is invaluable: any smarter model must at least beat this simple counter, so its score serves as an honest baseline for comparison.
