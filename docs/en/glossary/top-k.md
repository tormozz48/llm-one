---
term: 'top-k'
short: 'Keeps only the k most likely tokens when sampling.'
---

## In plain words

Top-k says: consider only the k most probable options and strike out the rest. If the vocabulary has thousands of tokens, the "tail" of improbable words together holds a noticeable share and sometimes a piece of nonsense pops out of it. Cutting off the tail protects against that.

The drawback: k is always the same. Sometimes there are three sensible options and sometimes forty, and a fixed k either cuts off something good or keeps junk. Top-p solves this problem.

## A real-life example

In a restaurant menu you look only at the first five dishes of the "popular" section and do not read the rest.

## Technically

All others get probability 0. Cuts off the long tail of unlikely junk.

## In science and AI more broadly

The technique arose from a practical problem: when words are chosen randomly by probability, the distribution has a "long tail" of thousands of very unlikely words. Each has almost no chance, but together they add up to a noticeable share, and every so often randomness pulls out some absurd word, after which the text loses its thread.

The simple fix: keep only the k most probable options, discard the rest and choose among those left. The method is known from work on neural text generation in the late 2010s and quickly became standard. A similar idea, cutting off the tail, appears in other fields too, for instance when selecting candidates in search.

The method's weakness is that k is fixed. Sometimes the model has exactly one obvious option and almost everything should be cut, and sometimes there are dozens of reasonable options and a hard limit discards good ones. This is exactly the weakness that selection by cumulative probability addresses, so the two are often used together.
