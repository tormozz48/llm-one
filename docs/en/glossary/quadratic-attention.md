---
term: 'Quadratic cost of attention'
short: 'The T×T attention matrix grows as the square of the context length.'
---

## In plain words

For every word to be able to look at all the earlier ones, every pair of words has to be compared. With ten words there are about a hundred pairs. With ten times more words, a hundred, there are about ten thousand pairs, a hundred times more.

That is exactly why a long text is very expensive and models limit the context length: otherwise there would not be enough computation and memory.

## A real-life example

Imagine a party where every guest must shake hands with every other guest. For ten guests that is a modest number of handshakes, but for a thousand guests it is nearly half a million, and the evening ends before everyone has said hello.

## Technically

A step with context 256 is 15–20% slower at the same number of tokens. It is the main limitation of transformers and is behind the KV cache and every long-context trick.

## In science and AI more broadly

The word 'quadratic' comes from computational complexity theory, which studies how time and memory grow as a problem gets bigger. If doubling the input makes the work grow fourfold, the dependence is called quadratic. Such algorithms have long been known, and engineers always try to find faster ones.

Attention, in which every element is compared with all the others, is exactly like that. For short texts it is no problem, but with tens or hundreds of thousands of words it becomes a serious limit. So researchers invented many workarounds: sparse attention, sliding windows, approximate methods, and also models of an entirely different type, for example based on state-space ideas.

At the same time ways appeared to speed up the implementation without changing the maths: careful handling of graphics-card memory gives a big gain. So in practice the limit is often not only arithmetic but also memory.
