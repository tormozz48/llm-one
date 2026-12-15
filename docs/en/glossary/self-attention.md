---
term: 'Self-attention'
short: 'Every position gathers information from previous ones, weighting them by content.'
---

## In plain words

To understand a word you often need to know what surrounds it. In 'The cat did not sit on the sofa because it was tired', the word 'it' refers to the cat. Self-attention lets each word look at the other words in the sentence and take what it needs for understanding.

The model decides for itself which words to look at more strongly and which less. This way a word is enriched with meaning from its context and stops being an isolated set of numbers.

## A real-life example

It is like a meeting: before speaking, each participant listens to the others, paying closer attention to some than to others. Their final thought already takes into account what their colleagues said.

## Technically

A position builds a query, a key and a value. The weight of position j for position i comes from q_i·k_j normalised with softmax. This is the central idea of the transformer (2017).

## In science and AI more broadly

Self-attention became famous in 2017 with the transformer paper, but its roots lie in earlier work on attention in translation and in ideas about associative memory. The main novelty was that a sequence can 'look at itself', not just at another sequence, and that everything is computed in parallel.

Previously texts were handled by recurrent networks, which read words one at a time and passed 'memory' down the chain. That is slow and holds on poorly to information from far back. Self-attention lets any word turn directly to any other, and graphics cards can do such computations very quickly.

Today the mechanism is applied beyond text: to images cut into pieces, to sound, to protein chains and to robot data. A common misconception is that it resembles human attention. It is a mathematical operation of weighted averaging, and the name is only a figure of speech.
