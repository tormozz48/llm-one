---
term: 'KV cache'
short: 'Stored attention keys and values of past tokens.'
---

## In plain words

When a model writes text, it adds one word at a time. To choose the next one, it has to "look back" at all the previous ones and recall what is important in them. These notes about past words are called keys and values. Recomputing them at every step is wasteful, because they do not change.

The KV cache is a notebook in which the model writes the notes once and afterwards simply takes them out.

## A real-life example

Imagine you are writing a long letter and every time you add a sentence you re-read everything from the beginning to recall what it says. It is much faster to keep short notes in the margin and glance at them.

## Technically

During generation every new token attends to all previous ones. Instead of recomputing their keys and values at every step, we keep them in a cache and compute only the new token's.

## In science and AI more broadly

The idea of a cache, a temporary store that saves you from computing the same thing twice, is one of the oldest in computer science. It is used everywhere: in processors, browsers, databases, websites.

In language models, when text is generated, each new word depends on all the previous ones. Without a cache the model would recompute intermediate values (the keys and values in the attention mechanism) for everything already written. By saving them, it computes only for the last word. Generation becomes noticeably faster.

The price of this convenience is memory. The cache grows with the length of the text, and for long conversations it can take more space than the model itself. That is why a significant part of modern research is devoted to ways of making it more compact.
