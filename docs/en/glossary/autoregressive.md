---
term: 'Autoregressive generation'
short: 'The model picks a token, appends it to the context and repeats.'
---

## In plain words

Autoregressive generation means the model writes a text one piece at a time and every new piece is chosen taking into account everything already written, including what was just added. Pick a word, append it to the text, look at the new text and pick the next one.

All modern language models write text this way. It has an unpleasant consequence: a mistake at the start drags the whole continuation along because the model continues what it has already written.

## A real-life example

The game of telling a story "one word at a time": each player adds one word looking at the whole history. A shared story emerges from a sequence of short decisions.

## Technically

This is how all modern language models generate. Every next token depends on all previous ones.

## In science and AI more broadly

The word comes from time-series analysis. "Autoregression" means that a quantity is predicted from its own past values. Such models have long been used in economics, meteorology and signal processing: for instance, to forecast tomorrow's temperature by looking at the last few days.

In language models the principle is the same: text is built word by word, and each new word depends on everything already written. The probability of a whole text is split into a product of probabilities of "the next step given the past", which is a simple and exact mathematical formulation.

This approach has a cost: generation proceeds one step at a time and cannot be sped up in parallel, and a mistake at the start can drag the rest along with it. Other approaches exist, such as diffusion models, which draw the whole image at once and refine it gradually, but for text autoregression remains the main method, because language naturally reads from left to right.
