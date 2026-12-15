---
term: 'Softmax'
short: 'Turns logits into probabilities that sum to 1.'
---

## In plain words

Softmax turns any scores into percentages that sum to 100%. A big score gets a big percentage, a small score a small one, but no token gets exactly zero.

The function has an important property: it amplifies differences. If one option has a noticeably higher score it takes almost all the percentage. That is why its result is so sensitive to temperature (see the demo below).

## A real-life example

Sharing a prize fund: whoever has more points gets a larger share, and all shares together always add up to the whole fund.

## Technically

p_i = exp(z_i) / Σ exp(z_j). In practice the maximum is subtracted from the logits so that exp does not overflow; the result does not change.

## In science and AI more broadly

The function comes from statistical physics: a similar formula describes how particles spread over energy levels at a given temperature. The higher the energy, the less likely the state, and the temperature sets how "blurred" the distribution is. That is where the important role of temperature in text generation comes from.

In machine learning softmax solves a simple problem: turning any set of scores into a set of probabilities that are positive and add up to one. The name reflects a soft version of the "maximum" function: it does not just pick a winner but gives it a large share while leaving a little to the others.

It is used not only in language models but wherever one option must be chosen from many: image classification, the attention mechanism, reinforcement learning. A common misconception is that the output probability reflects real confidence. Neural networks are often overconfident, and 90 percent from a softmax does not mean the model is right nine times out of ten.
