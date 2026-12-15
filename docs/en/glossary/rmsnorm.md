---
term: 'RMSNorm'
short: 'LayerNorm without centring and shift: only division by the root mean square.'
---

## In plain words

The job of normalisation is to stop the numbers inside the model from growing too large or shrinking too small. RMSNorm does it in the simplest way: it works out the 'typical size' of the numbers in a set and divides by that size.

It differs from the more elaborate normalisation in that it does not shift the numbers towards zero. There are fewer operations, and the result is almost as useful for training.

## A real-life example

It is like scaling a photograph up or down to fit a frame: you change only the size, without shifting the picture inside the frame.

## Technically

Fewer operations, half the parameters, the same quality.

## In science and AI more broadly

RMS stands for 'root mean square'. It is an old quantity from physics and engineering: it is how, for example, the effective voltage of alternating current or the loudness of a signal is measured. It shows the typical size of a set of numbers regardless of sign.

The idea behind RMSNorm is that LayerNorm performs two operations, centring and scaling, and researchers suspected that mainly the second one matters. Without subtracting the mean there is slightly less computation, while quality in experiments stays comparable. It is a small saving, but in huge models it adds up.

This variant became popular in large open language models. It illustrates a general trend well: many complications in neural networks turn out on inspection to be unnecessary, and a simplified version works just as well. But every simplification must be checked by experiment rather than taken on faith.
