---
term: 'Feed-forward (MLP)'
short: 'Per-position computation: C → 4C → C with GELU.'
---

## In plain words

Attention gathers information from all the words, and this block then 'thinks it over' for each word separately. It takes the numbers describing a word, expands them into a bigger set (more room to think), passes them through a non-linear filter and squeezes them back to the original size.

The non-linear filter is the key part: without it several layers in a row would be equivalent to one simple operation. It is what lets the model pick up complex patterns instead of merely adding and multiplying.

## A real-life example

Picture a cook who first spreads the ingredients over a big table so they are easier to work with, discards some, mixes others, and then gathers the finished dish back onto a single plate.

## Technically

Attention moves information but hardly computes anything. This layer holds about two thirds of the transformer parameters.

## In science and AI more broadly

The pattern 'linear step, then a non-linearity, then another linear step' is the classic multilayer perceptron, one of the oldest kinds of neural network. Such networks appeared in the middle of the twentieth century, and in the 1980s convenient ways to train them were found. Theory says that even this simple network, given enough neurons, can approximate a very wide range of functions.

In other fields the same trick sits inside convolutional networks for images, recommendation systems and robot controllers. Everywhere it plays the role of a 'feature processor'.

For a long time people thought that in transformers attention was the main thing and this block was secondary. Then researchers found that it stores a large part of the model's knowledge, and it takes roughly two thirds of the parameters in a layer. Today it is studied as a kind of model 'memory', although the exact mechanism is still not fully understood.
