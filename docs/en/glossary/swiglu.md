---
term: 'SwiGLU'
short: 'A gated MLP: silu(gate(x)) ⊙ up(x).'
---

## In plain words

In an ordinary thinking-over block the word's numbers just pass through one filter. In the gated version they are handled by two parallel streams: one prepares the content and the other decides how much of that content to let through. Then the results are multiplied together.

That gives the model more flexibility: it can itself choose which features of the word matter right now and which are better turned down.

## A real-life example

It is like a mixing desk where one person plays the music and another adjusts each track's volume on the fly, deciding how loudly it is heard.

## Technically

The gate decides for every value how much to let through. Three matrices instead of two, so the hidden size is 8C/3 instead of 4C.

## In science and AI more broadly

The idea of 'gates' in neural networks is older than transformers: in LSTM recurrent networks, invented in the 1990s, special gates decided which part of the information to remember and which to forget. The point is simple: instead of merely transforming a number, the network can also regulate how much of it to let through.

In the years after 2016 researchers applied a similar idea to the thinking-over blocks inside text models. Later a paper comparing variants found that a gated version with the smooth SiLU activation was consistently a bit better than the ordinary one at the same number of parameters. This scheme was named SwiGLU.

There is still no settled explanation of why it works, and the authors candidly wrote that they attribute the success, in their words, to 'divine benevolence'. It is a good example of how in AI practice often runs ahead of theory.
