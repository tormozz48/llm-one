---
term: 'Scaling laws'
short: 'How loss depends on model size, data and compute.'
---

## In plain words

Scaling laws are an observation: the bigger the model, the more text it has read and the longer it has been trained, the fewer mistakes it makes. And not just anyhow, but along a fairly smooth curve that you can use to make forecasts.

This matters because training large models is expensive. Thanks to such curves you can try things first on small models and roughly understand what to expect from a big one.

## A real-life example

It is like baking: if on a small trial batch you worked out how the taste changes with the amount of flour and the time in the oven, you can predict quite accurately how a huge wedding cake will turn out.

## Technically

Kaplan et al. (2020): over a wide range the shape of the network matters little. Chinchilla: ~20 tokens per parameter. A model 5× larger gave us −0.10 per character, more than all the tuning of stages 18–22.

## In science and AI more broadly

The phrase "scaling law" is familiar to physicists and biologists: the sizes of many phenomena are linked by power relationships, for example how the properties of animals change as their mass grows. In the late 2010s and early 2020s researchers noticed a similar pattern in neural networks: if you increase the model, the data and the compute, the error falls along a smooth and predictable curve.

This changed how development is done. Instead of blind trials, you can train several small models, draw a curve through their results and estimate what a large one would achieve before spending a huge amount of money on it.

But a "law" here is not like one in physics: it is an observation that holds within the ranges studied. Curves can flatten out, and what exactly a model can do does not always follow the error smoothly.
