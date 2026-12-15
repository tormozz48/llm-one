---
term: 'Causal mask'
short: 'Forbids a position to look into the future.'
---

## In plain words

When a model is learning to predict the next word it must not see the answer. The causal mask is a 'curtain' that hides from every word all the words to its right. A word sees only itself and what came before.

Without the curtain training would be cheating: the model would just copy the next word from the text and learn nothing. In real use the future words do not exist yet anyway, so the curtain makes training resemble real life.

## A real-life example

It is like reading a detective novel with a sheet of paper covering everything below the current line. You can guess who the murderer is, but you cannot flip to the end and cheat.

## Technically

During training the model predicts character t+1; if it could see it the task would be trivial. −10⁹ is added above the diagonal so softmax gives 0 there.

## In science and AI more broadly

The word 'causal' comes from 'cause': a cause comes before its effect, and the future cannot influence the past. This rule has long been familiar in statistics and signal processing: when forecasting a time series, for example, tomorrow's prediction may only use data already known today.

In neural networks the idea lives in autoregressive models, which produce data step by step, each new item depending only on the earlier ones. Language models work this way, but so do some audio generators and some image models that paint a picture piece by piece.

A common misunderstanding is that the mask exists only to stop the model from 'peeking'. In fact it makes training efficient: in a single pass the model learns to predict the next item at every position at once. For other tasks the mask is removed on purpose: models that must understand a whole text, for example for classification, look in both directions.
