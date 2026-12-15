---
term: 'Adam'
short: 'An optimiser with a separate step size for every parameter.'
---

## In plain words

Training a model is a series of small steps: at each step we check which way to nudge the model's numbers so the error shrinks. The simplest recipe is to take a step of the same size for every number. But different numbers behave differently: some jump around nervously, others hardly move.

Adam keeps a short history for every number separately. If a number keeps getting similar hints, its step is bolder; if the hints swing back and forth, the step is more careful. That makes training smoother and faster.

## A real-life example

Think of a driver on a mountain road. On straight stretches they press the gas confidently, and on hairpin bends they slow down. Adam does the same, but separately for every parameter.

## Technically

Keeps moving averages of the gradient and its square. The standard for transformers; later we replace it with AdamW.

## In science and AI more broadly

Adam appeared in the mid-2010s as a way to make neural network training less finicky. It grew out of older optimisation ideas: plain gradient descent (walk downhill on the error surface) and momentum, where each step also remembers the previous ones, like a rolling ball. The name comes from adaptive moment estimation: the optimiser tracks the average direction of the gradient and how much it usually jumps around.

Today Adam and its descendants are the default almost everywhere: in models for images, speech, recommendations and, of course, large language models. People like it because it works well out of the box and does not need long tuning of the learning rate for each new task.

A common misconception is that Adam is always better than plain gradient descent. On some problems, such as classic computer vision, ordinary descent with momentum can still match or beat it. Adam simply has fewer ways to go badly wrong.
