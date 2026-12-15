---
term: 'Loss'
short: 'A single number showing how wrong the model is; training minimises it.'
---

## In plain words

Loss is the model's "error counter". We show it a piece of text with the next word hidden, it tries to guess, and we compute one number: how far its guess is from the truth. The smaller the number, the better.

All of training comes down to making this number gradually shrink. If the loss curve goes down, the model is learning. If it stays flat, something is wrong.

## A real-life example

Think of the game "hot or cold": you look for a hidden object while a friend tells you how close you are. Loss is that kind of hint for the model, and step by step it moves to where it is "hot".

## Technically

We use cross-entropy averaged over all batch positions. Everything we improve throughout the project (model size, data, settings) is measured as a drop of this value on the val part of the corpus.

## In science and AI more broadly

The idea of a "loss function" comes from mathematical optimisation and statistics: to improve something automatically you first have to write down, as a number, what "bad" means. Then the task becomes finding the settings that make this number as small as possible.

Almost all modern neural networks, from face recognition to translators and chatbots, are trained this way: take an example, compute the loss, nudge the internal numbers slightly in the direction that reduces it, and repeat this millions of times. The choice of loss function determines what exactly the model will learn.

A typical misunderstanding is that a small loss always means a "smart" model. In reality, on the training data it can be small simply because the model memorised it, while on new data the result turns out worse.
