---
term: 'SGD'
short: 'The simplest step: w ← w − lr · grad.'
---

## In plain words

SGD is the simplest way of training. The model looks at a small portion of texts, works out how each number should be adjusted, and adjusts them by the same fraction. The word "stochastic" means that the portions are picked at random.

This method has no memory: each step is made only from what is visible right now. It is simple and it works, though smarter methods usually train faster.

## A real-life example

You are walking through an unfamiliar town toward the centre and at every crossroads you ask a random passer-by for directions. Sometimes they are wrong, but overall you head the right way and eventually arrive.

## Technically

Stochastic gradient descent with no memory of past steps. We used it on our own autograd; in tfjs models it was replaced by Adam and then AdamW.

## In science and AI more broadly

Stochastic optimisation methods were invented in the middle of the twentieth century: instead of looking at all the data at once, you can estimate the direction of movement from a small random piece and still go the right way on average. This saves a great deal of computation, since a dataset can be enormous.

In neural networks the method has proved surprisingly durable: it was used to train the first networks and is still used for modern models, often with additions such as momentum or adaptive steps. Newer algorithms like Adam are more convenient, but for many tasks, especially in computer vision, the simple method with good tuning remains strong.

A useful observation by researchers is that the noise from random sampling is not only a nuisance. It helps avoid getting stuck in bad places and is thought to sometimes even improve how well the final model generalises. A misconception is that "stochastic" means "inaccurate and random": in fact, on average it moves in a quite predictable way.
