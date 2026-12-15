---
term: 'Forward and backward pass'
short: 'Forward computes the prediction and the loss, backward computes the gradients of all parameters.'
---

## In plain words

One training step has two parts. First comes the forward pass: the model takes some text, computes its prediction and compares it with the correct answer. The difference is called the error, or loss.

Then comes the backward pass: starting from the error, we move back through all the computations and work out how to change each of the model's numbers so that the error gets smaller. After that the numbers shift slightly and the next step begins.

## A real-life example

Imagine baking a cake from a recipe. First you make it and taste it (forward pass). Then, working out what is wrong, you go back through the recipe in your head: too much sugar, not enough flour. Next time you change exactly that (backward pass).

## Technically

A training step: forward builds the graph of operations, backward walks it in reverse by the chain rule, then the optimiser updates the weights. On the GPU both passes run in a worker.

## In science and AI more broadly

Splitting a computation into a forward and a backward part comes from algorithm theory and numerical methods. The forward pass simply computes the result by the formulas, while the backward pass goes along the same path in reverse and accumulates information about how each step affected the outcome. A similar scheme was used in scientific computing long before neural networks became popular, for instance in optimisation and control problems.

For neural networks the forward-and-backward pair was made practical in the 1980s under the name backpropagation. Its great advantage is that the cost of the backward pass is comparable to that of the forward pass, regardless of the number of parameters. That is why models with billions of numbers can be trained at all. The same pair underlies the training of networks for images, speech and games.

A misconception is that a backward pass means the model reads text backwards. It does not go along the text, but along the chain of computations inside the network.
