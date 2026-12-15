---
term: 'Autograd'
short: 'Automatic computation of gradients by a backward pass over the graph of operations.'
---

## In plain words

To train a model you need to know how each of its numbers affects the error. That information is called the gradient. Deriving formulas by hand for a model made of hundreds of operations is slow and easy to get wrong.

Autograd does it automatically. While the model computes its answer, autograd quietly records every operation, like a shop receipt. Then it walks through the receipt in reverse and works out, one line at a time, how much each step contributed to the final error.

## A real-life example

Imagine a huge restaurant bill. An accountant goes through the receipt from the end and works out which dish inflated the total the most. Autograd checks the contribution of each operation in the same way.

## Technically

Every operation remembers its inputs and knows its local derivative. With the chain rule the gradient flows from the loss to the parameters in one pass. We wrote one on scalars (~150 lines) and then switched to tfjs.

## In science and AI more broadly

Automatic differentiation is an idea from applied mathematics and scientific computing that is many decades old. It has been used in meteorology, physics and engineering, wherever you need to know how a small change in an input will affect the result of a complicated program. Importantly, it is neither symbolic algebra like in a textbook nor a rough estimate of the nudge-and-see kind: it gives exact derivatives by breaking a program into simple operations and applying the chain rule to each.

For neural networks this approach became the foundation of training. Modern libraries such as PyTorch, TensorFlow and JAX are built largely around it: you write ordinary code for a model, and the system remembers what was computed and can walk backwards through it. That lets researchers try new architectures quickly without deriving formulas by hand.

A common misconception is that autograd guesses the gradients. It does not: it computes them exactly and simply does all the bookkeeping for you.
