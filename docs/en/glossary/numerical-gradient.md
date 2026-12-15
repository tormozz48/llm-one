---
term: 'Numerical derivative'
short: '(L(w+h) − L(w−h)) / 2h: a gradient check without autograd.'
---

## In plain words

There is a simple way to learn how a number affects the error: increase it slightly, look at the error, then decrease it slightly and look again. The difference between the two results shows where the slope goes. That is the numerical derivative.

But for a model with millions of numbers you would have to run the model millions of times for a single step, which is far too slow. Still, the method is great for checking whether the fast way made a mistake.

## A real-life example

To see how steep a road is, you can take one step forward and one step back and compare the height. That is slow if you check every metre of the path this way, but as a sanity check of a quick terrain map it is very reliable.

## Technically

Needs two model runs per parameter, so it is unusable for training but excellent for checking autograd: ours, the numeric one and tfjs agreed to six digits.

## In science and AI more broadly

Numerical differentiation is one of the oldest tricks of computational mathematics: instead of deriving a formula for the derivative, you simply evaluate the function at two nearby points and see how much the result changed. People computed this way long before computers, and it is still used in engineering and science when formulas are too complicated or unknown.

The method has a subtlety: if the step is too large, the approximation is crude, and if it is too small, rounding errors of the computer get in the way. A sensible compromise has to be found.

In machine learning numerical derivatives are rarely used for training itself, because they are too slow for large models. They remain a reliable way of checking, though: developers use them to make sure that fast automatic gradient computation contains no mistakes. Such a check often saves long and painful bug hunts.
