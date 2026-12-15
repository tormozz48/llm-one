---
term: 'Residual connection'
short: 'x = x + f(x): a layer only adds a correction to the stream.'
---

## In plain words

Normally a layer fully replaces its input with a new result. A residual connection works differently: the layer computes only a small correction and adds it to what was already there. The original information is not lost, only refined.

That makes a deep model easier to train: if some layer cannot yet do anything useful, it can output nearly zero and the signal simply carries on.

## A real-life example

Imagine editing a shared document in suggestion mode: you do not rewrite the text entirely, you add notes on top of it. Even if the notes are weak, the main text stays where it was.

## Technically

The current character reaches the output bypassing attention, and the gradient does not fade (derivative 1 + f′). Without residuals deep networks barely train.

## In science and AI more broadly

Residual connections appeared in 2015 in networks for image recognition. Researchers faced a paradox: deeper networks, which in theory should be no worse than shallow ones, trained worse. The solution turned out to be simple: let each layer learn not a brand-new result but only a correction to its input, while the input is passed on directly.

This made it possible to train networks hundreds of layers deep, and the trick spread fast: it sits in models for images, sound, proteins and, of course, transformers. One explanation for its success concerns gradients, the hints about how to change the numbers: along the direct path they reach the early layers without fading away.

Today the residual stream is also seen as a shared 'bus' through which layers exchange information. Researchers who study models from the inside often treat it as a common workspace that each layer writes something to and reads something from.
