---
term: 'LayerNorm'
short: 'Normalises each position vector to mean 0 and variance 1.'
---

## In plain words

Inside a model the numbers pass through many layers and from layer to layer they can grow huge or shrink to almost nothing. Then training goes badly. LayerNorm takes the set of numbers for one word and brings it to a convenient form: the average becomes zero and the spread becomes one.

Afterwards the model has a couple of adjustable numbers that can restore a useful scale if needed. So we get stability without losing flexibility.

## A real-life example

It is like levelling the volume before a conversation: if one person shouts and another whispers, you bring them to the same level so everyone is comfortable to listen to.

## Technically

Without it activation scale drifts from layer to layer. We put it before attention and the MLP (pre-norm), like GPT-2.

## In science and AI more broadly

Normalising data is an old statistical trick: to compare quantities in different units you bring them to a common scale, for example by subtracting the mean and dividing by the spread. In neural networks the idea returned in the 2010s, when it turned out that deep networks train faster and more stably if the numbers inside the layers do not drift to values that are too large or too small.

Batch normalisation came first, computing averages across a group of examples. It proved awkward for text models, so LayerNorm was devised, normalising each example on its own. That is why it works well in transformers and recurrent networks.

A common misconception is that normalisation merely 'cleans the data'. In fact it changes the very landscape that training moves through, making it smoother, and scientists still debate the exact reasons why it helps so much.
