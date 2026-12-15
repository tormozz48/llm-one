---
term: 'Weight tying'
short: 'The output layer uses the same matrix as the embedding.'
---

## In plain words

At the start the model turns each word into a set of numbers, and at the end, conversely, picks a word from a set of numbers. These are two tables, and in essence they do mirror-image jobs. Weight tying means that both operations use the same table.

That leaves fewer numbers to store and train, and a word is described consistently both at the input and at the output.

## A real-life example

It is like a two-way codebook that both turns a word into a code and decodes a code back into a word. You do not need to compile and keep two different books, one is enough.

## Technically

logits = h · Eᵀ. Saves V×C parameters (−23% for us) and speeds up the step. Small models use it, large ones dropped it.

## In science and AI more broadly

The idea of sharing parameters between parts of a model is old and well tested. Convolutional networks use the same filter in all parts of a picture, and recurrent networks apply the same weights at every time step. The motive is always the same: fewer parameters mean less risk of memorising the training data and easier training.

For language models the observation was made in 2016 and 2017: the matrix that turns words into vectors and the matrix that turns vectors back into word scores do essentially inverse things, and they can be made the same one. This saves memory and often slightly improves quality, especially in small models.

But in large models, where these matrices make up a small share of all parameters, the trick gives less, and many big models do not use it. So it is not a universal rule but a tool that is mainly useful when the vocabulary is large compared with the rest of the model.
