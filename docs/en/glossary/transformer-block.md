---
term: 'Transformer block'
short: 'Attention + MLP, each with LayerNorm and a residual.'
---

## In plain words

A block is one 'floor' of the model. It has two steps: first the words exchange information with one another (attention), then each word thinks over what it has received on its own. Around each step there is normalisation to keep the numbers convenient, and a direct connection that preserves the original information.

The model consists of many identical blocks stacked on top of each other. With each floor the understanding of the text becomes deeper.

## A real-life example

Picture a multi-storey office: on each floor there is first a general meeting where everyone shares news, then each employee processes what they heard alone. Then everything moves to the next floor, where the same happens at a higher level.

## Technically

x = x + Attention(Norm(x)); x = x + FFN(Norm(x)). A stack of such blocks plus embeddings and an output layer makes a GPT. Attention moves information between positions, the MLP computes within a position.

## In science and AI more broadly

The transformer was introduced in 2017 for machine translation, and its key engineering idea was to build the model from identical repeating blocks. This modular approach is familiar from other fields: buildings are built from standard bricks, programs are assembled from functions, image networks from repeating convolutional blocks.

Repetition proved very convenient. To get a bigger or smaller model you just change the number of blocks and their width, and the scaling laws that researchers noticed later showed that quality grows predictably with size. This turned model building into a more plannable engineering process.

The details inside the block are constantly refined: the kind of normalisation, the activation function and the way positions are handled all change. But the general scheme of 'attention plus thinking-over around a shared main path' has stayed since 2017, and is used not only for text but also for images, sound and video.
