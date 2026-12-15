---
term: 'MLP (multilayer perceptron)'
short: 'Layers of neurons in a row: a weighted sum and a nonlinearity.'
---

## In plain words

An MLP (multilayer perceptron) is the simplest "neural network": several layers of "neurons". Each neuron takes numbers, multiplies them by its weights, sums them and passes the result through an activation function. Layers follow each other and one layer's output is the next layer's input.

In a transformer such a network works "inside every word" after attention: attention gathers information from neighbours and the MLP thinks it over. This is where most of the model's "knowledge" is stored.

## A real-life example

An assembly line in a factory: at each station the part is processed a little and after several stations a blank becomes a finished product.

## Technically

A neuron computes tanh(w·x + b). In stage 3 we built an MLP from the scalar nodes of our own autograd; in the transformer the same thing is called feed-forward and is applied to each position separately.

## In science and AI more broadly

The multilayer perceptron is one of the oldest and most important kinds of neural network. The first perceptrons appeared in the 1950s, and the simplest ones, without hidden layers, could not even solve some elementary problems, which for a time cooled interest in neural networks.

Later it was understood that if you add intermediate layers with a nonlinearity between input and output, the network can approximate almost any function. This is even proved mathematically, and the result is often called the universal approximation theorem. The backpropagation method made training such networks practical.

Today MLPs are everywhere: as standalone models for tables and simple forecasts, and as building blocks inside complex networks, including transformers. A common misconception is that in a transformer all the work happens in the attention mechanism. In fact a large share of the parameters and computation sits in these blocks, and they are believed to store a lot of the learned knowledge.
