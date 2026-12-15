---
term: 'Parameter (weight)'
short: 'A number inside the model that is tuned during training.'
---

## In plain words

Parameters are the model's "tuning knobs". A model is one huge formula containing thousands or millions of numbers, and these numbers decide what it answers. Before training they are random and the model talks nonsense. Training is the gradual adjustment of all the numbers so that the answers get better.

When people say "a model with 12 million parameters" they mean how many such numbers are inside. The more there are, the more the model can remember and understand, but the longer and more expensive it is to train.

## A real-life example

Picture a sound engineer's mixing desk with thousands of sliders. While they are set at random the sound is awful. Training is somebody patiently moving every slider until the music sounds good.

## Technically

Model size is counted in parameters: bigram 26K, the first GPT 125K, the final one 12.2M. Parameters are stored in matrices (embeddings, attention projections, MLP) and these are what the optimiser changes.

## In science and AI more broadly

The idea of fitting numbers in a formula to data is the foundation of all statistics and natural science. When a scientist draws a line through points on a graph, the line has two parameters: a slope and an offset. They are chosen so that the line describes the measurements as well as possible. The least-squares method that does this has been known since the nineteenth century.

A neural network works the same way, except it has not two numbers but millions or even hundreds of billions, and its formula is layered and very flexible. A model's size in parameters has become the main measure of its power, and recent years have shown that with enough data, more parameters usually improve quality.

But the parameter count is not everything. A common misconception is that bigger is always better: a small model trained on good data can beat a large one trained badly. Also, a model with very many flexible parameters may simply memorise the training examples without learning to generalise, which is called overfitting.
