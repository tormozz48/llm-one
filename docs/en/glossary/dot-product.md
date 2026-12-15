---
term: 'Dot product'
short: 'The sum of pairwise products of coordinates: a measure of vector similarity.'
---

## In plain words

The dot product is a quick way to find out how much two lists of numbers "point in the same direction". The numbers are multiplied pair by pair and summed. If big numbers sit in the same places the result is large, otherwise it is small or negative.

The model uses it to measure "how similar": how well one word's question fits another word's answer. The higher the result, the more attention one word pays to the other.

## A real-life example

Two people rated 5 films on a ten-point scale. If both give high marks to the same films their tastes agree, and the sum of the products of their ratings comes out large.

## Technically

In attention the larger q·k, the more attention a position receives. The output logits under weight tying are also dot products of the hidden state with token embeddings.

## In science and AI more broadly

The dot product comes from geometry and physics. It was studied long before computers: it tells you how much two arrows (vectors) point in the same direction. If the arrows point almost the same way, the result is large and positive; if they are perpendicular it is zero; if they point in opposite directions it is negative.

In physics it is used to compute the work done by a force, in computer graphics the brightness of a surface, in search engines how similar documents and queries are. That is why in machine learning it became the universal way to ask: "how similar are these two sets of numbers?".

In neural networks almost everything boils down to a huge number of dot products: every matrix multiplication is made of them. A common misconception is that the "similarity" is absolute. In fact the result also depends on the lengths of the vectors, so people often normalise the numbers or divide by a scale so that long vectors do not win simply because of their size.
