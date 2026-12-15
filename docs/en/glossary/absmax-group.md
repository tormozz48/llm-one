---
term: 'Groups and the absmax scale'
short: 'One scale multiplier per group of 32 weights.'
---

## In plain words

To compress numbers you have to "round" them to a small set of values. But rounding needs a ruler: from which number to which do we count? The absmax scale is the simplest way: take the number with the largest magnitude in the group and make it the end of the ruler.

We cut the weights into small groups and remember a separate multiplier for each group. This way one overly large number does not spoil the rounding of neighbours in other groups.

## A real-life example

It is like taking photos of people in groups: for each group you choose a frame fitted to its tallest person. If you picked one frame for the whole stadium, it would be far too big for everyone else.

## Technically

scale = max|w| / 127 (or / 7 for int4). One scale per matrix is tuned to the largest weight and crushes the small ones; groups of 32 cost +1 bit per weight.

## In science and AI more broadly

The idea of storing numbers with a shared scale comes from long-standing practice in data compression and signal processing, for example in recording sound and images. To fit many values into few bits, you find the value with the largest magnitude and express the rest as fractions of it.

In neural networks this became a key quantisation technique. If there is a single scale for a whole huge matrix, one unusually large number spoils the precision of all the others. So weights are divided into small groups and each group gets its own scale: outliers only harm their own group.

The trade-off is clear: the smaller the group, the more accurate, but the more space the multipliers themselves take. Group size is chosen as a balance between quality and savings, and different libraries choose different values.
