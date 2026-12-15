---
term: 'Batch'
short: 'Several training windows processed in one pass.'
---

## In plain words

A batch is a stack of training examples that the model handles at once. Rather than adjusting after each single example, it looks at 32 or 64 together and averages where to move. This makes the adjustment more accurate and the computation on a graphics card faster.

One piece of text yields many examples at once: "п" → "о", "по" → "м", "пом" → "е" and so on.

## A real-life example

A teacher marks a whole stack of exercise books at once and learns from them what the entire class confuses rather than reacting to a single pupil's mistake.

## Technically

Random windows of length blockSize+1 are taken from the text and the target is shifted by one token. One window yields blockSize "predict the next one" examples. A batch is faster to compute and averages out gradient noise.

## In science and AI more broadly

Working with groups of examples instead of a single one is older than neural networks. In statistics and numerical methods it has long been known that an average over many measurements is more reliable than one: random outliers cancel each other out. That is why optimising on "mini-batches" became the standard way to train neural networks of any kind, from image recognition to translation to large language models.

There is also a hardware reason. Graphics cards are built to apply the same operation to many numbers at the same time. Processing 64 examples together is almost as fast as processing one, so a batch also keeps the hardware busy.

Batch size is a trade-off. A very small batch gives a noisy, jittery adjustment; a very large one needs a lot of memory and sometimes makes results worse. Large models are trained with batches of millions of tokens, and to fit such a batch in memory it is split into pieces whose gradients are accumulated over several passes.
