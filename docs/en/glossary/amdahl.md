---
term: "Amdahl's law"
short: 'The sequential share of work caps the speedup from parallelism.'
---

## In plain words

Amdahl's law says something simple: if some part of the work cannot be split into pieces, then no matter how many helpers you call, you cannot get faster than that part allows. Suppose a quarter of the work must be done strictly one step at a time. Then even with an infinite number of helpers you will speed up at most four times.

For training a model this means: first find what cannot be sped up by parallelism and understand how big it is.

## A real-life example

In a kitchen ten cooks can chop vegetables at the same time, but the soup still takes forty minutes to cook. However many cooks you hire, dinner will not be ready sooner.

## Technically

If a share s of the work is sequential, the speedup cannot exceed 1/s however many cores you add. Copying weights, averaging and the Adam step stay in the main thread, so more than 4 workers do not help.

## In science and AI more broadly

The law was formulated by the engineer Gene Amdahl in the 1960s, when people were discussing whether it was worth building computers with many processors. His conclusion remains useful: if part of the work cannot be split between workers, it sets a ceiling on the speedup, no matter how many workers you add.

This applies beyond computers. Any process with mandatory sequential steps, whether a building site where the foundation must be poured first or a restaurant kitchen, runs into such "bottlenecks". That is why experienced engineers first measure where the bottleneck is and only then add power.

A common misconception: "if we add ten times more processors, it will be ten times faster". In reality the gain is usually much smaller, especially when the workers also have to exchange data.
