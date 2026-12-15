---
term: 'Evaluation on fixed batches'
short: 'The same set of batches for every comparison.'
---

## In plain words

To understand whether a model has got better, it must be checked on the same tasks. Fixed batches are a pre-chosen set of text pieces that does not change between checks. Each time the model takes the same "exam".

If the pieces were new each time, the result would bounce up and down simply because one piece is easier than another, and we would not know what actually changed.

## A real-life example

It is like measuring a child's height every month against the same mark on a door frame, not in a new place with a different ruler each time. Then the difference between measurements is real growth, not measuring error.

## Technically

Random 5 batches gave noise of ±0.01–0.02, exactly the size of the effects we look for. Fixed 40 batches × 16 (seed 7) give identical numbers on repetition, and loss is computed separately for literature and Wikipedia.

## In science and AI more broadly

The principle of "check on data that was not used for tuning" is one of the oldest in statistics and in science generally. Even before computers, scientists knew that an explanation fitted to already known facts is worth nothing until it predicts new ones.

In machine learning, data is usually split into training and evaluation parts. The model learns from the first and its quality is measured on the second. For research benchmarks and competitions, the evaluation sets are fixed and left unchanged for years so that results from different teams can be compared.

A common trap: if evaluation data accidentally leaks into training, the numbers look great but are misleading. Another trap: if you compare models on different random chunks, part of the differences is just noise.
