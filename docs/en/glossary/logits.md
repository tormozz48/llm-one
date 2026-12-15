---
term: 'Logits'
short: 'The raw scores the model gives to every possible next token.'
---

## In plain words

When the model decides which token to put next it first produces a score for every possible token: the higher the number, the better it fits. These "raw scores" are called logits. They can be any numbers, including negative ones, and they are not yet probabilities.

To choose a token the scores must be turned into percentages, and that is the job of the softmax function.

## A real-life example

A jury marks performances with scores: 9.1, 7.4, 2.0. The scores show who is better, but they are not yet "chances of winning". To get chances in percent the scores must be converted.

## Technically

Arbitrary real numbers: the larger, the likelier the token. Softmax turns them into probabilities.

## In science and AI more broadly

The word "logit" comes from statistics. There, logistic regression uses a quantity equal to the logarithm of the odds: it turns probabilities between zero and one into numbers on the whole number line, which are convenient to work with. Hence the name.

In neural networks the word has stuck in a broader sense: logits are the "raw" scores at the output of the last layer, before they are turned into probabilities. They can be anything: positive, negative, large. Only their differences matter: the higher the number, the more the model "leans" toward that option.

These scores are used not only in language models but also in image recognition, where the network gives a score to every class, and in reinforcement learning. A common misconception is to treat logits as probabilities. They are not: they do not sum to one and say little individually. Only after normalisation do you get honest probabilities, and many tricks for tuning generation work directly on logits.
