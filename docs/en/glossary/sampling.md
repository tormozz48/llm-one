---
term: 'Sampling'
short: "Random choice of a token from the model's probability distribution."
---

## In plain words

Sampling is "rolling a die" weighted by the model's probabilities. If after the word "Князь" the model gives 40% to "Андрей", 25% to "Пьер" and 35% to everything else, we take "Андрей" in 40% of cases, "Пьер" in 25% and so on.

Because of randomness the same question gives a different text each time. Temperature, top-k and top-p are used to control the degree of randomness.

## A real-life example

A roulette wheel with sectors of different size: the big sector comes up more often but sometimes a small one does. The sectors are the probabilities of words.

## Technically

It is controlled by temperature, top-k and top-p. Different settings trade coherence against variety; our defaults are T 0.8 and p 0.95.

## In science and AI more broadly

Random sampling is one of the central ideas in statistics: to understand a large collection, it is enough to take random elements from it. In computer science, Monte Carlo methods, named after the casino, are built on this: when a problem is hard to solve with a formula, you solve it with many random trials.

In language models the model produces not a finished word but a probability distribution over all possible words, and then you can either pick the most probable word or draw one at random according to those probabilities. The second way gives variety: the same question can lead to different yet still sensible answers.

This brings creativity but also risk: randomness sometimes picks a rare word and the text wanders off. That is why ways of limiting the choice were invented. A common misconception is that "random" means "meaningless". The choice stays weighted: likely words come up far more often than strange ones.
