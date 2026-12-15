---
term: 'Hyperparameter'
short: 'A training setting that does not learn by itself: LR, batch size, number of layers.'
---

## In plain words

A model has two kinds of numbers. Some it tunes itself during training: these are the parameters. Others we choose in advance, before training starts, and the model never changes them. These are hyperparameters: for example, how big the learning steps are or how many layers the model has.

The right values are not known beforehand, so they are found by trial: run training with different settings and see which works best.

## A real-life example

When you bake bread, the dough rises and turns into crumb on its own, but you choose the oven temperature and the baking time. Those are the hyperparameters: you find them by experience, trying a few loaves.

## Technically

They are chosen by runs that change one thing at a time and are compared on fixed batches. The most important one is the peak learning rate (stage 21).

## In science and AI more broadly

The distinction between what a model learns by itself and what a person sets existed long before neural networks. Classical statistics and machine learning always had "method settings": how many features to use, how strongly to penalise complexity, what window size to take. These came to be called hyperparameters, that is, parameters of a higher level.

How they are chosen has changed a lot. First people tried values on a grid, then it turned out that random search often works just as well, sometimes better. Smarter methods appeared that learn from the results of earlier runs. For the largest models searching is too expensive, so settings are carried over from small experiments to big ones using empirical rules.

A common misconception is that there are universally correct values. In reality the best settings depend on the data, the model size and even on which other settings were chosen, so they have to be checked by experiment.
