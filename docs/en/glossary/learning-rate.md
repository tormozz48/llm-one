---
term: 'Learning rate'
short: 'The step size of gradient descent; the most important training hyperparameter.'
---

## In plain words

Once we know which way to move each number in the model, we must decide how far to move it. That is what the learning rate sets. It is just a small number by which every step is multiplied.

If the steps are too tiny, the model learns painfully slowly. If they are too big, it keeps jumping over good values and training falls apart. We need the golden mean.

## A real-life example

You are reversing a car into a parking space. If you press the pedal too gently you will crawl for half an hour. If you press too hard you will hit the kerb. The right speed is a good learning rate.

## Technically

Too small never reaches a good point, too large causes jumps or divergence. Small models usually take a larger LR than large ones. Our optimum is 4e-3 for 2.5M parameters.

## In science and AI more broadly

Step size in iterative optimisation methods is an old topic: classical algorithms for finding minima already taught that a step that is too large overshoots the target, while one that is too small takes forever. In the 1950s mathematicians also proved under which conditions such adjustment converges.

In deep learning practitioners found that the learning rate affects the result more than almost any other setting. This led to tricks that change it during training: ramp up smoothly first, then decrease gradually. Methods such as Adam appeared that adapt the step for each number separately.

Common misconceptions are that smaller is always "safer" and that one good value suits every model. A step that is too small can get stuck at a poor result for good, and the best value usually depends on model size and data volume, so it has to be searched for again.
