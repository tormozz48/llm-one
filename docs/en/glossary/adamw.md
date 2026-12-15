---
term: 'AdamW'
short: 'Adam with weight decay applied directly to the weights.'
---

## In plain words

When a model trains too eagerly, it can start fitting its numbers to specific examples and do worse on new ones. One way to prevent this is to gently pull all the model's numbers toward zero: at every step they shrink a little. This is called weight decay.

In plain Adam this effect gets mixed up with the other hints and is distorted. In AdamW the decay is a separate, honest step: first the optimiser moves the numbers according to the hints, then all of them shrink slightly.

## A real-life example

Picture a gardener trimming a bush. First the bush grows however it wants (the optimiser step), and then the gardener always gives the whole thing a light trim so it does not sprawl without limit.

## Technically

Decay is decoupled from the adaptive step and applied only to matrices (not to biases and LayerNorm). Settings as in GPT-3 and Llama: β1 0.9, β2 0.95, λ 0.1.

## In science and AI more broadly

The idea of penalising overly large numbers so a model does not overfit is very old: in statistics it is called regularisation, and the squared-penalty version is known as ridge regression. In plain gradient descent, adding such a penalty and shrinking the weights directly (weight decay) are essentially the same thing. But when adaptive optimisers like Adam became popular in the 2010s, researchers noticed that a penalty folded into the gradient no longer behaves as intended, because the adaptive step distorts it.

The fix was to separate the two jobs: compute the optimiser step on its own, and shrink the weights on their own, directly. That is AdamW, and today it is one of the most widely used optimisers for training transformers, including large language models, as well as image models.

A common misconception is that AdamW is a completely different algorithm. In reality it is Adam with the regularisation applied in a cleaner way, and that small change noticeably improves final quality.
