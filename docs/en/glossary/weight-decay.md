---
term: 'Weight decay'
short: 'Pulls weights toward zero so the model does not rely on single features.'
---

## In plain words

Sometimes a model starts relying too much on certain single features: the number responsible for them grows huge. That is a sign that it is cramming rather than understanding. Weight decay gently pulls all of the model's numbers toward zero.

So for a number to stay large it must really be useful. Extra and accidental influences gradually fade away.

## A real-life example

Imagine a wardrobe from which a little unneeded stuff is thrown out every week. What you really use you keep putting back, so it stays. The random junk disappears over time.

## Technically

w ← w − lr·λ·w. A form of regularisation: large weights mean memorising the training texts.

## In science and AI more broadly

The idea of penalising large parameter values appeared in statistics a long time ago: in linear regression it is known as ridge regression or Tikhonov regularisation. The thought is simple: if a model can choose between a simple and a complicated explanation of the data, it is better to prefer the simple one, because it is more likely to work on new data.

In neural networks the same thing is done by gradually "decaying" the weights: at every step they are pulled very slightly toward zero. This helps against overfitting and makes training more stable. It was later found that with adaptive methods such as Adam the classical penalty and decay behave differently, which is why AdamW appeared, where the decay is applied separately.

A misconception is that stronger decay is always better. Too strong a pull drags all weights to zero and the model stops learning anything useful. Like many settings, it is found by experiment.
