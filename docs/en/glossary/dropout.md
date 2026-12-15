---
term: 'Dropout'
short: 'Random zeroing of activations during training to fight overfitting.'
---

## In plain words

When a model memorises its training examples too well, it handles new ones badly. Dropout fights this simply: at every training step a random part of the values inside the model is temporarily set to zero, as if those neurons did not exist.

So the model cannot rely on one favourite path and has to spread its knowledge across many. When training is over, nothing is zeroed and the model works as a whole.

## A real-life example

Imagine a football team where, at each practice, random players are asked to sit on the bench. The rest have to learn to play together, and the team no longer depends on a single star.

## Technically

We do not use it: the corpus is much larger than the model can memorise. Regularisation is planned as a separate stage 16.

## In science and AI more broadly

Dropout was proposed in the early 2010s by researchers looking for a way to fight overfitting, when a network memorises its examples instead of general patterns. The idea draws on two analogies: biology, where brain neurons are noisy and do not always fire, and model ensembles, where averaging many different models gives a more reliable answer. By randomly switching off some neurons, we effectively train a huge number of different sub-networks that share the same numbers.

Dropout was widely used in computer vision, speech recognition and early language models. Over time, as datasets became huge and models began to be trained for only one or two passes over the text, it is often reduced or turned off altogether: on a huge corpus there is simply no time to overfit.

A misconception is that dropout is always on. When you use a finished model, neurons are not switched off; the trick applies only during training.
