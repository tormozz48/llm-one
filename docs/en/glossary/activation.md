---
term: 'Activation function'
short: 'The nonlinearity after a linear layer: tanh, ReLU, GELU, SiLU.'
---

## In plain words

An activation function is a small "switch with shades" after every layer of neurons. Without it, however many layers are stacked, the result stays the same simple proportion rather than an ability to recognise complex things. The nonlinearity lets the network assemble complex patterns from simple parts.

Examples: tanh "squeezes" values between −1 and 1, ReLU zeroes negatives, GELU and SiLU do it smoothly. Our model used GELU and later SiLU.

## A real-life example

A dimmer with a "threshold": while the signal is weak the lamp stays off, and once it is strong enough it begins to glow. The response is not merely proportional to the push.

## Technically

A composition of linear layers is linear again, so without a nonlinearity two layers would be no stronger than one. In the mini MLP of stage 3 it is tanh, in GPT GELU, later SiLU inside SwiGLU.

## In science and AI more broadly

The idea of a neuron "switching on" comes from biology: a real nerve cell stays quiet until the signals from its neighbours reach a threshold, and only then fires an impulse onward. The first mathematical neuron models in the middle of the twentieth century copied exactly this behaviour: add up the inputs, then give a sharp yes-or-no.

Later it turned out that learning needs smooth functions whose slope can be computed, so the sigmoid and the hyperbolic tangent appeared. Then researchers found that a very simple rule, "zero out the negatives and keep the positives" (ReLU), trains deep networks faster and more reliably. Modern language models often use smoother relatives of it.

The key thing to remember: without such a nonlinearity, no matter how many layers you stack, the whole network collapses into a single plain matrix multiplication and cannot learn anything complicated. The activation is the bend that gives depth its meaning. It is used everywhere, from face recognition to shop recommendations.
