---
term: 'GELU'
short: 'A smooth version of ReLU: x·Φ(x).'
---

## In plain words

A neuron in a model receives a number and decides how much of it to pass on. If it simply passed the number unchanged the whole network would be too simple. A 'bend' is needed: negative numbers are mostly suppressed, positive ones go through.

GELU does this smoothly, without a sharp corner. Very small and negative values are almost zeroed, and large positive ones pass nearly in full. The smoothness helps the model learn more calmly.

## A real-life example

It is like a tap with smooth adjustment instead of an on/off button: a light touch lets almost no water through, a firm turn opens the flow, and the change between them is gentle.

## Technically

tfjs lacks it, so we use the GPT-2 approximation: 0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³))).

## In science and AI more broadly

Activation functions are the 'switches' inside a neuron, and since the early days of neural networks scientists have searched for the best one. At first smooth S-shaped curves were used; later it turned out that the very simple ReLU, which just zeroes out negative numbers, trains deep networks faster and more reliably. It became the standard for a decade.

Then people noticed that ReLU has a sharp corner and 'dead' neurons that freeze at zero forever. Smooth variants appeared, among them GELU, which lets small negative values pass slightly. Its idea is tied to probability: a number is let through with a chance that depends on its size.

GELU became popular in text models, starting with BERT and the early GPT models. People often think the choice of activation is crucial, but in practice the difference can be small, and the choice is frequently driven by habit and by how cheap it is to compute.
