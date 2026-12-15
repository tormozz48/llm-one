---
term: 'Gradient clipping'
short: 'Limits the length of the gradient while keeping its direction.'
---

## In plain words

A gradient is a hint about which way and by how much to change the model's numbers. Usually it is small, but sometimes, because of unlucky data or plain chance, it becomes huge. If the model obeyed such a hint, it would take a giant step and fly into a bad region that is hard to come back from.

Gradient clipping puts a ceiling on it: if the hint is too long, it is shortened to the allowed length. The direction stays the same, only the size of the step changes.

## A real-life example

Imagine your satnav suddenly says, drive 500 kilometres straight ahead. You will still head the right way, but only for a sensible stretch rather than the full length.

## Technically

The global norm of all gradients is computed; if it exceeds the threshold (1.0) all gradients are scaled down. Insurance against a rare unusual batch.

## In science and AI more broadly

The problem of exploding gradients became visible when training recurrent neural networks, which process text word by word and pass information along a chain. When the error travels backwards along a long chain it can be multiplied over and over, and the gradient grows to enormous values. A single such step can destroy everything the model has learned. Clipping the gradient, that is, limiting its length, was proposed as a simple and cheap remedy.

The trick proved so convenient that it remains a standard part of training in modern transformers too, including large language models. It works as insurance: in ordinary moments it changes almost nothing, and in rare dangerous moments it stops one bad batch of data from wrecking the run.

A misconception is that clipping changes the direction of the step. Usually only the length is cut, so the model still goes where the gradient points, just more cautiously.
