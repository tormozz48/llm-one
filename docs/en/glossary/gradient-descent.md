---
term: 'Gradient descent'
short: 'Moving parameters against the gradient of the loss.'
---

## In plain words

Imagine the model has an "error score": the lower it is, the better the model predicts. Gradient descent is a way to push that score down. We look at which way each number in the model should be nudged slightly to make the error smaller, and we nudge it.

Then we repeat this over and over. Every step is tiny, but thousands of steps turn random numbers into a working model.

## A real-life example

You are standing on a hillside in thick fog and want to get down to the valley. You can only see the ground at your feet, so you feel which way the slope goes down, take a step that way, and repeat. Step by step you reach the bottom.

## Technically

w ← w − lr · ∂L/∂w. If increasing w increases the loss, w should decrease. The gradient comes from autograd.

## In science and AI more broadly

The idea of walking downhill is very old: nineteenth-century mathematicians already used it to look for the lowest points of functions. In machine learning it became the main workhorse: almost every neural network, from face recognition to large language models, learns this way. Beyond AI, similar methods are used in statistics, physics, economics and engineering whenever you need to find the best value of something.

For a long time people worried that the method could get stuck in a small dip that is not the deepest one. In practice, for huge neural networks this turned out to matter much less than expected, because there are very many good places to stop. We also learned that the result depends heavily on the step size and on how exactly the direction is computed.

A common misconception is that descent "knows" where the best point is. In reality it only sees the slope right under its feet and simply takes many small steps in a row.
