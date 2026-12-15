---
term: 'Gradient'
short: 'For each parameter: how the loss changes if it grows a little.'
---

## In plain words

The gradient answers a simple question: "If I increase this number in the model a tiny bit, will the error go up or down, and by how much?" Every number in the model gets such an answer, and together they show how best to adjust the model.

If increasing a number makes the error grow, the number should be decreased, and the other way around. The larger the gradient in absolute value, the more strongly that number affects the result.

## A real-life example

You are adjusting a shower: you turn the hot tap a little and feel whether the water got warmer or colder. That is the gradient for one knob: the direction and strength of the reaction. A model's gradient is such feelings for all the knobs at once.

## Technically

A positive gradient means "decrease the parameter", a negative one "increase it". One backward pass (autograd) yields the gradients of all parameters; the norm of their vector is controlled by clipping.

## In science and AI more broadly

The word "gradient" comes from calculus and physics. For a function of several variables, the gradient gathers together the "rates of change" along every variable and points in the direction of steepest increase. In physics it is used, for example, to describe differences in temperature or pressure: heat flows against the temperature gradient.

In machine learning gradients became a mass-market tool when convenient ways appeared to compute them automatically for very complicated formulas. Earlier, formulas had to be differentiated by hand, which limited how complex models could be. Today gradients are computed automatically for networks with billions of numbers, and that is what made modern AI possible.

A common confusion: the gradient is not the answer and not the "error" itself. It is a hint about direction. It tells you where to move, but not how far you can safely go. It is also only valid near the current point: a bit further away the slope may already be different.
