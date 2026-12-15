---
term: 'Chain rule'
short: '∂o/∂w = ∂o/∂n · ∂n/∂w: derivatives multiply along a path.'
---

## In plain words

Imagine a chain of causes: turning the steering wheel changes the car's heading, and the heading decides where the car ends up. To see how the wheel affects the destination, you just multiply two effects: wheel on heading, and heading on destination.

The chain rule is exactly this kind of multiplication. A neural network has many links, and to find out how one number at the start affects the error at the end, we multiply the effects along every link of the path.

## A real-life example

It is like gears on a bicycle: if one gear spins the next one twice as fast, and that one spins the third three times as fast, the overall speed-up is six times. We simply multiply.

## Technically

So each operation only needs its own local derivative. If a node is used several times, the gradients along the paths add up (+=).

## In science and AI more broadly

The chain rule is a classic result of calculus, taught in school and in the first years of university. Its meaning is simple: if one quantity depends on another, and that one on a third, then the overall rate of change is the product of the rates along each link in the chain. It appeared together with calculus itself, in the work of Newton and Leibniz, and has been used ever since wherever dependencies are nested: in physics, economics, engineering.

In machine learning it became the key to everything. A neural network is a long chain of simple functions, and to find out how the very first number affects the error at the very end, you multiply the effects of all the links. That is exactly how backpropagation works, the method that made training multi-layer networks practical in the 1980s.

A misconception is that neural network training rests on complicated new mathematics. In fact its core is that same school rule, applied a very large number of times.
