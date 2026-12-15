---
term: 'WebGPU'
short: 'An API for GPU access; in Node it works through the webgpu package.'
---

## In plain words

A graphics card has thousands of small calculators that can work at the same time. This is ideal for neural networks, where huge tables of numbers have to be multiplied. WebGPU is a way for a JavaScript program to talk to the graphics card.

Thanks to it, training and running models can be much faster than on an ordinary processor.

## A real-life example

A processor is one skilled craftsman, while a graphics card is a huge crew of simple workers. If the task is to pave a square with identical tiles, the crew will manage much faster.

## Technically

tfjs can compute on WebGPU. Data cannot be read from the GPU synchronously (only await data()), so only the worker moved to the GPU while the main thread stayed on WASM. One worker works best: parallelism already lives inside every matrix multiplication.

## In science and AI more broadly

WebGPU is a new standard that lets websites and programs talk to the graphics card directly. It replaced the older WebGL, which was created for drawing three-dimensional graphics and was adapted to calculations in a not very convenient way.

The idea of using a graphics card for ordinary computation is called GPGPU: the card is used not for pictures but for maths. It is what made modern AI possible, because neural networks consist of a huge number of similar operations that a graphics card performs simultaneously.

WebGPU makes this available from the browser without installing special software. That means small models can be trained and run on the user's own device. But support is still uneven, and speed depends on the specific hardware.
