---
term: 'WASM backend'
short: 'Running tfjs on the CPU through WebAssembly, single thread.'
---

## In plain words

WASM (WebAssembly) is a compact "machine-like" language that browsers and Node.js understand. Programs in it run much faster than ordinary JavaScript. For neural networks this means that the calculations are performed by the computer's ordinary processor, not the graphics card.

It works wherever there is a browser and needs no special hardware, but in its simple mode it uses only one processor core, so for big workloads it can be slow.

## A real-life example

It is like an interpreter who knows one language well and copes everywhere it is spoken. Not the fastest specialist, but you can work with them in any country.

## Technically

The multithreaded build does not start in Node, so everything on the CPU runs in one thread, which led to data parallelism on workers. The main thread stays on WASM even when the worker computes on the GPU.

## In science and AI more broadly

WebAssembly appeared in the 2010s as a way to run programs written in languages other than JavaScript inside the browser at nearly the speed at which they run as ordinary apps. Before that the browser was not a very fast environment for heavy computation.

Now game engines, graphics and video editors and scientific libraries are ported to WebAssembly. For machine learning it matters because it lets a neural network run right on the user's device, without sending data to a server, which is good for privacy.

A peculiarity: by default it uses the processor, not the graphics card, and in its simple form runs in a single thread, so for heavy models it falls well behind graphics cards.
