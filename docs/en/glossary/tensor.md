---
term: 'Tensor'
short: 'A multidimensional array of numbers that tfjs works with.'
---

## In plain words

A tensor is simply a table of numbers of any shape: a list (one row of numbers), an ordinary table (rows and columns) or a "stack of tables". Computer models do not work with letters and words, they work with such tables of numbers.

The key convenience: one command can process the whole table at once, and a graphics card runs it on thousands of cores simultaneously. This is why libraries like tfjs are a thousand times faster than recomputing each number separately.

## A real-life example

A class gradebook: rows are pupils, columns are subjects. If the teacher wants to add a point for everyone, they do not edit every cell by hand but give one command: "add 1 to the whole table".

## Technically

One tensor operation (for example matMul) replaces thousands of scalar nodes of our autograd and runs optimised code, which makes tfjs about a thousand times faster than the scalar version.

## In science and AI more broadly

The word "tensor" comes from mathematics and physics. In the nineteenth and early twentieth centuries tensors were used to describe, for example, stresses inside a material and the curvature of space-time in relativity. There a tensor has a strict definition tied to how it changes when the coordinate system changes.

In programming the word came to mean something simpler: a multi-dimensional array of numbers. A single number is a zero-dimensional tensor, a list is one-dimensional, a table is two-dimensional, and a stack of tables, such as a colour picture with three channels, is three-dimensional. Neural network libraries like PyTorch and TensorFlow are named after this concept.

Why tensors? Because uniform arrays can be processed whole at once on a graphics card, which is built for massive identical computations. A common misconception is that tensors in neural networks require advanced mathematics. In practice it is enough to think of them as boxes of numbers and keep track of their shapes, and most bugs are exactly shape mismatches.
