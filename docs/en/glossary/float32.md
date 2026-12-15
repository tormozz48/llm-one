---
term: 'float32, int8, int4'
short: 'Number formats: 32 bits, 8 bits and 4 bits.'
---

## In plain words

A computer stores numbers as a series of zeros and ones called bits. float32 is a fractional number written in 32 bits: it is very precise. int8 is a whole number in 8 bits, and int4 is a whole number in 4 bits. They take four and eight times less space, but can express only a small set of values.

The fewer the bits, the easier it is for the model to fit into memory and the faster it runs, but the coarser the rounding.

## A real-life example

Imagine a ruler. Float32 is a ruler with divisions in fractions of a millimetre. Int4 is a ruler with only sixteen divisions: you can measure quickly, but roughly.

## Technically

A weight in float32 takes 4 bytes, in int8 one, in int4 half a byte (5.1 bits per weight with groups). tfjs multiplies only float32, so weights are unpacked on load and speed does not improve.

## In science and AI more broadly

The way of storing fractional numbers in a computer with a "floating point" (like scientific notation, 1.5 times ten to the power of three) was established in standards from the 1980s. The number 32 says how many bits of memory one value takes. The more bits, the more precise the number and the wider the range.

In science and ordinary programs people got used to precision like float32 or even 64 bits. But neural networks turned out to be tolerant of imprecision: small roundings hardly affect the answer. That is why half-precision formats appeared, and for finished models whole numbers of 8 or even 4 bits are used.

The main trade-off: fewer bits means less memory and faster work, but a higher risk of losing quality. That is why training is often done in a more precise format and the model is compressed for running.
