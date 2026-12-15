---
term: 'GPU utilisation (FLOPS)'
short: 'The share of peak compute that training actually uses.'
---

## In plain words

A graphics card has a speed "ceiling": how many calculations it can in theory perform per second. Utilisation shows what share of this ceiling we actually use. If it is low, a powerful device spends most of its time idle.

The causes vary: data does not load fast enough, the calculations are too small, part of the work goes one step at a time. That is why utilisation is the first figure people check when they want to speed up training.

## A real-life example

Imagine a factory where a machine can make a hundred parts an hour, but workers bring the blanks so slowly that only thirty come out. The machine is good, yet only a third of it is used.

## Technically

A step costs about 6 × parameters × tokens operations: ~67 billion per step, over 0.207 s that is ~325 GFLOPS against an M1 peak of ~2.6 TFLOPS, i.e. ~12%. The rest goes to kernel launches without operation fusion.

## In science and AI more broadly

Graphics cards were invented for games: drawing an image requires performing the same simple actions on millions of points at once. Later it turned out that exactly the same kind of work, multiplying large tables of numbers, lies at the heart of neural networks, and graphics cards became the main tool of AI.

The peak power quoted by the manufacturer is measured in FLOPS, that is, operations on fractional numbers per second. But reaching it in a real task is almost impossible: part of the time goes on waiting for data from memory, on transfers between devices and on boring small operations.

That is why engineers look at the share of power used. Even very well tuned training of large models often uses only about half of the peak, and for small models and simple implementations the share can be quite modest. This is normal, but it shows where there is still room to improve.
