---
term: 'Worker thread'
short: 'A separate Node.js thread with its own tfjs and its own model copy.'
---

## In plain words

Normally a Node.js program does everything one step after another in a single thread, that is, it uses only one processor core. A worker thread is an additional "executor" inside the same program. It works in parallel with the main one and carries out its own part of the task.

Each such executor is independent: it has its own memory and its own copy of everything it needs. So on a computer with several cores, several chunks of work can be calculated at once.

## A real-life example

Imagine a kitchen where only one cook works. Worker threads are a few more cooks with their own boards and knives. They do not get in each other's way, but ingredients have to be handed out to each one separately.

## Technically

Threads do not share objects, so the model is described by plain data (ModelSpec) and weights and gradients travel as Float32Array without copying (transfer list).

## In science and AI more broadly

The idea of doing several things "at once" inside one program arose in the era of multitasking operating systems. A thread is a separate sequence of actions inside a program. When a computer has several processor cores, threads can really run in parallel.

In the JavaScript world the main code ran in a single thread for a long time, so as not to complicate programmers' lives. Worker threads were added later: each has its own memory and its own copy of the data, and they communicate by messages. This is safer, but it means data has to be copied or specially shared.

A similar scheme is found everywhere: browsers run tabs in separate processes, web servers handle many requests simultaneously. The main difficulty is making sure threads do not get in each other's way or sit idle waiting.
