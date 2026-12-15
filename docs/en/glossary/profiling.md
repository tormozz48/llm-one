---
term: 'Profiling'
short: 'Measuring where time goes before speeding anything up.'
---

## In plain words

Profiling is timing: finding out which steps the work consists of and how many seconds each takes. Suppose training a model seems slow. We split one step into stages and look at how long each takes.

It often turns out that what is slow is not what we expected. Then we should speed up exactly that place and not everything at random.

## A real-life example

You are late for work every day and decide to buy a scooter. But if you time the journey minute by minute, you find that you spend fifteen minutes standing at a traffic light and waiting for the lift. A scooter will not help, but leaving earlier will.

## Technically

Guesses about slow spots are often wrong. Our hidden time sink was loss evaluation (6.5 minutes out of 20), while weight transfer, which we suspected, took only 2%.

## In science and AI more broadly

Profiling is a long-standing engineering practice. As early as the middle of the twentieth century programmers noticed that usually most of a program's time is spent in a small percentage of its code. A well-known thought among developers says that premature optimisation is the root of many problems: measure first, improve afterwards.

People are bad at guessing where exactly things are slow. Intuition points at the most complicated place, while in reality the slowdown may be reading a file, needless copying of data or waiting.

In working with neural networks profiling is especially important: by speeding up the wrong part, you can get a minimal gain for a lot of effort. Profilers show where each fraction of a second went and turn arguments into numbers.
