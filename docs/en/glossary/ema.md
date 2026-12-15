---
term: 'Weight EMA'
short: 'A moving average of the model weights during training.'
---

## In plain words

During training the model's numbers constantly jitter a little: each step is based on a small portion of data and is a bit noisy. Because of this the latest version can be slightly worse than the average over the last steps.

EMA keeps a second copy of the model that moves a tiny bit toward the current one at every step. Old versions are forgotten gradually and recent ones count more. The result is a smoothed model that is often more reliable.

## A real-life example

It is like the average temperature over recent days: one hot afternoon does not distort the picture, because yesterday and the day before are counted too, just with less weight.

## Technically

average = decay·average + (1−decay)·weights, decay 0.999: the average remembers ~1000 last steps. While the LR is large EMA gains ~0.03 per character; by the end of the cosine schedule the gain nearly vanishes.

## In science and AI more broadly

The exponential moving average is an old and very simple trick from statistics and signal processing. It is used in finance to smooth prices, in measuring instruments to clean up noisy readings, and in control systems. The idea is to mix each new value into the running average with a small weight, so older values gradually, exponentially, lose their influence. You do not need to store the whole history, just one number.

In machine learning the trick was applied to the model's weights themselves: instead of taking the latest version, you keep a separate averaged copy. Such averaged weights often work slightly better and more steadily, because the random twitching of the last steps is smoothed out. The technique is known in training image models and in other areas as well.

A misconception is that EMA speeds up training. It usually does not make training faster; it only makes the final model more stable.
