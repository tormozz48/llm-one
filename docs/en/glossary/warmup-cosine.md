---
term: 'Warmup and cosine decay'
short: 'The learning rate first grows from 0, then falls smoothly along a cosine.'
---

## In plain words

The learning rate does not have to be constant. At the very beginning the model "knows nothing" yet, its numbers are random, and big steps can break it. So the step is first increased smoothly from zero. This is called warmup.

Then, as training goes on, the step is gradually reduced along a smooth curve resembling half a cosine wave. By the end the steps are very small and the model carefully settles into a good place.

## A real-life example

A runner does not start at full speed but warms up and accelerates first, and toward the finish gently slows down to stop smoothly. Training works the same way: a smooth ramp-up and a smooth slow-down.

## Technically

At the start weights are random and Adam estimates are noisy, so a large step is dangerous (200 warmup steps). At the end small steps let the weights settle into a minimum.

## In science and AI more broadly

The idea of changing the learning rate on a schedule came from practice: researchers noticed that a constant step is rarely the best. A gradual decrease at the end helps refine the result, and a gentle ramp-up at the start prevents blow-ups. For transformers it became almost mandatory: without warmup training often diverged right at the beginning.

The shape of the decrease has varied: steps, a linear decline and a smooth cosine curve have all been tried. Cosine became popular because it is smooth, with no sharp kinks, and works well in practice. For large language models the schedule is usually computed for a number of steps known in advance.

Other variants have appeared recently, for example schedules that do not need a known length, which are handy when you may want to continue training. A common misconception is that cosine has some special magic. In reality what matters is the general behaviour of "speed up, then smoothly slow down", and the exact shape of the curve makes a small difference.
