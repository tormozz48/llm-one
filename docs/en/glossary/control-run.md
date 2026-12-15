---
term: 'Control run'
short: 'The same experiment without the change under test.'
---

## In plain words

A control run is a repeat of an experiment in which we deliberately change nothing. Say you want to check whether a new idea makes the model better. You train the model with the idea and without it, and compare. The version without the idea is the control.

It is needed to tell a real improvement from plain luck. Training a model is always a bit random, and two identical runs can give slightly different results.

## A real-life example

You try a new fertiliser on a bed of tomatoes. To know whether it worked, you need an identical bed next to it without the fertiliser. Without it you cannot tell whether the fertiliser did the job or the summer was simply warm.

## Technically

Fine-tuning on literature gives 0.109, but the same steps on the whole corpus give 0.025: the real effect is 0.084. Without a control, part of the gain from "simply trained longer" is easily taken for the effect of the idea.

## In science and AI more broadly

The idea of a control group comes from medicine and biology: to find out whether a drug helps, one group gets it, another does not, and the two are compared. Without a comparison it is easy to mistake plain chance or an outside factor for a real effect.

Machine learning works the same way, only it is trickier: the outcome of training depends on a random starting setup, the order of examples and many small details. That is why researchers repeat experiments, change the random seed (the starting number for randomness) and look at how widely the results scatter. If an improvement is smaller than that scatter, it proves nothing.

A typical mistake is to compare a new run against a remembered old result or a number from a different configuration. A fair comparison needs the control run and the new run to differ in exactly one thing.
