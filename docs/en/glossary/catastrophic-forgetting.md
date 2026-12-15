---
term: 'Catastrophic forgetting'
short: 'The model quickly forgets what it is no longer trained on.'
---

## In plain words

A model keeps everything it can do in one shared set of numbers. When you keep training it on new data, those numbers shift to fit the new task. If the old data is no longer part of training, nothing stops the old knowledge from being wiped out.

So a model that was trained for a long time on one kind of material and then switched to another may handle the new material well and suddenly lose what it knew before. It does not forget gradually but fairly quickly.

## A real-life example

Imagine a school blackboard where you write new notes on top of the old ones without erasing. After a few lines the earlier notes can no longer be read.

## Technically

After fine-tuning on literature the loss on Wikipedia rose from 1.29 to 1.48. The larger the LR, the stronger the forgetting. Remedies: a small LR or a mix of the general corpus. A larger model forgets less.

## In science and AI more broadly

This problem was noticed in early neural network research, when networks were taught tasks one after another. After learning a new task, a network could lose almost all of its ability to do the previous one. People do not behave like that: learning French does not erase Russian within a week. So the effect was named catastrophic forgetting, and it became a central topic in the field of continual learning.

The cause is that all knowledge is stored in the same numbers. When the optimiser adjusts them for new data, it does not know which numbers matter for old tasks and overwrites them. Researchers came up with several remedies: mixing old data back in, slowing down changes to important numbers, and adding small separate modules instead of editing the whole model.

A misconception is that forgetting is a malfunction. In fact it is a natural consequence of the model having limited memory and no built-in way to protect what it learned earlier.
