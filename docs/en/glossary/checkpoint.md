---
term: 'Checkpoint'
short: 'Saved weights and optimiser state.'
---

## In plain words

Training a big model can take hours or days. If the computer shuts down or the program crashes, without saves you would have to start over. A checkpoint is a snapshot: all the model's numbers plus the auxiliary data needed to continue.

Checkpoints are made periodically, say every few minutes. You can use them to resume training from the same place, compare the model at different stages, or pick the best version if it got worse later.

## A real-life example

It is like saving a video game before a hard level: if it goes wrong you do not restart the whole game, you go back to the last save point.

## Technically

Saved at every evaluation; the best by val loss is copied separately. Adam state is saved too, so --resume continues exactly as if training had not been interrupted.

## In science and AI more broadly

Saving intermediate state is an old practice in computing. Scientific calculations on supercomputers could run for days or weeks, and a hardware failure in the middle meant losing everything. So programs learned to periodically write their state to disk, in order to resume from the last point instead of from scratch. The same ideas are familiar to everyone from the autosave of a text editor or the save points in video games.

In neural network training, checkpoints serve several purposes at once. First, protection against crashes in long runs. Second, the ability to return to the best moment if quality got worse afterwards. Third, sharing finished models: when researchers publish a model's weights, they are in essence publishing a checkpoint.

A misconception is that a checkpoint holds only the final model. To continue training you also need to save the optimiser's state, otherwise the continuation is not as smooth.
