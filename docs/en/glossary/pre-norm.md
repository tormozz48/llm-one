---
term: 'Pre-norm'
short: 'Normalisation before attention and the MLP, inside the residual branch.'
---

## In plain words

A transformer has a main 'highway' that carries a word's numbers and side 'branches' (attention and thinking-over). Pre-norm means we tidy up the numbers only at the entrance to a side branch and leave the highway alone.

Thanks to that, the original information travels through the whole network undistorted, and the branches merely add to it. This layout makes training a deep model calmer.

## A real-life example

It is like a factory: raw material travels on the main conveyor, and a copy is sent to each workshop, tidied up first. The finished part is then simply put back onto the conveyor.

## Technically

GPT-2 and every modern model do this; the post-norm of the original 2017 transformer trains worse at large depth. One more norm sits after the last block.

## In science and AI more broadly

The question of where to put normalisation turned out to be surprisingly important. In the original 2017 transformer, normalisation was applied after each sublayer (post-norm). Such models trained well but needed careful tuning, especially when deep: at the start of training the learning rate had to be raised slowly.

Later researchers showed that if normalisation is placed before the sublayer, inside the branch, the signal travels along the main path untouched, and gradients (hints about how to change the numbers) reach the early layers more reliably. Training becomes more stable and deeper networks can be built. Most modern large language models use this variant.

There is a price: by some accounts the final quality can be slightly worse than that of a well-tuned post-norm model. So the choice is a compromise between robustness and fine-tuning, not a 'right' and a 'wrong' variant.
