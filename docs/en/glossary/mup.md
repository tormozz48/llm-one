---
term: 'μP (LR width heuristic)'
short: 'The LR of hidden matrices is inversely proportional to network width.'
---

## In plain words

When we make a model wider, that is, add more numbers at each level, the ideal size of learning steps changes too. Searching for the step again at every size is slow and costly.

So a simple rule was devised: the wider the network, the smaller the step, following a particular formula. It is not an exact law but a sensible estimate to start from.

## A real-life example

If you scale a soup recipe from one pot up to a huge cauldron, you do not simply multiply the salt and spices by the same factor; you estimate by taste and experience. The scaling rule is a similar estimate, but for the learning step.

## Technically

Going from width 192 to 384 we took LR 4e-3 · 192/384 = 2e-3. We did not tune the LR for the large model separately, so the optimum may differ.

## In science and AI more broadly

Researchers noticed an annoying thing: when a neural network is made wider, the best training settings for it change, and they have to be searched for again at every size. For expensive experiments this is a real problem. The idea of scaling-aware parametrisation (in the literature it is called μP, "mu-P") is to choose rules so that the optimal settings hardly depend on width.

Then you can tune them on a tiny model and carry them over to a huge one. This approach was discussed in work on neural network theory, and later people started trying it when training large language models, to save costly trial runs.

It is important to remember that this is a heuristic backed by theory that is exact only under ideal conditions. In practice, transferring settings does not always work equally well and depends on the architecture and implementation details. So it is often used as a good starting point rather than a guarantee.
