---
term: 'Context extension'
short: 'A short fine-tuning on longer windows at the end of training.'
---

## In plain words

Context is the amount of text a model keeps in view while answering. The longer it is, the more the model can take into account, but the more expensive training becomes. Training on long texts from the very start is wasteful.

So the model first learns on short snippets, and only at the very end is it briefly shown long ones. It quickly gets used to seeing more text at once, and the cost stays small.

## A real-life example

It is like learning to run short distances and then, a couple of weeks before a race, starting to try longer runs: the base is already there, you only need to get used to the bigger distance.

## Technically

The main training runs on a short context (cheap), then a few hundred steps on a long one. RoPE lets the same weights take longer windows. This is how LLaMA 2 and Code Llama were made.

## In science and AI more broadly

Context length, the amount of text a model can see at once, was long the main limit of language models. Early models read only a few hundred words, and the cost of attention grows very quickly with length, so training on long texts from the start is expensive. Researchers therefore began training models mostly on short windows, and then briefly fine-tuning on long ones at the end. That is much cheaper.

The idea has spread widely: many modern models gain their long window in a separate final stage. Often the way word positions are encoded is also adjusted, so the model does not get lost at lengths it has never seen.

A misconception is that a long context means perfect memory. In practice models can use information from the middle of a long text less well, and quality depends not only on the nominal window size but also on how the model was trained on such texts.
