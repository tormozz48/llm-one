---
term: 'Prefill and incremental step'
short: 'First the prompt is processed whole, then one token at a time.'
---

## In plain words

Generation goes in two stages. First the model "reads" the whole prompt once and remembers the result (this is prefill). Then it adds one token at a time and for each new one computes only the new part, taking everything already read from memory.

Thanks to this a long prompt costs once rather than at every new word. This memory is called the KV cache.

## A real-life example

You read a long letter once and then answer questions about it without rereading it from the start at every question.

## Technically

Prefill fills the KV cache with the prompt; after that each token computes q, k, v only for itself. The new token sits at the cache length, hence the offset for RoPE and the mask.

## In science and AI more broadly

The idea of splitting the work into two phases came from the practice of serving large models. When you send a long request, the model can process all its words at once: every word is already known and there is nothing to wait for. This part loads the graphics card well, because there is a lot of computation and it is parallel.

Then the second phase begins, when the answer is generated word by word, and each step is limited not by computation but by the speed of reading memory. So the two phases behave completely differently, and engineers building model-serving systems optimise them separately, sometimes even on different machines.

This is useful for an ordinary user to know too. It is why a long request can noticeably delay the first word of the reply, after which the text flows quickly. A common misconception is that response time depends only on the length of the answer. In fact the delay before the first word also depends on the length of everything you sent.
