---
term: 'Context length'
short: 'The maximum number of tokens the model sees at once.'
---

## In plain words

Context length is how much text the model can keep in front of its eyes at the same time. Everything inside this window is taken into account when it picks the next token. Everything outside simply does not exist for it.

That is why during training the model is shown pieces of text of exactly this length. The longer the window, the further back the model can look to work out who and what is being talked about, but the more computation it needs.

## A real-life example

Imagine reading a book through a hole in a piece of cardboard that shows only one page. You understand everything on the page but can no longer recall the hero's name from three chapters ago. A bigger hole shows more, but is harder to hold.

## Technically

GPT-2 has 1024, modern models have hundreds of thousands. We start with 64, later 128 and 256. The cost of attention grows quadratically with this length.

## In science and AI more broadly

Any system that reads sequences has a limit on input length. Early recurrent networks could in theory read text of any length, but in practice they forgot the beginning. The transformer architecture, which appeared in 2017, looks at the whole stretch at once, but it has a hard limit: a window of fixed length.

Why not simply make the window enormous? Because attention compares every token with every other one, so the cost grows roughly as the square of the length. Double the window and the computation becomes four times larger. That is why researchers invent tricks: cheaper forms of attention, special ways to encode position, training on short texts and then stretching the window.

A common misconception is that a model with a long window has a good memory. The window is what the model sees right now, not what it remembers between conversations. And even inside a big window, models sometimes use information from the middle worse than from the edges.
