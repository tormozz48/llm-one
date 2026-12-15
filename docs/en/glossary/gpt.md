---
term: 'GPT (decoder-only)'
short: 'A transformer that predicts the next token from the previous ones.'
---

## In plain words

GPT is a type of neural network that can do one thing: predict what comes next from the beginning of a text. It "completes" a text one word (or word piece) after another. Large chatbots work the same way, and our small model is built the same way, only of very modest size.

Inside a GPT is a stack of identical blocks where every word "looks" at the previous ones (this is the attention mechanism) and thinks over what it saw. The term "decoder-only" means the model has no separate part for reading, it only continues the text.

## A real-life example

A friend who finishes your sentence: you say "Let's go to the…" and they offer "cinema". The model does the same thing, just many times in a row.

## Technically

Only self-attention with a causal mask, with no separate encoder. Our model is built like GPT-2 (2019) and then modernised to the Llama style.

## In science and AI more broadly

GPT stands for "generative pre-trained transformer". The transformer architecture appeared in 2017 in a paper about the attention mechanism, and the GPT idea was to first spend a long time pre-training such a network simply to predict the next word on huge amounts of text, and then reuse it for all kinds of tasks.

An unexpected finding was that as model size and data grow, new abilities appear: translation, question answering, code writing, even though nobody explicitly taught them. Researchers described this with scaling laws: quality grows predictably with size.

Today the word GPT has become almost a household name, but it is really just one family within a large class of transformer language models, and other companies and open projects build similar designs. A common misconception is that such a model "understands" like a human or looks answers up in a database. In fact each time it extends the text step by step, relying on patterns learned during training.
