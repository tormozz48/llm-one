---
term: 'Prompt'
short: 'The beginning of a text that the model continues.'
---

## In plain words

A prompt is the beginning of a text that you give the model so that it continues it. The model does not "answer" in a human sense: it adds text the way it might look further on. That is why the style depends on the prompt: "Князь Андрей" leads to nineteenth-century prose, "Москва — столица" to an encyclopedia.

Small details matter too. If the prompt ends with a space the model may produce a strange text with double spaces: this comes from how tokenisation works and is a well-known trap.

## A real-life example

The beginning of a story you tell a friend: "One winter…". The continuation depends on how you started.

## Technically

The prompt sets the style: "Князь Андрей" leads to prose, "Москва — столица" to an encyclopedia. A trailing space in a prompt is a well-known BPE trap.

## In science and AI more broadly

The English word "prompt" means a cue or a nudge. It came from the world of computers, where a prompt is the symbol inviting the user to type a command. In language models the prompt became the main way to steer behaviour: you write the beginning of a text and the model continues it.

Researchers found that large models can be set up for a task without changing their numbers at all, simply by phrasing the request well and giving a few examples. This was called in-context learning. A whole practice of writing requests emerged, sometimes called prompt engineering.

Common misconceptions are that there are "magic words" that always work, and that the model remembers your past conversations. Usually it sees only what lies in the current request. A good prompt resembles a good assignment to a colleague: a clear goal, the necessary context, an example of the desired result and a clear answer format.
