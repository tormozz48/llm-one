---
term: 'Chinchilla rule'
short: 'About 20 training tokens per model parameter.'
---

## In plain words

The Chinchilla rule answers the question: how much text should you show a model so that it does not stay half-educated, but you also do not waste time? A token is a small piece of text, roughly a syllable or a short word. The rule says that for every "tuning knob" number inside the model it is useful to show about twenty such pieces.

If there is too little text, the model starts to simply memorise it. If there is a huge amount of text and the model is tiny, it cannot absorb it all. The rule helps you find a sensible middle.

## A real-life example

It is like teaching a student: one single textbook for a whole year is too little, and cramming a whole library into one week is useless. There is a sensible amount of reading per student, and the rule gives you a hint of it.

## Technically

A 20M-parameter model needs ~400M tokens. With less data the model is undertrained (or memorises the text over several passes).

## In science and AI more broadly

The name comes from a 2022 paper in which researchers trained many language models of different sizes and compared them. They found that many large models of the time were "underfed": they were made huge but shown relatively little text. The model called Chinchilla was noticeably smaller than its rivals, yet it saw more data and performed just as well or better.

Since then, people in the field look not only at model size but at the balance between size and amount of data for a fixed compute budget. The rule of "about 20 tokens per parameter" is a rough guideline, not a law of nature.

A common misconception is that you must stop training once you hit that ratio. In practice, many modern models are deliberately trained on far more data than that, because a small model is cheaper to run for every user afterwards.
