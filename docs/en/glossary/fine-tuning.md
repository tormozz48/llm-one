---
term: 'Fine-tuning'
short: 'A second stage: continue training on a small target corpus with a small LR.'
---

## In plain words

First the model is trained for a long time on large, varied text and learns language in general. That is the expensive stage. Fine-tuning is a second, shorter stage: the model is shown a small set of examples that matter for your purpose, and its numbers are carefully adjusted.

The learning rate is kept small so that what has already been learned is not destroyed. The model keeps its general knowledge of language but becomes better suited to your task.

## A real-life example

It is like a doctor who has finished medical school and then does a residency in cardiology. The general knowledge is already there, and they only need to go deeper into a narrow field.

## Technically

The general corpus gives knowledge of the language, the second stage shifts the model to the target style. All LLMs do this. A control run with the same steps on the general corpus is a must: part of the gain comes simply from longer training.

## In science and AI more broadly

The idea of reusing an already trained model for a new task appeared back in the era of convolutional networks for images: a network that had learned to tell thousands of objects apart turned out to be a good starting point for narrow tasks, such as medical scans where data is scarce. This is called transfer learning. In language models the idea became central: first pretrain a model for a long time on a huge amount of text, then fine-tune it on a small set for a specific goal.

Today fine-tuning is used to teach a model to answer as a dialogue, follow instructions, write in a particular style, or work in a narrow field such as law. There are also lightweight variants where only a small add-on to the model is changed instead of all the numbers.

Misconceptions: that fine-tuning adds knowledge as reliably as pretraining does, and that it is free. New facts are absorbed poorly, and too much fine-tuning can cause the model to forget earlier skills.
