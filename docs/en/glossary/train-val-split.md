---
term: 'Train and validation'
short: 'Text used for training and text the model has never seen.'
---

## In plain words

All the text is divided into two parts. The model learns from one, and the other is never shown to it. After training, the hidden part is used to check how well the model copes with what it has not seen.

This tells real understanding of language apart from simple memorising. If the result is excellent on the training part but poor on the hidden one, the model has crammed rather than understood.

## A real-life example

A pupil prepares from a workbook of problems, but the exam has new ones. If he only solved what he had memorised, it shows right away at the exam.

## Technically

Quality is measured on validation, otherwise we could not tell "learned the language" from "memorised the text". We cut tokens into chunks of 100,000 and give every 10th to validation, so every author is present and neighbouring windows do not leak.

## In science and AI more broadly

The idea of checking on data the teacher has not seen appeared long before neural networks, in statistics. If you evaluate a model on the same examples it was tuned on, the result always looks better than it will be in real life. This is called overfitting: the model memorised the examples instead of the patterns.

That is why data is divided into at least two parts: training and validation. Often a third one is added, the test set, which is opened only at the very end to give an honest final score. The validation part is used both to choose settings and to decide when to stop training.

The main trap is called data leakage: if similar or identical texts ended up on both sides, the score is inflated. For large language models this is a sharp problem: texts from benchmarks sometimes land by accident in a corpus gathered from the internet. Another trap is tuning settings again and again against the same validation set, which then stops being honest too.
