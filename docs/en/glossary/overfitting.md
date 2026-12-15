---
term: 'Overfitting'
short: 'The model memorises the training text instead of the language.'
---

## In plain words

Overfitting is when a model, instead of understanding how language works, simply memorises the particular texts it was trained on. On familiar examples it looks great, but on new ones it is lost.

To notice this, some texts are set aside and never shown to the model during training. If the results on them are clearly worse than on the training texts, the model has started cramming.

## A real-life example

A pupil memorised the answers to every problem in the textbook without understanding how to solve them. On a familiar test they will score top marks, but as soon as a problem is changed slightly, they are stuck.

## Technically

Sign: train loss is noticeably lower than val loss. Small models on a large corpus hardly show it.

## In science and AI more broadly

Overfitting has been known in statistics for a very long time: if a model is too flexible, it can adapt not only to the real pattern but also to random noise in the data. A classic example is a curve that passes exactly through all points on a chart but makes wild zigzags between them. On the training data the error is zero, on new points it is huge.

That is why in machine learning a model is normally checked on data it has not seen. Many remedies against overfitting have been invented: more data, a simpler model, penalties for large weights, randomly switching off some neurons, stopping training early.

Large language models present an unusual picture. They train on such huge texts that they usually see each fragment only once and never get to memorising. But if the data is small or repeated many times, overfitting comes back. A common misconception is that it means "the model is dumb". In fact it may be learned very well, just on the wrong thing.
