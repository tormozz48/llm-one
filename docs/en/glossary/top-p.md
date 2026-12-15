---
term: 'top-p (nucleus sampling)'
short: 'Takes the most likely tokens until their sum reaches p.'
---

## In plain words

Top-p takes the most probable words one by one until their total probability reaches p (say 95%) and discards the rest. Where the model is sure, one or two words remain. Where it hesitates, dozens remain.

That is why top-p is smarter than top-k: the size of the choice adapts to the situation. Together with a temperature of 0.8 it is the standard setting of most chatbots.

## A real-life example

You gather company for an evening and invite your closest friends in order until together they cover, say, 95% of your "reliable" plans. The list is automatically shorter or longer depending on the evening.

## Technically

Unlike top-k the size of the set is chosen at every step: 1 token where the model is sure, hundreds where it hesitates. Our defaults are temperature 0.8 and p 0.95.

## In science and AI more broadly

The method was proposed to fix the shortcoming of choosing from a fixed number of options. The idea: instead of taking a preset number of words, take as many of the most probable ones as needed for their total probability to reach a chosen threshold, say ninety percent. It is called nucleus sampling because it keeps the "nucleus" of the distribution.

When the model is confident, the nucleus holds one or two words and the answer is precise. When it is unsure and there are many options, the nucleus widens automatically and the text becomes more varied. In other words, the method adapts to the situation at every step.

Research on text generation that described this approach showed that plain sampling and always picking the most probable word both produce unnatural text: the first can be incoherent, the second dull and repetitive. The sweet spot lies in between. A common misconception is that top-p and temperature are the same thing. Temperature changes the shape of the distribution, while top-p cuts off its tail; they are usually tuned together.
