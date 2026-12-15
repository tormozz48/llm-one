---
term: 'Temperature'
short: 'Makes next-token choice bolder or more careful.'
---

## In plain words

Temperature is a "boldness" knob for picking the next word. A low temperature makes the model careful: it almost always takes the most probable option, so the text is predictable and may loop. A high temperature makes the choice more random: the text is more varied but easily turns into nonsense.

Technically temperature divides the scores before softmax: a small number amplifies the difference between options, a large one smooths it. Try the slider in the demo below.

## A real-life example

Choosing a restaurant: at a low "temperature" you go to your favourite tried place, at a high one you are ready to roll a die and try something new at the risk of going hungry.

## Technically

softmax(logits / T). At T<1 the distribution is sharper and the model more conservative, at T>1 flatter and more random, T→0 is argmax.

## In science and AI more broadly

The term is borrowed from physics. In statistical mechanics temperature determines how randomly particles behave: at low temperature they almost freeze in the most favourable states, at high temperature they jump chaotically between different ones. The mathematical formula describing this became the basis of the softmax function.

In simulated annealing, a method invented to find good solutions in hard problems, the temperature is also first kept high so that the algorithm explores different options, and then gradually lowered so that it settles on the best one.

In language models temperature is the "boldness" knob: low makes answers predictable and precise, high makes them varied but riskier. A common misconception is that high temperature makes the model smarter or more creative. It merely blurs the choice; no knowledge is added and errors become more frequent. For tasks with one correct answer a low value is usually chosen.
