---
term: 'Cross-entropy (loss)'
short: 'Minus the log of the probability the model gave the correct token.'
---

## In plain words

When a model guesses the next word, it does not give just one word. It hands out "chances" to all possible options. Cross-entropy looks at only one question: how much chance did the model give to the word that actually came next? If a lot, the penalty is small. If almost zero, the penalty is huge.

This gives an honest score: you cannot win by confidently saying anything at all. The model has to be both careful and accurate.

## A real-life example

Imagine a weather forecaster who every evening says "90% chance of rain tomorrow". If it rains, there is hardly anything to blame. If the day was sunny, that is a serious mistake. Cross-entropy "scolds" for confident misses in exactly this way.

## Technically

Confident and right gives loss 0, guessing at random gives ln V (5.08 for 161 tokens). This is the reference point: if the starting loss is much larger, initialisation is broken. Everything we improve later is this number.

## In science and AI more broadly

Entropy as a measure of uncertainty comes from information theory, developed in the middle of the twentieth century by Claude Shannon while he was thinking about sending messages over communication lines. The idea is simple: the less predictable a message is, the more information it carries. Cross-entropy compares two distributions: the real one and the one the model assumes.

The same formula is used far beyond language models: in image recognition, medical diagnosis from scans, spam filters. Wherever a model has to pick one option and report how confident it is, cross-entropy punishes a confident mistake harder than a cautious one.

It is worth remembering that its units depend on the base of the logarithm (bits or "nats"), and its values cannot be compared directly between models with different vocabularies.
