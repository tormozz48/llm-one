---
term: 'Perplexity'
short: 'e to the power of the loss: "how many options the model picks from".'
---

## In plain words

Perplexity is the same model error, just retold in friendlier words. It answers the question: "Among how many equally likely options is the model, on average, hesitating when it picks the next word?"

If perplexity is 1, the model is always completely sure and right. If it is 1000, the model is on average like someone pointing a finger at random among a thousand options. The smaller the number, the more confident and accurate the model.

## A real-life example

You play "guess the word" with a hint in the form of a list. If the list has two words, guessing is easy. If it has a thousand, it is almost impossible. Perplexity is the length of the list that the model is effectively left with, on average.

## Technically

At loss 2.6 perplexity is about 13.5: the model hesitates between 13 characters instead of 161.

## In science and AI more broadly

The term comes from information theory and speech recognition research of the 1970s and 1980s, where it was used to compare language models that guess the next word. The intuition is nice: if a model has perplexity 10, it is as uncertain as someone choosing at random among ten equally likely options.

For decades it was the standard headline number for language models, and papers on translation and speech recognition still mention it. It converts the abstract "average error" (cross-entropy) into something a person can picture: an effective number of choices.

Misconceptions: a lower perplexity does not automatically mean a model is more useful or truthful, and perplexities of two models are comparable only if they split text the same way and are measured on the same data.
