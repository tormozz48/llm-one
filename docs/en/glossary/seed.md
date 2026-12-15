---
term: 'Seed'
short: 'A number that makes randomness reproducible.'
---

## In plain words

Training has many random ingredients: which numbers the model starts with, in what order it is shown texts, which words are chosen during generation. A computer's "randomness" is actually computed by a formula that starts from some number. That number is called the seed.

If you set the same number, you get the same "randomness". Thanks to this an experiment can be repeated and compared fairly.

## A real-life example

It is like the deal number in a computer solitaire game: enter the same number and the cards fall exactly the same way. You can play a hundred times and see the same layout each time, even though it all looks like random shuffling.

## Technically

The same seed gives the same batches and the same texts, so experiments are comparable. But each variant was trained once with one seed and differences around 0.01 are close to noise.

## In science and AI more broadly

Computers are not random by nature: the "random" numbers in programs come from deterministic formulas that only look random. Such generators appeared back in the middle of the twentieth century, and the starting number they begin with is called the seed. The same seed always leads to the same sequence of numbers.

This property is valuable for science: any experiment can be repeated and checked. In games with procedurally generated worlds, the seed decides which world you get, and you can share it with a friend. In cryptography, by contrast, the seed must be truly unpredictable, otherwise all the secrets can be guessed.

In machine learning randomness is everywhere: initial parameter values, the order of examples, the choice of the next word. A well-known effect is that the same model gives slightly different results with different seeds. So serious comparisons use several seeds, and small differences in a single run are easy to mistake for a discovery when it is just luck.
