---
term: 'Loss per character'
short: 'The fair measure for comparing models with different tokenizers.'
---

## In plain words

Loss is a number showing how wrong the model is on a single token. But tokens come in different lengths: sometimes a whole word, sometimes a couple of letters. So errors per token cannot be compared between different models.

Loss per character is the total error divided by the number of letters in the text. This gives "error per letter", which is measured the same way for any model.

## A real-life example

One runner measures distance in steps, another in metres. You cannot tell who ran further by counting steps. Everything has to be converted to metres, and loss per character is that "metre".

## Technically

loss per token / characters per token. Predicting a 3-letter piece is harder than one letter, so loss per token is not comparable.

## In science and AI more broadly

The problem of comparing models that use different "units" is familiar outside AI too. You cannot compare two cars if one reports fuel use in litres per hundred kilometres and the other in miles per gallon until you convert both to a common measure.

Language models read text not letter by letter but in tokens, and different tokenisers cut text into a different number of pieces. A token in one system may be a whole word, in another a syllable. So "error per token" for two models is not comparable: for the one with longer tokens it is naturally higher, because predicting a long piece is harder.

To compare fairly, researchers convert the error to per character or per byte, and papers often report "bits per byte". It is a common measure that does not depend on how exactly the text was sliced.
