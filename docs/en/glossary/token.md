---
term: 'Token'
short: 'The unit the model works with: a character, a subword or a word.'
---

## In plain words

A token is a "brick" of text for the model. It can be a single letter, a part of a word or a whole word, depending on how we cut the text. Every token has a number, and it is the numbers, not the letters, that the model reads and produces.

In the first stages our token is one letter. Later we learned to glue frequent word pieces and one token became equal to three letters on average.

## A real-life example

A LEGO set: from pieces of different sizes any model can be built. Tokens are the pieces and the text is the construction built from them.

## Technically

A neural network only understands numbers, so text is cut into tokens and every token gets an integer id. The model reads and produces sequences of tokens. In the first stages a token is a single character.

## In science and AI more broadly

In computer science the word token has long meant the smallest meaningful unit that a text is broken into. When a compiler reads a program it first cuts it into tokens: keywords, names, symbols. In linguistics the word names a single occurrence of a word in a text. Language models took this idea and made it the foundation of everything.

The main reason is simple: a neural network works with numbers, not letters. So we need an agreement on what pieces to cut text into. If tokens are too small (letters), sequences become long. If they are too large (whole words), the vocabulary balloons and the model is lost on rare words. Subword tokens are a compromise that almost all large models use today.

A common misconception is that a token equals a word. In languages with rich endings, such as Russian, one word often takes several tokens. That is why many services count prices and limits in tokens rather than words. And tokens are not only for text: for image and audio models the word is used for patches of a picture or fragments of sound.
