---
term: 'Embedding'
short: 'A learned vector for a token (or a position).'
---

## In plain words

A model does not understand words, it needs numbers. An embedding is a way to give each word (more exactly, token) an "address" made of several numbers so that words with similar meaning get nearby addresses.

The model finds these addresses itself during training, nobody sets them by hand. From reading texts it notices that "князь" and "граф" appear in similar places and puts them next to each other.

## A real-life example

Coordinates on a city map: cafés in neighbouring buildings have close coordinates while the airport is far away. By coordinates you can guess whether places are "similar" without knowing their names.

## Technically

A table of rows: an id selects a row. A position embedding is added to the character embedding because attention alone does not know order. Later it is replaced by RoPE.

## In science and AI more broadly

The thought that a word's meaning can be described by its neighbours was put forward by linguists in the middle of the twentieth century: "you shall know a word by the company it keeps". For a long time it remained a theory, until in the 2010s the word2vec method showed that a neural network, learning to predict neighbouring words, arranges words in space by itself so that words with similar meanings end up close together.

Since then embeddings have gone far beyond words: they are built for images, songs, products, users, pieces of program code and even proteins. They underlie search by meaning, recommendation systems and similar-image search.

A common misconception is that each coordinate of the vector means something, such as "fluffiness" or "size". Usually individual numbers are not interpretable; only the relative positions of points matter. Another misconception is that an embedding is built once and then fixed. In reality it is trained together with the model and adapts to the task.
