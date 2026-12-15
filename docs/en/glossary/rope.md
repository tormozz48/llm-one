---
term: 'RoPE'
short: 'Position rotates the query and key vectors instead of being added to the token.'
---

## In plain words

A model must know where in the sentence a word stands, otherwise word order means nothing to it. The usual way is to attach a 'seat number' to each word. RoPE is cleverer: it slightly rotates the word's numbers, and the further along the word stands, the bigger the rotation.

When two words are compared, their rotations in effect subtract, and only the difference remains, that is, the distance between the words. The model easily grasps whether a word is nearby or far away.

## A real-life example

Think of clock hands: if one person looks at a clock showing three and another at a clock showing five, you can tell the two-hour difference without knowing what the actual time is.

## Technically

Coordinate pairs are rotated by the angle m·θ and only the difference of positions enters the dot product. Attention becomes relative and no learned position table is needed. Used in Llama, Mistral and Qwen.

## In science and AI more broadly

Attention models by themselves do not know word order: to them 'the dog bit the man' and 'the man bit the dog' look the same. That is why position information is put into transformers. First sinusoidal patterns added to the input were used, then learned position vectors, then various ways of accounting for the distance between words.

The idea of rotations builds on old mathematics: rotating a vector by an angle is well described in geometry, and the angle between two rotated vectors depends only on the difference of the rotations. So the similarity score between a query and a key depends on the relative distance between the words, which is very natural for language.

Today such rotations are used in many modern language models. One practical advantage is the possibility of stretching a model to longer texts than it saw in training, although this is not free and needs extra tuning.
