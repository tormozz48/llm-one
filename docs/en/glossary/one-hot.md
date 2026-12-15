---
term: 'One-hot vector'
short: 'A vector of zeros with a one at the token number.'
---

## In plain words

A one-hot vector is a way to write a "number" with switches: instead of "token number 3" we write a row of zeros with a one in third place: 0, 0, 1, 0, 0. This turns a token number into a table of numbers the model can work with.

Multiplying such a vector by a table simply "picks" one row of that table. That is why this is an embedding in its simplest form: the token number picks its address.

## A real-life example

A lift with floor buttons: one of five buttons is pressed, the others are not. The pattern "lit / not lit" makes it unambiguous which floor is selected.

## Technically

Multiplying a one-hot vector by a matrix just selects a row, which is exactly an embedding. Later we replaced it with gather (indexed reads) because a [positions × vocabulary] matrix took a third of GPU time.

## In science and AI more broadly

The name comes from electronics: in digital circuits it denotes a code in which exactly one wire out of many is switched on. In machine learning the same trick is used for categories: if you have three options, say "red", "green", "blue", you write them as 100, 010, 001.

Why bother? If you simply number the categories 1, 2, 3, the algorithm will decide that "blue" is three times "red" or that "green" sits exactly between them. "One of many" encoding imposes no such order: all options are equally far from each other.

The trick is widely used in statistics, recommender systems and classification. The downside shows when there are very many categories: a vector of hundreds of thousands of zeros with a single one is wasteful and says nothing about how similar categories are. That is why for words in modern models such a vector usually serves only as a starting point and is then replaced by a compact embedding, where similar things end up close together.
