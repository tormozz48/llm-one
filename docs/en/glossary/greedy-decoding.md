---
term: 'Greedy decoding (argmax)'
short: 'Always take the most likely token.'
---

## In plain words

Greedy decoding means always taking the most probable word and never taking a risk. The idea is tempting but in practice the text quickly loops: "я не могу сказать, что я не могу сказать, что я не могу…". The most probable continuation often repeats what was just said.

That is why generation normally uses random choice by probabilities with temperature and top-p, and keeps greedy decoding for cases that need one strictly reproducible answer.

## A real-life example

A satnav that picks the shortest path right now at every junction and ends up leading you in circles round the same block.

## Technically

Deterministic but quickly loops: "что я не могу сказать, что я не могу сказать…". That is why the token is sampled by probabilities, with temperature and top-p.

## In science and AI more broadly

Greedy algorithms have long been known in computer science: it is a strategy in which, at each step, you pick the option that looks best right now without thinking about the future. Sometimes it gives the best result, and sometimes it leads to a dead end, like a hiker who always walks uphill and gets stuck on the nearest hill instead of the highest peak.

In translation and speech recognition this has long been understood, so beam search is common there: it keeps several best candidates at once and picks the chain with the highest overall probability. Greedy choice is its simplest special case with a single candidate.

Greedy generation has a known weakness: it is deterministic and prone to repetition. The model finds a comfortable phrase and goes round in circles. But it also has strengths: reproducibility and speed. For tasks where one precise answer is needed, such as extracting data or solving arithmetic, it is often preferred over more "creative" methods.
