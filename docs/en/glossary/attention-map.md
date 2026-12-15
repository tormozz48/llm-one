---
term: 'Attention map'
short: 'A T×T matrix of weights: who looks at whom.'
---

## In plain words

An attention map is a table that records, for each word, how strongly it 'looks at' each of the earlier words. A large number where two words meet means the model thinks these words are closely linked in meaning.

The table is easy to draw in colour: bright cells mean a strong link, dark ones a weak link. Looking at such a picture you can see, for instance, a pronoun reaching back to the word it refers to.

## A real-life example

Imagine a class register where students are listed along the rows and columns, and each cell marks how much one student consulted another during a test. The strong marks show at a glance who leaned on whom.

## Technically

A row is the looking position, a cell is the weight. In stage 4 the map showed that the single head mostly looks at itself; in stage 5 the heads split into near and far.

## In science and AI more broadly

The idea of 'looking at what matters most' came into machine learning from translation: around 2014 researchers noticed that networks translated long sentences better when they could glance back at the relevant words of the source sentence at each step. The table of those glances began to be drawn as a heatmap, and it proved a handy way to see what the model was doing.

Such maps are used well beyond language models. In computer vision they show which parts of a picture a network reacts to, and in biology similar tricks help work out which parts of a protein influence each other. Researchers often study these maps to understand what a model has learned.

A common mistake is to read an attention map as a full explanation of a decision. It shows where the model took information from at one step, but later computations can change the meaning a lot. That is why scientists debate how honest an 'explanation' these maps really are, and treat them as a hint rather than proof.
