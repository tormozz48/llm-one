---
term: 'Corpus'
short: 'All the text the model is trained on.'
---

## In plain words

A corpus is all the text the model learns from. It is not given grammar rules or a dictionary: it simply reads a great deal of text and notices which words and phrases follow each other.

So what is in the corpus determines what the model can do and how it speaks. If it holds the classics, the model will write in their spirit. If it holds an encyclopedia, it will sound dry and factual.

## A real-life example

A child who grows up among the books of Dickens and a child who grows up among newspapers will speak differently. Speech is shaped by what a person has heard and read most.

## Technically

First the prose of six classics (17M characters), then all of RusLit plus a shard of Russian Wikipedia: 249M characters, 76.3M BPE tokens. The make-up of the corpus changes the loss more than it seems.

## In science and AI more broadly

The word corpus comes from linguistics, where it means a large collection of texts used to study a language. Corpus linguists were already counting which words and phrases are most common in the twentieth century and building dictionaries and grammars from the results. Language models carry on that tradition, just on a far bigger scale.

In modern AI the make-up of the corpus often matters more than clever architecture tricks. A model repeats what it has seen: if the data has a lot of code it writes good code, and if there is little text in some language it speaks that language poorly. Corpora are assembled from books, articles, encyclopedias, websites and forums, and their quality is checked with filters and by comparison with reference samples.

A common misconception is that more data is always better. Studies showed that the balance between model size and amount of data matters, as do cleanliness and variety. Questions of copyright and bias remain too: a model inherits the skew of its corpus.
