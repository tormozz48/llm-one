---
term: 'Query, Key, Value'
short: 'What a position looks for, what it contains and what it gives away.'
---

## In plain words

Every word creates three things about itself. The 'query' is what I am looking for right now. The 'key' is the features by which I can be found. The 'value' is what I can hand over if I am chosen.

The model compares a word's query with the keys of all earlier words. The better the match, the more of that word's value ends up in the answer.

## A real-life example

In a library you arrive with a note about what you want (the query), the book spines carry topics (the keys), and the actual content is inside the books (the values). The better a topic fits your note, the more you take from that book.

## Technically

Three linear projections of the embedding. The query is compared with the key of every past position; the larger the dot product, the more weight its value receives. We divide by √H so softmax does not degenerate.

## In science and AI more broadly

The idea of searching by content is familiar to anyone who has used a search engine or a database: there is a query, there is a set of records with keys, and the system returns what fits. A similar principle of 'associative memory' was studied in neuroscience and computer science long before transformers: by one hypothesis, the brain recalls information by partial match with a pattern.

In transformers this idea was made soft and learnable: the key need not match the query exactly, the degree of similarity becomes a weight, and the answer is a weighted mix of values. All three parts are produced from the same word by different transformations that the model learns itself.

A common misconception is that query, key and value carry a predefined meaning. In reality the roles emerge during training, and the names are just a convenient metaphor borrowed from information retrieval.
