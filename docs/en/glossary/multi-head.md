---
term: 'Multi-head attention'
short: 'Several attention heads with different maps whose results are concatenated.'
---

## In plain words

One attention 'head' builds one map of links between words. But a sentence has many kinds of links: grammatical, meaning-based, by distance. So several heads are used, each learning to notice its own kind of link.

Then the results of all the heads are glued together and combined into one answer. The word gathers information in several ways at once rather than just one.

## A real-life example

It is like a team investigating a scene: one detective looks for fingerprints, another interviews witnesses, a third studies camera footage. At the end all the findings are put together into one case file.

## Technically

h heads of size C/h decide independently where to look: one at the previous letter, another at the start of the word. The parameter count equals one large head, expressiveness is higher.

## In science and AI more broadly

The idea of 'looking in several ways at once' is natural: in vision the brain processes colour, shape and motion in parallel, and in signal processing the same sound is split into different frequencies. When transformers appeared in 2017 the authors noticed that a single attention is forced to average different kinds of relationships, and proposed several independent heads.

Later research showed an interesting picture: some heads really do specialise, for instance following the neighbouring word, the start of a sentence or repetitions. But many heads are nearly useless, and some can be removed with no noticeable loss of quality.

So it is best not to imagine each head as a meaningful 'expert' with its own profession. It is more a set of different tools, some of them useful and some duplicating each other. The number of heads remains a setting that is chosen by experiment.
