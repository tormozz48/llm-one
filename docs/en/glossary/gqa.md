---
term: 'Grouped-query attention'
short: 'Query heads are split into groups and each group shares one k/v pair.'
---

## In plain words

In ordinary attention every 'head' has its own set of questions, its own set of labels and its own set of contents. All of this must be kept in memory while the model writes text. In grouped attention there are still many questions, but the labels and contents are shared among the heads of one group.

This needs less memory and quality barely suffers: different questions can still look for different things, just in a shared 'catalogue'.

## A real-life example

In a library every reader has their own questions, but a small group of readers shares one catalogue and one set of shelves. Instead of ten identical catalogues two or three are enough, and each reader can still search for something different.

## Technically

Shrinks the KV cache by the number of heads per group. Llama 2 70B uses 8 k/v heads instead of 64: a 1.3 GB cache instead of 10.7. The extreme case, one pair for all heads, is called multi-query attention (MQA).

## In science and AI more broadly

The idea of sharing resources between attention 'heads' grew out of a practical problem: when generating text the model keeps a cache of earlier computations in memory, and for large models it takes a lot of space and slows things down. First an extreme version was proposed, in which all heads share one pair of keys and values (multi-query attention): memory is saved a lot, but quality drops a little.

Grouped attention became the compromise: there are fewer key-value pairs than query heads, but more than one. Researchers showed that quality hardly suffers while speed improves. Many modern open models use this trick today.

The general lesson is wider than the trick itself: in large systems the main problem is often not arithmetic but moving data around in memory. Many engineering discoveries in AI, as in ordinary computers, aim at saving memory rather than cutting the number of arithmetic operations.
