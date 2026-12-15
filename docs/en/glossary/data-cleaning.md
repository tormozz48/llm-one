---
term: 'Data cleaning'
short: 'Removing junk from text before training.'
---

## In plain words

Data cleaning is tidying up before training. Texts gathered from different sources contain extras: service labels, scraps of layout, repeated templates, tables. None of this is language, yet the model honestly learns it too.

If there is a lot of junk, the model starts to reproduce it. So before training such fragments are found and removed, leaving living, meaningful text.

## A real-life example

A cook washes vegetables and cuts off the bad parts before cooking. If you make soup from unwashed ones, even a good recipe will not save the taste.

## Technically

Without cleaning the model wrote "See also: :Category:…" and date lists: there is a lot of such uniform text and it is learned fastest. We cut articles at "See also", drop categories, stubs and tables and remove stress marks.

## In science and AI more broadly

The rule garbage in, garbage out is older than neural networks: the first programmers already knew it. In data analysis, cleaning (also called preprocessing) has long been the most laborious part of the job: fixing mistakes, removing duplicates, discarding obviously damaged records.

For language models cleaning matters especially, because texts are taken from the internet and other large sources. These contain plenty of markup, repeating templates, spam and page fragments. Typical steps include stripping layout code, filtering texts that are too short or meaningless, finding and removing duplicates, and detecting the language. Duplicates are doubly harmful: the model starts to memorise them and generalises worse.

Cleaning has a downside too. A filter that is too strict can throw away rare but valuable texts or skew the balance of the data. So in practice filter settings are checked with experiments: people see how the model's quality changes after cleaning.
