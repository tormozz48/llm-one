# Step 14. More data: literature and Wikipedia

> **Chronology.** This step was done before steps 11 and 12 (the site shows it before them).

## How it went

My model had been learning from the prose of six classic authors, and the numbers showed it had started simply memorizing the texts: it did visibly better on the training part than on the held-out part. I decided to give it a lot more to read and added a piece of the Russian Wikipedia. The corpus grew from 17 to 249 million characters, about 15 times.

The first run both amused and upset me. The model started producing lines like "See also: :Category:Events". Those are the tail ends of articles, service sections full of links, and Wikipedia has plenty of them, so the model learned them quickly and with great enthusiasm. I had to write a cleaner: it cuts articles at "See also", removes categories, and throws out stubs and list pages. I also removed stress marks, which were confusing the tokenizer.

The result was two-sided. The gap between training and checking almost vanished, so the model stopped memorizing. But it got worse on literature, and the text started to sound encyclopedic, since Wikipedia is now 84% of the mix. Honestly, more data alone did not help a small model. But it prepared the ground for the next step: a bigger model would no longer learn everything by heart.

Until this step the model was trained on the prose of six classic authors: 17 million
characters, 5 million BPE tokens. Over 3000 steps the model saw each token about 2.5
times, and the gap between train and val (3.70 versus 3.97) showed that it had started
memorizing the texts. A larger model (step 15) would memorize even faster. The guideline
from the Chinchilla research: about 20 tokens are needed per parameter. For a model with
20 million parameters that is 400 million tokens, and we had 5 million.

## Which sources and why

| source                                       | volume          | pros                                                                         | cons                                                       |
| -------------------------------------------- | --------------- | ---------------------------------------------------------------------------- | ---------------------------------------------------------- |
| all of RusLit (prose, poetry, essays)        | 39 M characters | the same style as before                                                     | too little                                                 |
| Russian Wikipedia                            | 2 GB of text    | plenty, well written, free license, ready-made parquet files on Hugging Face | encyclopedic style, lists and tables                       |
| news                                         |                 | lively language                                                              | no large free dataset with a clear license                 |
| more classics (Moshkov's Library, Gutenberg) |                 | the right style                                                              | no convenient export, HTML has to be parsed, licenses vary |

The choice: **all of RusLit + part of Wikipedia**. We take Wikipedia from a single file
(shard) of the `wikimedia/wikipedia` dataset (dump of 2023-11-01): 560 MB on disk, 92
thousand articles, 660 million characters. From it we take the first 210 million
characters of cleaned articles. More is not needed on a MacBook right now: the step 15
model over a night (~10 thousand steps of 32 × 256 tokens) will see about 80 million
tokens, that is roughly one pass over such a corpus.

Total:

```
Characters: 249 097 740        (was 17 M, ×15)
  RusLit:    39 246 130 (16%)
  Wikipedia: 209 802 332 (84%)
BPE: 76.3 M tokens in train, 8.4 M in val (was 5 M)
Disk: 560 MB of shards + 433 MB corpus.txt
```

## How we read parquet

Parquet is a columnar format: the values of one column are stored together and
compressed. So the `text` column can be read without touching the others. We read it with
the `hyparquet` library (pure JavaScript, no dependencies) in batches of 2000 rows, so as
not to hold all 660 million characters in memory at once.

`WikipediaDocumentSource` implements the same `DocumentSource` port as
`RusLitDocumentSource`, and `CompositeDocumentSource` combines several sources into one.
The `BuildCorpus` use case did not change; it still sees simply "a list of documents".

## Cleaning Wikipedia

The first training run on uncleaned Wikipedia showed garbage. At temperature 0.5 the model
wrote:

```
Стихи

Православие

Населённые пункты
См. также: :Категория:События
```

This is "the end of an article": sections with links, categories, lists of dates. There
is a lot of such text in the articles and it is repetitive, so the model learns it fast
and with pleasure. `WikiArticleCleaner` does three things:

1. Cuts the article at the first section "См. также" (See also), "Примечания" (Notes),
   "Литература" (Literature), "Ссылки" (Links), "Источники" (Sources) or "Комментарии"
   (Comments).
2. Removes lines with links to categories.
3. Discards stubs (under 1000 characters) and list articles: pages of dates, years,
   tables. The criterion: less than 70% of the text is in paragraphs (lines of 100
   characters or more). This filters out about 10% of the text.

One more small thing: Wikipedia contains stress marks ("Фотоколори́метр"). In Unicode this
is a separate "combining" character; it would inflate the alphabet and break words into
tokens. `TextNormalizer` removes them.

## BPE on a large corpus

The old tokenizer code was designed for 17 million characters. On 250 million it broke:

- **BPE training** counted the frequencies of all words in the corpus. Instead, the
  vocabulary is now learned from a sample: 500 evenly spaced windows, 60 million
  characters in total. The merges are determined by frequent words, and a sample finds
  the same ones.
- **Encoding** built an array of all the words of the text (tens of millions of strings)
  and an array of JS numbers. Now the text is encoded in chunks of a million characters
  straight into a `Uint16Array`. A chunk is cut before a space that follows a non-space
  character, so the words come out the same as on the whole text (a test verifies this).
  The word cache is limited to 500 thousand entries.

`npm run prepare-dataset` now takes ~2 minutes, `npm run data` 30 seconds plus a one-time
download of 560 MB.

## Result: the same model, the same 3000 steps

```
                       train    val     gap      val per character
classics only           3.695   3.969   0.27     1.270
literature + Wikipedia  3.793   3.856   0.06     1.311
```

The train/val gap almost disappeared: the model no longer memorizes the texts, and it sees
each token for the first time (12 million of 76 million during training).

But 1.270 and 1.311 cannot be compared directly: val is now 84% Wikipedia. So the best
model was evaluated separately on the two parts of val:

| part of val | loss per character | characters per token |
| ----------- | ------------------ | -------------------- |
| literature  | 1.452              | 2.80                 |
| Wikipedia   | 1.292              | 2.97                 |

On literature the model became **worse** (1.452 versus 1.270). This is expected and
honest:

- the training is the same, 3000 steps, and literature now gets only 16% of them;
- 2.5 million parameters barely suffice for one style, and we are asking for two;
- the BPE vocabulary now spends part of its tokens on Wikipedia words, and literature is
  encoded worse: 2.80 characters per token versus 3.13.

A text sample (temperature 0.8):

```
Князь (однозначно на реке Москва) считается закатом «водной обозной» и по заслуге,
и картины и везли на земле.

Наиболее крупные из них, как черты имеет нечто к нему, и, а болоты, видно, все, что
книжностью не разрешается.
```

The style became encyclopedic: "считается", "наиболее крупные из них".

## Conclusion

More data by itself does not help a small model: the old 5 million tokens were almost
enough for it. The data is needed for the next step: a model 10 times larger and training
several times longer. It would simply memorize the old 5 million tokens, while 76 million
is enough for one epoch of overnight training without memorization.

If at step 15 the text stays encyclopedic, there are two simple levers: draw literature
into batches more often than it occurs in the corpus, or reduce
`corpus.wikipedia.maxChars`.

Old checkpoints are incompatible with the new tokenizer (different token ids), so they
must be retrained: `npm run train-gpt`.

## Code

```
src/infrastructure/corpus/WikipediaDocumentSource.ts  parquet shard: download, read, clean
src/infrastructure/corpus/CompositeDocumentSource.ts  several sources as one
src/domain/corpus/WikiArticleCleaner.ts               end of article, categories, lists, stubs
src/domain/corpus/TextNormalizer.ts                   stress mark removal
src/domain/tokenizer/BpeTokenizer.ts                  chunked encoding (textPieces)
src/domain/tokenizer/BpeTrainer.ts                    training on a sample (sampleText)
src/application/corpus/BuildCorpus.ts                 characters per source
src/config.ts                                         corpus.ruslit, corpus.wikipedia, bpe.sampleChars
```

## Running

```bash
npm run data             # RusLit + Wikipedia shard (560 MB once), ~30 s
npm run prepare-dataset  # tokenizers, ~2 min
npm run train-gpt        # ~14 min
```
