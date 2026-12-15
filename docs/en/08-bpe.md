# Step 8. Our own BPE tokenizer

## How it went

My model read text one letter at a time, and that was starting to feel awkward: its context of 128 tokens held about one sentence. Real large models cut text into pieces of words, so I decided to write such a tokenizer myself. The idea turned out to be childishly simple: find the most frequent pair of neighboring pieces, glue it into a new one, and repeat until the vocabulary grows to 4000.

I enjoyed watching what came out. First it glues a space to a common letter and short syllables, and at the very end whole words like " подошла" appear. The phrase "Мой дядя самых честных правил" shrank from 29 tokens to 11. A naive version would have taken forever, but after a couple of tricks training took about 15 seconds.

Comparing the models was tricky: error per token cannot be compared with error per letter, so I measured error per character. It came to 1.266 against 1.453, the biggest gain since the transformer appeared. To be fair, though: the model grew to 3.3 million parameters instead of 1.8, a step took longer, and in the same number of steps it saw three times more text.

There was also a funny trap. A prompt ending in a space produced text with double spaces, because the space is glued to the start of the next word. Next I turned to making the model write faster.

So far the model has seen text letter by letter: a token equals one character, with a
vocabulary of 161 tokens. Modern LLMs do not work this way. GPT-2/3/4, Llama, and almost
all the others cut text into **word pieces** with the BPE algorithm (byte-pair encoding).
In this step we write our own BPE, train it on the corpus, and retrain the GPT from step 7
on the new tokens.

## Why tokens larger than a letter

The model's context is limited: 128 tokens. With letters that is 128 characters, about one
sentence. If a token covers 3 characters on average, the same context sees ~400
characters, that is, a paragraph. Besides, the model does not have to spend layers on
"assembling" frequent words from letters: " самых", " князь", " сказал" become a single
token with a ready-made embedding.

Whole words as tokens do not work: Russian has hundreds of thousands of word forms, and a
rare word becomes unknown. BPE finds the middle ground: frequent words whole, rare ones in
pieces, and there are no unknown words at all (only characters can be unknown).

## How BPE is trained

The algorithm (Sennrich et al., 2016) is greedy and very simple:

1. Start with the alphabet: every character of the corpus is a token.
2. Count all pairs of adjacent tokens across the whole text.
3. The most frequent pair becomes a new token. Remember the merge rule, for example
   `" " + "с" → " с"`.
4. Replace this pair in the text with the new token and go back to step 2.
5. Stop when the vocabulary has reached the desired size (ours is 4000).

```
step 0:  " с а м ы х"     6 tokens
" с"     " с а м ы х"  →  " с" а м ы х
"ам"     ...           →  " с" "ам" ы х
...
result:  " самых"         1 token
```

The first rules our BPE learned: `" с" " н" " п" " в" "то" " и" " о" "ал" "го"`. First, a
space is glued to a frequent first letter, along with frequent syllables. The last rules out
of 4000 are already whole words: `" большие" " возле" " подошла"`.

### Pre-splitting into words

Before BPE, the text is cut into "words" with a regular expression, as in GPT-2: a word
together with the space before it, digits separately, punctuation separately. Merges do
not cross word boundaries, so there is no token of the form "end of a word + start of the
next one", and the same word is always encoded the same way.

```
"Князь Андрей, 1805."  →  "Князь" " Андрей" "," " 1805" "."
```

The space is attached to the start of the word, so " самых" (in the middle of a phrase)
and "самых" (at the start of a line) are different tokens. That is fine: the model needs to
know where a word ends anyway.

### How to make training fast

The naive algorithm recounts pairs across the whole corpus at every merge: 17 million
characters × 3800 merges. Two tricks from real implementations cut this to 15 seconds:

- **Count words, not text.** There are about 190 thousand distinct words, and each is
  stored once together with its count. A pair in a word that occurred 5000 times adds 5000
  to the pair's counter.
- **Update the counters selectively.** After a merge, only the words that contained this
  pair change: their old pairs are subtracted from the counters and the new ones are added.
  The most frequent pair is taken from a heap, and stale entries in it are skipped.

### Encoding

To encode new text, the rules are applied **in the order they were learned**: in a word,
the adjacent pair with the earliest rule is found and merged, and so on until no rules
are left for any pair. The result for each word is cached, so encoding the whole corpus
takes ~2 seconds.

### Characters, not bytes

GPT-2 starts not with characters but with the 256 byte values. This way any text in any
language is encoded without unknown characters. But in UTF-8 each Cyrillic letter takes two
bytes, which is extra work for Russian text. Our corpus is entirely Russian, so our base
alphabet consists of characters, as in steps 1–7. Rare characters (fewer than 50
occurrences) still become `<unk>`.

## What we got

|                                 | characters | BPE       |
| ------------------------------- | ---------- | --------- |
| vocabulary                      | 161        | 4000      |
| characters per token            | 1.00       | 3.13      |
| tokens in train                 | 15.4M      | 5.0M      |
| "Мой дядя самых честных правил" | 29 tokens  | 11 tokens |

```
"М" "о" "й" " дя" "дя" " самых" " че" "ст" "ных" " прав" "ил"
```

"Мой" at the start of a line is rare, so it is split into letters, while " самых" is
frequent and became a single token.

## How to compare loss

Loss per token is not comparable across tokenizers: predicting the next 3-letter piece is
much harder than predicting the next letter. A fair measure is loss **per character** of
text: `loss per token / characters per token`. If the model spends 4.5 nats on a token of
3.13 characters, that is 1.44 nats per character. This is how language models with
different tokenizers are compared (bits per character, bits per byte). `train-gpt` now
prints both quantities.

## Result

The model is the same as in step 7 (4 blocks, C = 192, RoPE, AdamW, 3000 steps of
32 × 128 tokens). Only the tokens changed.

| step | characters, loss per char | BPE, loss per token | BPE, loss per char |
| ---- | ------------------------- | ------------------- | ------------------ |
| 500  | 1.907                     | 4.769               | **1.526**          |
| 1000 | 1.685                     | 4.425               | **1.416**          |
| 1500 | 1.583                     | 4.171               | **1.334**          |
| 2000 | 1.522                     | 4.064               | **1.300**          |
| 2500 | 1.453                     | 4.005               | **1.281**          |
| 3000 | 1.462                     | 3.959               | **1.266**          |

Per character, the BPE model is better: **1.266 versus 1.453**. This is the biggest gain
of all the steps since the transformer appeared. But it has a price, and the comparison is
not quite "all else equal":

- **The model now has 3.3M parameters instead of 1.8M.** The embeddings and the output
  layer are of size `vocabulary × C`: 4000 × 192 instead of 161 × 192, twice. The body of
  the model (the blocks) is the same.
- **A step takes longer: ~390 ms versus ~270.** Almost all of it was added by the output
  layer: a softmax over 4000 options for each of the 32 × 128 positions.
- **In the same 3000 steps the model sees three times more text**, because a token is
  longer. Part of the gain is explained by this, not only by the quality of the tokens.
- **Overfitting is more noticeable:** the train/val gap is 0.27 per token (0.087 per
  character) versus 0.045 for the character model. There are three times fewer tokens of
  data (5M), and more parameters.

The text became noticeably more coherent: the model writes in whole words and holds the
structure of a dialogue.

```
$ npm run generate -- "Князь" 0.8
Князь, с тем же сам, как на все тот же вечер, — говорил граф с Катавасовым и блестящими
глазами на правах.
     «Что же он, — сказал Ростов, — как вы в хорошем дело слуги!» — сказал купец…
```

The count, Rostov, Katavasov: the model mixes Tolstoy's characters from different novels.

### A trap: a space at the end of the prompt

The first generation in `train-gpt` with the prompt `"Князь "` (with a trailing space)
produced strange text with double spaces: `Князь  -  а  и  не  мне  не  было`. The cause is
tokenization. The space is attached to the **start** of the next word, so in the training
text the single token `" "` occurs only where there are two spaces in a row. A prompt
ending with a space tells the model: "this is text with double spaces", and it continues in
that style. This is a known problem of GPT-2 and GPT-3, which is why the OpenAI API warned
against putting a space at the end of a prompt. The default prompt is now `"Князь"`.

## Code

```
src/domain/tokenizer/preTokenize.ts    splitting into words
src/domain/tokenizer/BpeTrainer.ts     merge training (pair counters + heap)
src/domain/tokenizer/BpeTokenizer.ts   encode/decode using the learned merges
src/domain/tokenizer/ports.ts          TokenizerTrainer, TokenizerRepository for any tokenizer
src/infrastructure/tokenizer/FileTokenizerRepository.ts   char and bpe in one format
src/cli/prepare-dataset.ts             builds both tokenizers and compares them
```

## Running

```bash
npm run prepare-dataset              # both tokenizers, ~20 s
npm run train-gpt                    # GPT on BPE tokens
npm run train-gpt -- char            # the same on characters, as in step 7
npm run generate -- "Князь Андрей"   # from the best BPE checkpoint (`-- --char` for the character one)
```
