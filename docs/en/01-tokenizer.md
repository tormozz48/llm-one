# Step 1. Character tokenizer, train/val and batches

## How it went

I wanted to teach a computer to write in Russian, and I got stuck on a very basic question: how do you even show it text? A neural network only understands numbers, and letters mean nothing to it. So I built something like a numbered alphabet: every character gets its own number, and the phrase "Мой дядя" turns into a row of numbers and then back again.

Whole words would mean a dictionary of hundreds of thousands of entries, while single characters need only about a hundred and sixty. I went with characters: simpler, and no word is ever lost. The price is long texts, which I will have to fix later. Very rare symbols, like a Vietnamese "ồ" seen a couple of times, I swapped for a generic "unknown" mark, since nobody learns anything from two examples. That happened only 417 times in 17 million characters.

The trickiest part was splitting the text into a study part and a quiz part. Cutting off the last ten percent would make the quiz all Turgenev, and I would be measuring the wrong thing. So I gave every tenth big chunk to the quiz, and the authors got mixed into both halves. It was satisfying to see it ready in a couple of seconds: 15.4 million characters to learn from, 1.7 million to check on. Now I can give the model its first exercise: guess the next letter.

## Why a tokenizer

A neural network works only with numbers. A tokenizer turns text into a sequence
of integers (token ids) and back:

```
encode("Мой дядя") = [104, 135, 130, 2, 125, 152, 125, 152]
decode([104, 135, 130, 2, 125, 152, 125, 152]) = "Мой дядя"
```

The set of all possible tokens is called the **vocabulary**, and its size `V` sets
the size of the model's input and output layers. At each step the model outputs `V` numbers,
one for each possible next token.

## Why we start with characters

| tokenization   | vocabulary size       | text length in tokens  | what the model sees                  |
| -------------- | --------------------- | ---------------------- | ------------------------------------ |
| by characters  | ~160                  | = number of characters | everything, but at a very fine grain |
| by words       | hundreds of thousands | ~6x shorter            | no new words, huge vocabulary        |
| BPE (subwords) | 1-100 thousand        | 3-4x shorter           | a compromise, used by GPT and Llama  |

A character tokenizer is the simplest and does not lose a single word, so it is a
convenient place to start. The downside is that texts become long: the model has to
look many tokens back to "see" a few words. In step 8 we will replace it with
our own BPE, and the `Tokenizer` interface will let us do that without changing the rest of the code.

## Vocabulary and `<unk>`

The corpus has 206 distinct characters, but some occur only 1-2 times: control codes,
the pre-reform "ѣ", the Vietnamese "ồ". It is impossible to learn anything about a character the model has seen
twice, yet it takes up a slot in the vocabulary. So only characters
seen at least 50 times (`config.dataset.minCharCount`) go into the vocabulary. The rest
are replaced with a special token `<unk>` (unknown) with id 0.

Result: **161 tokens** (160 characters + `<unk>`), only 417 characters out of 17 million replaced.
The vocabulary includes Russian letters, Latin letters (Tolstoy has a lot of French), digits,
punctuation, guillemets, dashes, the newline, and the stress mark U+0301.

The vocabulary is saved to `data/tokenizer.json`, so that training and generation
use exactly the same set of ids.

## Train and validation

The model is evaluated on text it has not seen during training (validation). Otherwise
you cannot tell "learned the language" from "memorized the text by heart" (overfitting).

How to split:

- **Just the last 10%** is bad: the corpus is concatenated by author, and validation would contain
  only Turgenev. We would be measuring how well the model guesses a different author.
- **Random separate windows** is also bad: neighboring windows overlap, and the validation
  text would effectively be in the training set.
- **Our approach**: cut the tokens into chunks of 100,000 and send every 10th chunk to
  validation. The chunks are large, so there is almost no leakage, and the alternation puts
  all authors into both parts.

Result: train 15.4 million tokens, val 1.7 million.

## Batches: "predict the next token"

A language model learns a single task: given the beginning of a text, predict the next token.
We take a random window of length `blockSize + 1` from train and shift it by one:

```
text:    п о м е щ е н и я ...
x:       п о м е щ е н и     (blockSize tokens)
y:         о м е щ е н и я   (the same, shifted by 1)
```

One window gives `blockSize` training examples at once:

```
"п"      -> "о"
"по"     -> "м"
"пом"    -> "е"
"поме"   -> "щ"
...
```

`blockSize` (context length) is the maximum number of tokens the model sees
at once. GPT-2 has 1024, modern models have hundreds of thousands. We will use 64-256 characters.

Several such windows are stacked into a **batch** of size `batchSize × blockSize`. A batch
is processed in one pass: it is faster, and the gradient is averaged over many examples
and is less noisy.

Randomness goes through `Random` with a fixed seed. The same seed gives the same
batches, so experiments are reproducible.

## Code

```
src/domain/tokenizer/Tokenizer.ts        interface: vocabSize, encode, decode
src/domain/tokenizer/CharTokenizer.ts    character tokenizer
src/domain/tokenizer/ports.ts            TokenizerRepository
src/domain/dataset/TokenDataset.ts       split (train/val) and sampleBatch
src/domain/dataset/Batch.ts              batch: inputs and targets
src/domain/dataset/Random.ts             seeded random number generator (mulberry32)
src/application/dataset/PrepareDataset.ts   use case: vocabulary, encoding, split
src/infrastructure/tokenizer/FileTokenizerRepository.ts   vocabulary in JSON
src/cli/prepare-dataset.ts               entry point
```

The whole step lives in the `domain` layer and does not depend on tfjs: it is ordinary array work.
Tensors will appear in step 2. Tokens are stored in a `Uint16Array` (2 bytes per token, 34 MB
for the whole corpus), batches in an `Int32Array`, because tfjs expects `int32`.

## Running

```bash
npm run prepare-dataset
```

```
Vocabulary: 161 tokens (50+ occurrences, plus <unk>)
Saved data/tokenizer.json
Unknown characters replaced by <unk>: 417
Train: 15 382 998 tokens, val: 1 700 000 tokens

encode("Мой дядя самых честных правил") = [104, 135, 130, 2, 125, 152, ...]
decode(...) = "Мой дядя самых честных правил"

Batch of 2 rows x 32 tokens:
  x: "помещения штабным, выбирая мертв"
  y: "омещения штабным, выбирая мертвы"
  ...
```

It takes about 2 seconds.
