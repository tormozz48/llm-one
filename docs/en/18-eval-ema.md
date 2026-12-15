# Step 18. Fair evaluation by corpus part and weight averaging (EMA)

## How it went

When I tried to tell whether the next idea actually helped, one thing kept throwing me off: the measurements were noisier than the effects themselves. The check ran on five random batches, different every time, and a spread of 0.01 to 0.02 is exactly the size of what I was hunting. It is like weighing yourself on kitchen scales that lie by a couple of hundred grams each time.

So the first thing I did was fix the ruler: now the check runs on the same 40 batches and separately for literature and Wikipedia. I confirmed that two runs give identical numbers to the fourth decimal place. That was a relief: from now on any difference can be blamed on a change, not on luck.

The second idea was weight averaging, EMA. At the end of training the weights do not sit still but jitter around the best spot, and the average of their recent positions lies closer to the center. While the learning rate was large the gain was 0.03 per character, like another 500 to 1000 steps. By the end of the schedule it nearly vanished, and the final gain was modest: 0.0016. But it is almost free, so EMA stays on, and the honest ruler will be useful for the next steps.

Steps 18–23 look for ways to lower the loss without making the model bigger. To compare
them with each other, we first need a reliable yardstick, so step 18 does two things.

## 1. Evaluation by val part on fixed batches

Until now, val loss was computed on 5 random batches, and the batches were different in
every run. The noise of such an estimate is about ±0.01–0.02 per character, and that is
exactly the size of the effects we are looking for. On top of that, after step 14 the val
set is 84% Wikipedia, while we care about literature.

What was done:

- `Corpus` stores the source ranges (`sources`: RusLit from character 0 to 39,247,246,
  Wikipedia after that). `FileCorpusRepository` writes them next to the corpus in
  `data/corpus.sources.json`.
- `LoadDataset` encodes each source separately, so it knows its boundaries in tokens, and
  returns the validation part of each source. The train/val split does not change: these are
  the same pieces as before (`TokenDataset.valPart`).
- `npm run evaluate [-- checkpoint directories]` computes loss per character for each source
  on the **same** 40 batches × 16 (seed 7), plus an overall loss weighted by text volume.
  One evaluation takes about a minute on CPU.

Checking the yardstick: the baseline run from step 14 and a repeat run at step 18 gave
identical numbers up to the 4th decimal place. Training is deterministic (same seed, same
batches), so any difference in steps 19–23 will be caused by the change, not by chance.

```
                       RusLit   Wikipedia   overall
baseline (step 14)     1.4478    1.2940     1.3184
```

## 2. Weight EMA

**The idea.** At the end of training the optimizer does not sit at the minimum but
"jitters" around it: every step moves the weights along the noisy gradient of a single
batch. The average of the last positions lies closer to the center than any one of them.
Exponential moving average (Polyak averaging):

```
average = decay · average + (1 − decay) · weights       after every step, decay = 0.999
```

With decay 0.999 the average "remembers" roughly the last 1000 steps. The averaged weights
are not trained; they are only evaluated and saved. At the start,
`decay = min(0.999, (1 + n) / (10 + n))` is used so that the random initial weights are
forgotten quickly. TensorFlow's `ExponentialMovingAverage` does the same.

Where it is used: in Stable Diffusion and other diffusion models EMA is mandatory; in LLMs
it is more common when training with a constant LR.

**Implementation.** `WeightAverage` in the domain (pure arithmetic over `Float32Array`).
`ParallelTrainer` updates the average after every AdamW step (~1 ms for 2.5 million
numbers) and can evaluate it in a GPU worker. At every evaluation `train-gpt` prints the val
loss of the average and saves it to `data/checkpoints/gpt-bpe-ema`. It can be disabled via
`config.gpt.emaDecay: undefined`.

## Result

One run, 3000 steps. The weights themselves are trained exactly as in the baseline: the
average is evaluated on its own random number stream and does not change the training
batches.

During training (5 random batches, per character):

| step | LR     | weights | EMA   | difference         |
| ---- | ------ | ------- | ----- | ------------------ |
| 1000 | 1.7e-3 | 1.490   | 1.459 | −0.031             |
| 2000 | 7.1e-4 | 1.380   | 1.345 | −0.035             |
| 2500 | 3.4e-4 | 1.333   | 1.320 | −0.013             |
| 3000 | 2.0e-4 | 1.311   | 1.327 | (estimation noise) |

At the end, on fixed batches:

```
                       RusLit   Wikipedia   overall
step-3000 weights      1.4478    1.2940     1.3184
EMA                    1.4460    1.2924     1.3168   (−0.0016)
```

While the LR is high, EMA wins 0.03 per character: that is as much as another 500–1000
training steps would give. By the end of the cosine schedule the LR has dropped 10×, the
steps become small, the weights stop jittering on their own, and the gain almost disappears.

**Conclusion.** With our schedule EMA gives little, but almost for free. It will be more
useful in two upcoming cases: fine-tuning (step 19) and long training (step 23), if it has
to be stopped before the end of the schedule. That is why EMA is enabled by default.

## Code

```
src/domain/corpus/Corpus.ts                     sources: source ranges
src/infrastructure/corpus/FileCorpusRepository.ts   corpus.sources.json
src/domain/dataset/TokenDataset.ts              valPart: val pieces within a range
src/application/dataset/LoadDataset.ts          per-source encoding, sources in the result
src/domain/training/WeightAverage.ts            weight EMA
src/infrastructure/parallel/ParallelTrainer.ts  emaDecay, averagedWeights, averageEvaluator
src/cli/train-gpt.ts                            EMA val in the log, gpt-bpe-ema checkpoint
src/cli/evaluate.ts                             npm run evaluate
```

## Running

```bash
npm run data        # rebuild the corpus to get corpus.sources.json (~30 s)
npm run train-gpt   # ~14 min
npm run evaluate    # best checkpoint and EMA by source (~2 min)
```
