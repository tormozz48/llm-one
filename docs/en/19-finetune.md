# Step 19. Fine-tuning on literature

## How it went

My model was learning from a mix of Wikipedia and books, and books made up only sixteen percent of it. I wanted it to write like Russian classics, but the opposite happened: on literature its error even crept up, from 1.27 to 1.45 per character. A tiny model simply had no room for two styles at once.

Then I remembered how the big models are trained. First they read everything and absorb the language, and then they get a short specialised course on the material you actually care about, like a graduate sent on a narrow internship. That is called fine-tuning. I took the finished model and fed it only literature, with a small step size so it would not trample what it already knew.

First I checked that I wasn't fooling myself: maybe the gain came just from the model studying longer. So I ran the same number of steps on the whole corpus. That improved literature by only 0.025, while fine-tuning gave 0.109. The honest gain from specialising, 0.084, turned out to be bigger than all the earlier improvements put together.

There was a price: on Wikipedia the error rose from 1.29 to 1.48, so the model quickly forgot what it was no longer taught. But the text began to look like nineteenth-century prose, with dialogue and dashes. I took this recipe into the long training run.

## The idea

After step 14 the model learns on a corpus where literature is only 16%. Its small capacity
is not enough for two styles, and on literature the loss rose from 1.27 to 1.45 per
character.

Fine-tuning is the second stage of training: take a model trained on a large general corpus
and continue on a small, targeted one with a small LR. The general corpus gives knowledge of
the language: grammar, frequent words, coherence. The second stage shifts the model toward
the desired style without erasing that knowledge. All modern LLMs do this: pretraining on
trillions of tokens, then fine-tuning on instructions or dialogues.

## How it is done

`npm run finetune [-- steps=N] [-- lr=X] [-- from=directory] [-- source=all]`:

- takes a checkpoint (by default the best one after `train-gpt`);
- trains only on the train part of literature (`LoadDataset` now returns train and val for
  each source, `TokenDataset.splitRange`); the val part of literature does not enter
  training;
- the AdamW optimizer starts over, the LR warms up for 50 steps to the maximum and decays
  by cosine down to 1/10;
- saves `gpt-bpe-finetune` and the EMA `gpt-bpe-finetune-ema`.

## Result

All runs start from the same step-18 baseline (3000 steps on the whole corpus).
Evaluation by `npm run evaluate` on fixed batches, loss per character:

| variant                                 | steps | LR   | literature | Wikipedia  | overall    |
| --------------------------------------- | ----- | ---- | ---------- | ---------- | ---------- |
| baseline                                | —     | —    | 1.4478     | 1.2940     | 1.3184     |
| control: more steps on the whole corpus | 1500  | 3e-4 | 1.4230     | **1.2685** | **1.2930** |
| literature                              | 600   | 3e-4 | 1.3740     | 1.4094     | 1.4038     |
| literature                              | 600   | 1e-3 | 1.3479     | 1.5318     | 1.5026     |
| literature                              | 1500  | 3e-4 | **1.3390** | 1.4797     | 1.4574     |

In these runs EMA differs from the final weights by less than 0.003: the cosine schedule
again manages to make the LR small by the end.

**A control run is mandatory.** Fine-tuning means 1500 extra steps, and part of the gain may
come simply from longer training. The control, with the same steps and LR but on the whole
corpus, improves literature by only 0.025. Fine-tuning on literature gives 0.109, so
specialization adds **0.084 per character** on top of the extra steps. That is more than all
the improvements of steps 10–13 combined.

**The price is catastrophic forgetting.** On Wikipedia the loss rose from 1.29 to 1.48: the
model quickly forgets what it is no longer trained on. With a larger LR the forgetting is
stronger (1.53), while literature gains less than with a small LR and longer fine-tuning.
That is why a small LR is kept for the second stage. If you need both, mix a little of the
general corpus into the fine-tuning.

The text after fine-tuning became similar to 19th-century prose, with dialogues and dashes:

```
«Под сих пор, а мне я, кому вы говорите, и в этом положении и почему».
– Помню, что ты не насыпай в сторону нашему.
– Это расчета, поучик, тебе и мерка.
```

The step-13 model trained only on classics and reached 1.270 per character, but with a
different tokenizer (3.13 characters per token versus 2.80 now). So we do not compare with
it directly.

## Conclusion

For literary text the best recipe is now: train on the whole corpus, then run
`npm run finetune` for 1500 steps with LR 3e-4. This is the default in `config.finetune`.
It will also go into the long training of step 23.

## Code

```
src/domain/dataset/TokenDataset.ts       splitRange: train and val within a source range
src/application/dataset/LoadDataset.ts   SourceSplit: train and val of each source
src/cli/finetune.ts                      npm run finetune
src/config.ts                            finetune: source, steps, LR
```

## Running

```bash
npm run finetune                     # 1500 steps on literature, ~6 min
npm run evaluate -- data/checkpoints/gpt-bpe-best data/checkpoints/gpt-bpe-finetune
npm run finetune -- source=all       # control: same steps on the whole corpus
```
