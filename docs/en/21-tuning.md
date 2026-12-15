# Step 21. Tuning LR and batch size

## How it went

I had an uneasy thought: I had set the training settings back in the early steps, when both the model and the corpus were different, and had never checked them since. The most important one, the learning rate, is the size of the step the model uses to correct itself after each mistake. Too small, and it will not reach a good place in time; too large, and it gets thrown from side to side.

So I held a small fair tournament: the same 3000 steps every time, changing one setting at a time. I had read that small models usually like a bigger step than huge ones, and indeed, when I raised it from 2e-3 to 4e-3, the error dropped by 0.010. After that came a plateau, 6e-3 added nothing, so I picked the calmer value.

There were pleasant little discoveries too. Averaging the weights helped more when they jittered more. And if the step is shrunk almost to zero near the end, the last few hundred steps are simply wasted.

One more finding puzzled me a bit: with batch size 64 the training log showed a strange loss, 1.86 instead of the real 1.31, even though the model itself trained fine. I never checked the cause. But I got a new baseline, 1.3104 instead of 1.3184, and moved on.

## The idea

The training hyperparameters were inherited from the early steps, when the model and the
corpus were different. The most important of them is the maximum learning rate: too small
and the model does not reach a good point in 3000 steps, too large and training "jumps" or
diverges. Small models usually suit a larger LR than big ones: in GPT-3 the 125M-parameter
model has LR 6e-4, the 175B one has 0.6e-4.

Every run is the same 3000 steps and 12M tokens, with one parameter changed. The comparison
is `npm run evaluate` on fixed batches, the best checkpoint and its EMA (step 18).

`npm run train-gpt -- lr=X minlr=X warmup=N steps=N batch=N` sets the schedule without
editing the config.

## Result

Loss per character:

| variant                               | literature | Wikipedia | overall | EMA, overall |
| ------------------------------------- | ---------- | --------- | ------- | ------------ |
| baseline: LR 2e-3 → 2e-4              | 1.4478     | 1.2940    | 1.3184  | 1.3168       |
| LR 3e-3 → 3e-4                        | 1.4447     | 1.2886    | 1.3133  | 1.3104       |
| **LR 4e-3 → 4e-4**                    | 1.4383     | 1.2863    | 1.3104  | **1.3064**   |
| LR 6e-3 → 6e-4                        | 1.4407     | 1.2874    | 1.3118  | 1.3068       |
| LR 2e-3 → 2e-5 (decay almost to zero) | 1.4513     | 1.2980    | 1.3223  | 1.3243       |
| batch 64, 1500 steps, LR 3e-3         | 1.4442     | 1.2903    | 1.3147  | 1.3139       |

Observations:

- **The LR was too low.** From 2e-3 to 4e-3 the gain is 0.010 per character (0.012 with
  EMA). Beyond that is a plateau: 6e-3 is no better than 4e-3. On a plateau you pick the
  lower value: a margin in case of longer training or a different configuration.
- **With a higher LR, EMA helps more** (0.004 vs 0.002): the weights jitter more, and
  averaging calms them.
- **Decaying the LR almost to zero hurts.** The last hundreds of steps with LR around 2e-5
  barely move the weights; they are wasted steps. A minimum of 1/10 of the maximum is better.
- **Batch 64 at the same token count** is slightly better than the baseline but worse than
  LR 4e-3 at batch 32: half as many update steps, and the gradient noise at batch 32 is
  already small. A batch-64 step takes 440 ms vs 240, so there is almost no speed gain.
  One more finding: at batch 64 the training log showed a wrong loss (1.86 per character
  instead of 1.31 per `evaluate`). The likely cause is that the 64 × 128 × 4000 logits
  tensor (131 MB) hits the WebGPU buffer size limit, but we did not verify this. The model
  nevertheless trained normally.

Warmup (200 steps) was not changed: training did not diverge at LR up to 6e-3.

## Conclusion

New defaults: LR 4e-3 → 4e-4. This is the new baseline for step 22:
1.3104 per character (EMA 1.3064) versus the previous 1.3184.

## Code

```
src/cli/train-gpt.ts   -- steps= lr= minlr= warmup=
src/config.ts          learningRate: 4e-3 → 4e-4
```
