# Step 7. Training for real: AdamW, LR schedule, clipping, checkpoints

## How it went

Until now my model had been learning like a beginner in driving school: pressing the gas with the same force from start to finish. In the previous step that hit a wall: over the last 500 steps the error did not move at all, 1.534 and 1.534. I decided to collect four tricks that every big model's training uses, and I wrote them myself so I could see every formula.

The first, AdamW, keeps the weights from growing too large. The second is like a warm-up and a gentle stop: small steps at first, then big ones, and in the end small again, so the model carefully "parks" in a good spot. The third, clipping, is insurance against a freak batch that could ruin the weights in a single step. The fourth, checkpoints, saves progress so training can resume after a stop.

The result made me happy: same model, same data, same number of steps, but an error of 1.453 instead of 1.534. It was exactly at the end, when the steps became small, that the loss fell from 1.522 to 1.453. The text learned to put Natasha after Prince Andrei, and even the Roman numerals of chapters. On the way I noticed the validation error creep up slightly in the last steps, and I was glad the best checkpoint gets saved. What occupied me next was a different question: what if I change the very "letters" the model reads?

So far the training loop has been minimal: Adam from tfjs with a constant step size. The
model does learn this way, but large models are not trained like this. This step collects
four techniques found in the training of every modern LLM. The optimizer, schedule, and
clipping are written by hand in `domain` on plain `Float32Array`s, without tfjs: it is a few
dozen lines, and every formula is visible in them.

## 1. AdamW

Adam keeps two moving averages for each parameter:

```
m = β1·m + (1 − β1)·g        where to move (momentum)
v = β2·v + (1 − β2)·g²       how large the gradient usually is
w = w − lr · m̂ / (√v̂ + ε)    m̂, v̂: correction for starting from zero
```

Dividing by `√v` gives each parameter its own step size: rare but important parameters
move as confidently as frequent ones.

**Weight decay** pulls the weights toward zero: `w ← w − lr·λ·w`. Large weights mean the
model relies on individual features and memorizes the training texts; decay discourages
this (regularization). In plain Adam, decay was added to the gradient (L2), but then it
is also divided by `√v` and almost vanishes exactly for the parameters with large
gradients. AdamW (Loshchilov & Hutter, 2019) applies decay **directly to the weights**,
separately from Adam ("decoupled"). Decay is applied only to matrices, not to biases or
LayerNorm parameters.

The settings are those of GPT-3 and Llama: `β1 = 0.9`, `β2 = 0.95` (forgets old gradients
faster, more stable at large LR), `λ = 0.1`.

## 2. Warmup + cosine decay

```mermaid
xychart-beta
    title "Learning rate: warmup and cosine"
    x-axis "step (% of training)" ["0", "5", "10", "15", "20", "25", "30", "35", "40", "45", "50", "55", "60", "65", "70", "75", "80", "85", "90", "95", "100"]
    y-axis "lr / lr max" 0 --> 1
    line [0.0, 0.5, 1.0, 0.99, 0.97, 0.94, 0.89, 0.84, 0.78, 0.7, 0.63, 0.55, 0.47, 0.4, 0.33, 0.26, 0.21, 0.16, 0.13, 0.11, 0.1]
```

- **Warmup** (200 steps): LR grows linearly from 0. At the start the weights are random
  and Adam's estimates `m` and `v` are still noisy, and a large step can throw the model
  into a bad region.
- **Cosine decay**: after that, LR falls smoothly along a cosine down to `min`. At the end,
  small steps let the weights settle into a minimum instead of jumping around it.

The peak LR is now `2e-3` (twice the previous constant one), and the final one is `2e-4`.

## 3. Gradient clipping

Sometimes an unusual batch comes along, and the gradient turns out dozens of times larger
than usual. One such step can ruin the weights. Clipping by global norm computes the length
of all gradients as a single vector and, if it exceeds a threshold (1.0), scales them down
proportionally. The direction is preserved; only the step length is limited. The CLI now
prints `|g|`, the gradient norm before clipping.

## 4. Checkpoints

At every evaluation a checkpoint is saved: the weights, the AdamW state (`m`, `v`, step
number), and the model description. The best one by val loss is additionally copied to
`<dir>-best`.

```
data/checkpoints/gpt/        latest
  checkpoint.json            step, val loss, model description, tensor sizes
  weights.bin                weights (float32, back to back)
  adam-m.bin, adam-v.bin     optimizer state
data/checkpoints/gpt-best/   best by val loss
```

Saving goes into a temporary folder that is then renamed, so an interrupted save does not
leave a corrupted checkpoint.

What this gives:

- `npm run train-gpt -- --resume` continues training from the latest checkpoint. The Adam
  state is restored too, so the continuation goes the same way it would have without a stop
  (a test checks this).
- `npm run generate -- "Князь Андрей" 0.7 400` generates text from the best checkpoint in
  seconds, without training.

## Result

The model, data, and number of steps are the same as in step 6 (4 blocks, C = 192, RoPE,
3000 steps). Only the way of training changed:

| step | step 6: Adam, lr 1e-3 | step 7: AdamW + warmup/cosine + clip | lr     | ‖g‖  |
| ---- | --------------------- | ------------------------------------ | ------ | ---- |
| 500  | 1.974                 | **1.907**                            | 1.9e-3 | 0.76 |
| 1000 | 1.745                 | **1.685**                            | 1.7e-3 | 0.50 |
| 1500 | 1.636                 | **1.583**                            | 1.2e-3 | 0.49 |
| 2000 | 1.581                 | **1.522**                            | 7.1e-4 | 0.46 |
| 2500 | 1.534                 | **1.453**                            | 3.4e-4 | 0.48 |
| 3000 | 1.534                 | 1.462                                | 2.0e-4 | 0.48 |

Best val loss **1.453** versus 1.534: the same model got noticeably better purely through
training. The gain is visible at all stages, but especially at the end. When LR drops, the
steps become small and precise. In step 6, with a constant LR, the loss over the last 500
steps did not move (1.534 → 1.534), while here it fell from 1.522 to 1.453.

After the first steps, the gradient norm stays around 0.5, below the threshold of 1.0.
Clipping triggers only at the beginning, as insurance, and does not interfere with
training.

The train/val gap grew to 0.045 (1.417 and 1.462): a model with 1.8 million parameters is
already large enough to memorize the texts a little. Between 2500 and 3000, val even
rose slightly. Partly this is evaluation noise (only 5 batches), partly the start of
overfitting. This is exactly why a checkpoint of the **best** model is useful, not just
the last one.

```
$ npm run generate -- "Князь Андрей" 0.5
Князь Андрей выходил из Петербурга Наташа большая привез комнаты.

      XXII

В поле и с ними от него не подошел к ней в своей четверть и начал оправдывать за ней.
```

The model learned that Natasha appears after Prince Andrei, and that "War and Peace" is
divided into chapters with Roman numerals.

To train longer, increase `config.gpt.steps` and start over: the length of the cosine
schedule depends on the total number of steps.

## Code

```
src/domain/training/AdamW.ts                   optimizer
src/domain/training/LearningRateSchedule.ts     Constant, WarmupCosine
src/domain/training/gradientClipping.ts         globalNorm, clipByGlobalNorm
src/domain/training/Checkpoint.ts, ports.ts     checkpoint and repository port
src/infrastructure/training/FileCheckpointRepository.ts
src/infrastructure/parallel/ParallelTrainer.ts  clip → schedule → AdamW → model weights
src/cli/train-gpt.ts                            training, checkpoints, --resume
src/cli/generate.ts                             generation from a checkpoint
```

## Running

```bash
npm run train-gpt                    # from scratch
npm run train-gpt -- --resume        # continue from the latest checkpoint
npm run generate -- "Князь Андрей"   # text from the best checkpoint
```
