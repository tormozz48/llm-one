# Step 20. Context 256 instead of 128

## How it went

What bothered me was that my model is basically forgetful: it sees only the last 128 tokens, which is a couple of sentences. A character's name or the topic of a paragraph from a bit earlier simply does not exist for it. It seemed obvious that showing it longer text would help.

I tried the simplest thing: train on windows of 256 tokens from the very start. To keep the comparison fair I kept the total amount of text per step the same, only the pieces became twice as long. The result was worse by 0.014, and 15% slower too. At that stage the model is apparently still learning neighbouring words and grammar, and long windows are of no use to it yet, like handing a philosophy textbook to a first-grader.

Then I remembered how big models do it: the main part is trained on short context, which is cheap, and at the end they briefly show it a long one. My weights don't depend on length, so I could just feed longer windows. I added only 500 steps at 256 tokens and compared with the same steps at 128.

The gain was small, 0.010 per character, but an honest one: on short windows the model did not change, so everything came from being able to see more text. I decided to take this trick into the long training run.

## The idea

The model sees only the last 128 tokens, which is about 360 characters, a couple of
sentences. Everything earlier (the characters' names, the topic of the paragraph) does not
exist for it. A longer context adds no weights: in our model positions are encoded by RoPE,
which has no parameters. Only the attention work grows, quadratically with length, as does
the KV cache during generation.

To keep the comparison fair, the number of tokens per step is left the same: 32 windows ×
128 or 16 windows × 256. The model sees the same amount of text, but in pieces twice as long.

## Experiment 1: train on 256 from the start

`npm run train-gpt -- ctx=256 batch=16`, 3000 steps, everything else as in the baseline.

| model                    | eval windows | literature | Wikipedia | overall |
| ------------------------ | ------------ | ---------- | --------- | ------- |
| baseline, context 128    | 128          | 1.4478     | 1.2940    | 1.3184  |
| context 256 from scratch | 256          | 1.4626     | 1.3079    | 1.3324  |
| context 256 from scratch | 128          | 1.4729     | 1.3214    | 1.3455  |

**Worse than the baseline by 0.014**, and on the same 128 windows even by 0.027. A step
became 15% slower (275 vs 240 ms). Explanations:

- the batch has half as many independent pieces of text, so the gradient is noisier;
- in 3000 steps the model is still learning short-range links (word agreement, grammar) and
  does not get to long-range ones. Long windows spend compute on something it cannot use yet.

## Experiment 2: extend the context at the end of training

This is how large models are trained: the main part on a short context (cheap), then a short
fine-tuning on a long one. LLaMA 2 was trained on 4096 tokens, and Code Llama extended it to
16k in a small fraction of the steps. RoPE lets you take the same weights and simply feed
longer windows.

`npm run finetune -- source=all ctx=256 steps=500 lr=3e-4` from the step-18 baseline. The
control is the same 500-step fine-tuning at context 128 (it lowers loss by itself, so the
comparison must be against it, not against the baseline).

| model                             | eval windows | literature | Wikipedia  | overall    |
| --------------------------------- | ------------ | ---------- | ---------- | ---------- |
| baseline + 500 steps, context 128 | 128          | 1.4372     | 1.2827     | 1.3072     |
| baseline + 500 steps, context 256 | 256          | **1.4294** | **1.2727** | **1.2976** |
| baseline + 500 steps, context 256 | 128          | 1.4397     | 1.2846     | 1.3092     |

The extension gave **−0.010 per character** over the control. On short windows the model is
the same as the control (1.309 vs 1.307), so the whole gain comes precisely from the model
seeing more text.

## Conclusion

A long context helps, but only when the model has already learned short-range links. The
recipe: train at 128 and extend to 256 for the last ~500 steps. The price: fine-tuning is
15–20% slower per step and the KV cache during generation is twice as large. This will go
into the long training of step 23. The default in `config.gpt` stays 128.

## Code

```
src/cli/train-gpt.ts   -- ctx=N batch=N: context and number of windows per batch
src/cli/finetune.ts    -- ctx=N: extend a checkpoint's context, same tokens per step
src/cli/evaluate.ts    -- ctx=N: evaluate on windows shorter than the model's context
```

## Running

```bash
npm run train-gpt -- ctx=256 batch=16                         # experiment 1, ~14 min
npm run finetune -- source=all ctx=256 steps=500             # experiment 2, ~3 min
npm run evaluate -- data/checkpoints/gpt-bpe-finetune         # 256 windows
npm run evaluate -- data/checkpoints/gpt-bpe-finetune ctx=128 # same weights on 128 windows
```
