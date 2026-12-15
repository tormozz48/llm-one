# Step 5. The transformer block: a small GPT

## How it went

After the single-head experiment I knew what was missing: the current letter must bypass attention, and I needed several heads. So I assembled a proper transformer block from four additions and stacked two of them. The result was a small GPT with 124,961 parameters.

One of the additions I liked especially: while attention moves information between letters, a separate small network thinks about each position on its own. Together they work like "talk it over, then think".

Training took about sixteen minutes, and I watched the error fall with real interest: from 5.08 to 2.01. That is a bigger jump than from the bigram to one head, and I had not expected it. For the first time the text looked seriously like Russian, with real words such as "она", "не хотела", "голова" and familiar word endings.

Then I peeked inside to see how the work had been divided. The heads in the first block look one or two letters back and collect small letter combinations, while the heads in the second cover a whole word. The error was still falling at the end, so the model is under-trained. The steps, though, were painfully slow, because everything runs in a single thread. That is where the next step began.

## What is wrong with a single head

In step 4 a single attention head almost always looked at the current character: its output was the
only path to the prediction, and it had to "carry" the current character instead of
looking for context. Val loss 2.50 versus 2.60 for the bigram is a modest gain.

A real transformer solves this with four additions. Together they make up the **transformer
block**, and a stack of blocks makes a GPT.

```
x = x + MultiHeadAttention(LayerNorm(x))   communication between positions
x = x + FeedForward(LayerNorm(x))          computation within a position
```

## 1. Residual connections

`x = x + f(x)` instead of `x = f(x)`. The vector `x` travels along a "highway" (the residual stream)
through all the blocks, and each layer only **adds** a correction to it.

- The current character passes to the output directly, and attention is freed up for context.
- The gradient also flows along the highway without loss: the derivative of `x + f(x)` with respect to `x` is
  `1 + f'(x)`, and the one keeps the gradient from vanishing in a deep network. Without residuals,
  networks deeper than a few layers barely train.
- A block with zero output projections changes nothing (a test checks this). That is why
  the output projections start small (`0.02 / √(2·N)`, as in GPT-2): at the start of
  training the network is almost an identity, and each block gradually learns its own contribution.

## 2. Multi-head attention

Instead of one head of size `C` we take `h` heads of size `C / h`. Each head gets
its own part of Q, K, V and decides independently where to look. One may track the previous
letter, another the start of the word, a third the spaces. The heads' results are concatenated and
mixed by the output projection `Wo`.

```
q, k, v = x·Wqkv                          one [C, 3C] matrix for all three at once
q → [B, h, T, C/h]                        split into heads
weights = softmax(q·kᵀ/√(C/h) + mask)     [B, h, T, T]  each head has its own map
out = weights·v → [B, T, C] → ·Wo         concatenate and mix
```

The number of parameters is the same as for one big head, but expressiveness is higher.

## 3. Feed-forward (MLP)

Attention **moves** information between positions but hardly **computes** anything:
it is a weighted average. So after attention each position separately goes through a
small MLP:

```
FFN(x) = GELU(x·W1 + b1)·W2 + b2          C → 4C → C
```

The 4x expansion is standard (GPT-2, GPT-3). This layer holds about two thirds of the
transformer's parameters, and, according to current understanding, it is here that most of the model's
"knowledge" is stored.

**GELU** is a smooth version of ReLU: `x·Φ(x)`, where Φ is the cumulative distribution function of the normal
distribution. tfjs does not have it, so it is implemented via the approximation from GPT-2:
`0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`.

## 4. LayerNorm

For each position we normalize the vector to mean 0 and variance 1, then scale it with
learnable `γ` and `β`:

```
LN(x) = γ · (x − mean(x)) / √(var(x) + ε) + β
```

Without normalization the scale of activations drifts from layer to layer, and training becomes
unstable. We use **pre-norm**: normalization before attention and the MLP, inside the
residual branch (GPT-2 and all modern models). The original 2017 transformer
used post-norm, after the addition, and it trains worse at large depth. One more
LayerNorm sits after the last block, before the output layer.

## The whole model

```mermaid
flowchart TD
    ids[ids] --> E["tokenEmbedding + positionEmbedding<br/>[B, T, C]"]
    E --> B["Block × N<br/>[B, T, C]"]
    B --> L["LayerNorm → Linear(C → V)<br/>[B, T, V]"]
```

The code is split into layers, each class responsible for one thing:

```
src/infrastructure/model/layers/Module.ts             Module interface, Initializer (seed)
src/infrastructure/model/layers/Linear.ts             x·W + b
src/infrastructure/model/layers/LayerNorm.ts          normalization
src/infrastructure/model/layers/MultiHeadAttention.ts heads, mask, projections
src/infrastructure/model/layers/FeedForward.ts        MLP with GELU
src/infrastructure/model/layers/TransformerBlock.ts   pre-norm block with residual
src/infrastructure/model/GptModel.ts                  embeddings + blocks + head
src/cli/train-gpt.ts                                  training, generation, attention maps
```

`GptModel` extends `TfjsLanguageModel` and defines only `forward`, so the loss,
training, and generation from step 2 work without changes.

We do not add dropout (randomly zeroing activations against overfitting): the corpus of
17 million characters is far larger than our model can memorize, and train and val loss go
neck and neck.

## Result

2 blocks × 4 heads, C = 64, context 64: **124,961 parameters**, 1500 steps (Adam 3e-3,
batch 32×64), ~16 minutes.

```
step     0: train 5.083, val 5.083
step   250: train 2.490, val 2.495  (579 ms/step)
step   500: train 2.289, val 2.278
step   750: train 2.213, val 2.167
step  1000: train 2.072, val 2.109
step  1250: train 2.063, val 2.060
step  1500: train 1.991, val 2.008
```

| model                      | val loss |
| -------------------------- | -------- |
| uniform guessing           | 5.08     |
| bigram (step 2)            | 2.60     |
| single head (step 4)       | 2.50     |
| **GPT, 2 blocks (step 5)** | **2.01** |

The jump from 2.50 to 2.01 is larger than from the bigram to a single head. And the loss is still
falling: the model is undertrained, we will return to this in step 7.

### Generation

```
--- temperature 0.5 ---
Князь она возможение не брова и домаги седа не подоровал поможной в коровичал не хотела
и едольство портеровской меребнного слайдительнеей ваматичение должатила она и голова...
```

Real words have appeared ("она", "не", "хотела", "голова", "другой", "день") and
Russian endings ("-ение", "-ской", "-ала"), as well as agreement in "она … не хотела".

### What the heads do

The CLI computes, for each head, the average distance it looks back:

```
  layer 1: 2.1  1.7  1.5  2.1
  layer 2: 5.8  6.4  5.3  5.6
```

The heads of the first block look 1-2 characters back, that is, they gather **local**
letter combinations. The heads of the second block look 5-6 characters back on average: they
work on top of already processed vectors and cover a whole word. This is how a hierarchy
forms in transformers: lower layers handle small patterns, upper layers handle wider
context.

An example, head 4 of the first block: on the first letters of the words "самых" and "честных" it looks at
the start of the word, and inside the word one or two letters back.

```
    Мой␣дядя␣самых␣честных␣правил
 с          █                       start of the word "самых"
 а          ▓                       looks at "с"
 ы             ▓
 е                ░▓
 с                ░▓
 ы                     █
```

Compare with step 4, where the single head almost always looked only at itself:
the residual connection freed attention for context.

## Performance and the bottleneck

`tf.profile` of a single step showed that almost all the time goes to `BatchMatMul`, and
the tfjs WASM backend in Node runs in a **single thread** (the multithreaded build is not
supported in Node). In addition, speed depends strongly on matrix shapes: a multiplication of the same
size can differ several-fold. That is why the model for this step is kept small
(2 blocks, C = 64). Speeding up training on several cores is described in [step 5.1](05.1-parallel.md).

## Running

```bash
npm run train-gpt   # since step 5.2 trains a larger model on the GPU, see 05.2-webgpu.md
```
