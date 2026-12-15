# Step 2. Bigram model: logits, softmax, cross-entropy, training, generation

## How it went

I wanted to begin with the simplest model there is: it looks at one current letter and tries to guess the next one. It has no context, so I did not expect sensible text. But it shows everything that will later carry over into a real GPT.

First I took the most direct road: I just counted, across the text, which letter tends to follow which. That gave the best model of this kind, with an error of 2.602. This error, called loss, is like a penalty for being unsure: the less probability you give the correct letter, the bigger the penalty. A model that guesses blindly scores 5.081.

Then I let the computer learn on its own. It started at exactly 5.081, pure guessing, and in about two hundred steps reached 2.61, almost my counted result, and then it stopped improving. That pleasantly surprised me: with no hints, it found the same table I had built by counting.

The text it wrote sounded like Russian but had not a single real word. That makes sense, because the model remembers one character. So to go further it must learn to look back, and before that I want to understand properly how it learns at all.

## The idea

A bigram model looks only at the **current** character and predicts the next one:
`P(next | current)`. It has no context, so the text comes out incoherent. But it
exposes all the mechanisms that carry over unchanged to GPT: logits, softmax,
the loss function, gradient descent, the training loop, and generation.

## Logits and softmax

For each of the `V = 161` possible next tokens the model outputs one number, a **logit**.
These are arbitrary real numbers: the larger, the more likely the token. **Softmax**
turns them into probabilities:

```
p_i = exp(z_i) / Σ_j exp(z_j)
```

All `p_i` are positive and sum to 1. Why not output probabilities directly: logits
do not have to be kept in the range [0, 1] and normalized, which makes them convenient for the network.

In practice the maximum is subtracted from the logits first. The softmax result does not change, and
`exp` does not overflow (`Sampler.probabilities`).

## Loss function: cross-entropy

How do we tell whether the model is good? We look at the probability it gave to the **correct**
next token and take the negative logarithm:

```
loss = -log p(correct token)
```

| probability the model gave the correct token | loss          |
| -------------------------------------------- | ------------- |
| 1.0 (confident and right)                    | 0             |
| 0.5                                          | 0.69          |
| 1/161 (guessing at random)                   | ln 161 = 5.08 |
| 0.001 (confident and wrong)                  | 6.9           |

The loss is averaged over all positions in the batch. This gives an important reference point: an untrained
model with identical logits yields **ln(V) = 5.081**. If the starting loss is much larger,
the initialization is broken.

`e^loss` is called **perplexity**: "how many options the model is choosing from on average".
For 2.6 that is ~13.5 characters instead of 161.

## Model 1: counting bigram (`CountingBigramModel`)

The most direct way: walk through the text and count how many times `b` followed `a`:

```
P(b | a) = count(a, b) / Σ_c count(a, c)
```

We add 1 to every count (smoothing) so that unseen pairs do not get
probability 0, otherwise loss = −log 0 = ∞. This is the **best possible** bigram model for
our text: **val loss 2.602**. There is no tfjs here, it is pure domain code.

## Model 2: the same bigram via gradient descent (`BigramModel`)

This is the same "what comes after what" table as in model 1, except that the numbers
are no longer taken from counting, they are **fitted**. We create a matrix `W` of size
`V × V` (25,921 numbers) and fill it with small random numbers at the start. Row `a`
holds the scores (logits) for all tokens that can come after `a`. These numbers
are the model's parameters: training will change them.

```
logits = oneHot(x) · W      // [B·T, V] · [V, V] = [B·T, V]
loss   = crossEntropy(softmax(logits), y)
```

### Why multiply by a one-hot vector

The token `x` is a number (an index), and we need its row in `W`. A **one-hot vector**
is a row of zeros with a single one at the token's index. Multiplying such a vector by a
matrix simply selects one row:

```
oneHot(b) = [0, 1, 0]

            ⎡ 0.2  1.0 -0.5 ⎤   ← row a
[0, 1, 0] · ⎢ 1.5  0.1  0.3 ⎥ = [1.5, 0.1, 0.3]   ← row b
            ⎣-0.4  0.8  0.0 ⎦   ← row c
```

So this is an ordinary table lookup written as a multiplication. Why write it that way?
Because matrix multiplication is differentiable: a gradient can flow through it and tell
us how to change `W`. In practice frameworks do a fast lookup by index and compute its
gradient themselves, with the same result. This is an **embedding** lookup, except that
here the row serves directly as the logits. In GPT the row will become a feature vector
that the following layers process.

### A tiny example: a vocabulary of 3 tokens

Say the tokens are `a`, `b`, `c`, and in the text `a` is followed by `b`. At the start,
row `a` of `W` is `[0, 0, 0]`:

| step                                     | what we get                            |
| ---------------------------------------- | -------------------------------------- |
| logits of row `a`                        | `[0, 0, 0]`                            |
| softmax                                  | `[1/3, 1/3, 1/3]`                      |
| loss for the correct `b`                 | −ln(1/3) = 1.10                        |
| gradient w.r.t. logits (`p − oneHot(y)`) | `[0.33, −0.67, 0.33]`                  |
| step `W ← W − lr·grad` (lr = 1)          | row `a` becomes `[−0.33, 0.67, −0.33]` |

The logit of the correct `b` went up, the others went down. Recomputing softmax, `b`
now has probability 0.58 and the loss is 0.54. Over many steps across the whole text,
each row adapts to what actually follows its token.

### Where training ends up

If in the text `a` is followed by `a`, `b`, `c` in the proportion 1 : 6 : 3, row `a`
converges to roughly `[0, 1.79, 1.10]`, the logarithms of the counts (ln 1, ln 6, ln 3)
up to a common constant. Softmax turns them back into probabilities 0.1, 0.6, 0.3,
exactly what model 1 would give. That is why gradient descent reaches the same ceiling
of 2.60: **model 2 is model 1 found by training instead of counting**. The payoff comes
later: the same method keeps working when a table can no longer be counted.

### Training loop (`TrainModel` + `TfjsTrainer`)

```mermaid
flowchart TD
    A["1. Take a random batch (x, y)<br/>32 windows × 64 characters"] --> B["2. forward: logits = model(x)<br/>loss = CE(logits, y)"]
    B --> C["3. backward: ∂loss/∂W for each parameter<br/>(tfjs autograd)"]
    C --> D["4. update: W ← W − lr · optimizer step"]
    D -->|repeat| A
```

Step 3 is done by autograd: tfjs records all the forward operations and walks through them in
reverse order using the chain rule. We will see exactly how this works in step 3,
by writing autograd by hand.

The **Adam** optimizer is used instead of plain `W ← W − lr·grad`: it keeps running averages
of the gradient and its square and picks the step size for each parameter separately.
It is the standard for transformers. `lr = 0.1`; for such a simple model a large value is fine.

Every 100 steps `LossEstimator` averages the loss over 20 random batches from train and from
val: the loss of a single batch is too noisy.

### Result

```
step     0: train 5.081, val 5.081
step   100: train 2.638, val 2.627  (45.5 ms/step)
step   200: train 2.630, val 2.614
...
step  1000: train 2.632, val 2.619
```

It starts at exactly ln(161) = 5.081. In ~200 steps the model reaches **2.61**, almost
the 2.602 of the counting model, and does not improve further: that is the ceiling for a bigram. Gradient
descent found on its own the same probability table that we got by counting.

Train and val loss are almost equal: the model is too small to memorize the text
(no overfitting). With larger models val will become noticeably higher than train, which is an important signal.

## Generation (`GenerateText` + `Sampler`)

Generation is **autoregressive**: the model outputs a distribution over the next token, we
pick a token, append it to the context, and repeat.

```mermaid
flowchart LR
    P["“Князь ”"] --> L[logits] --> S[softmax] --> C["picked “н”"] --> N["“Князь н”"] -->|next| L
```

How to pick a token:

- **argmax** (the most probable): deterministic, quickly falls into loops.
- **Sampling** from the distribution: the text is more varied.
- **Temperature** `T`: `softmax(logits / T)`. With `T < 1` the distribution is sharper and the model is
  more conservative. With `T > 1` it is flatter and more random. `T → 0` is argmax.
- **top-k**: keep the `k` most probable tokens and set the rest to probability 0. This cuts off
  the long tail of unlikely junk.

```
--- temperature 0.5 ---
Князь о стегого дом вни  но на боне во, и Дали о и. на зали свсть в каль пралало – сто о...

--- temperature 1 ---
Князь нито м, тобым.
-бу ко н в бык быйдей Ane, верце, гамлот, ича  елих пу. бру — фикаланеймнятки...
```

It sounds like Russian: correct letter combinations, spaces, punctuation marks. But there
are no real words, because the model remembers only one previous character. To look further
back we need the attention mechanism, which is step 4.

## Code

```
src/domain/model/LanguageModel.ts         LanguageModel and ModelTrainer interfaces
src/domain/model/CountingBigramModel.ts   counting bigram (reference)
src/domain/model/LossEstimator.ts         average loss over several batches
src/domain/generation/Sampler.ts          softmax, temperature, top-k, token selection
src/application/dataset/LoadDataset.ts    load the vocabulary, encode and split the corpus
src/application/training/TrainModel.ts    training loop with periodic evaluation
src/application/generation/GenerateText.ts  autoregressive generation
src/infrastructure/model/TfjsLanguageModel.ts  base for tfjs models: loss, inference, embed
src/infrastructure/model/BigramModel.ts   V×V table of logits
src/infrastructure/model/TfjsTrainer.ts   Adam step via autograd
src/cli/train-bigram.ts                   entry point
```

`TfjsLanguageModel` is groundwork for the future: the next model (GPT) will only need to
define `forward` (tokens → logits), while the loss, generation, and parameter counting
already exist. The generation and training-loop code works with the `LanguageModel` interface and does not
know whether the model is computed by counting or through tfjs.

## Running

```bash
npm run train-bigram   # ~50 seconds
```
