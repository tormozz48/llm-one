# Step 10. Llama-style details: RMSNorm, SwiGLU, weight tying

## How it went

My model was built like GPT-2 from 2019, and I got curious how it differs from modern models like Llama. It turned out the skeleton is almost the same and the differences are in the details, so I decided to swap three of them, one by one.

The first, RMSNorm, simply drops the subtraction of the mean from normalization: the authors showed that it is the scaling that stabilizes training. The second, SwiGLU, puts "gates" into the block: one part proposes values and another decides how much of each to let through. Amusingly, the author of that idea wrote quite honestly that its success should be credited to "divine benevolence". The third, weight tying, uses the same table both for reading tokens in and for choosing the next one out.

The first two swaps gave a small but steady gain: 1.254 against 1.266 at every stage of training. The third removed 23% of the parameters, from 3.32 to 2.54 million, and sped a step up from roughly 390 to 300 milliseconds, while quality barely slipped: 1.270. I keep the caveat in mind: each variant was trained once, and a difference of 0.01 is close to noise, so it should be read as "no worse", not as exact numbers.

In the end I kept the full Llama style: the model became smaller and faster, with text of the same quality.

Our GPT is built like GPT-2 (2019). Models from 2023–2025 (Llama, Mistral, Qwen,
Gemma) share the same skeleton: embeddings, "attention + MLP" blocks with residual
connections and normalization, and an output layer. The details differ. We already did
RoPE (step 6). This step covers the three remaining ones, and each of them changes one
line in the formulas.

## RMSNorm instead of LayerNorm

LayerNorm brings the vector at each position to mean 0 and variance 1, then multiplies
by a learned `γ` and shifts by `β`:

```
LayerNorm(x) = (x − mean(x)) / sqrt(var(x) + ε) · γ + β
RMSNorm(x)   =  x            / sqrt(mean(x²) + ε) · γ
```

RMSNorm (Zhang & Sennrich, 2019) removes the centering and the shift `β`. All that is
left is dividing by the "average length" of the vector (root mean square). The authors
showed that it is the scaling that stabilizes training, while subtracting the mean adds
almost nothing. There are fewer operations, half as many parameters (only `γ`), and the
same quality. For us the speedup is barely noticeable: normalization takes a small share
of a step. For large models on a GPU it is a few percent of the time.

## SwiGLU instead of GELU

The MLP in a GPT-2 block is `C → 4C → GELU → C`, two matrices. SwiGLU (Shazeer, 2020)
adds a third one and turns it into a **gate**:

```
GELU-MLP:  y = down( gelu(up(x)) )
SwiGLU:    y = down( silu(gate(x)) ⊙ up(x) ),   silu(z) = z · sigmoid(z)
```

`up(x)` proposes values, and `silu(gate(x))` decides for each of them how much to let
through: near 0 means closed, near 1 and above means pass. The gate depends on the
input, so the layer can express products of features ("A and B together"), not just
their sum. Why this works better has not been strictly explained. In the paper, Shazeer
wrote that the success should be attributed to "divine benevolence". But empirically the
gain is consistent, and SwiGLU is used in almost all modern models.

There are three matrices instead of two, so the hidden size is `8C/3` instead of `4C`:
the number of parameters stays the same. For us `8 · 192 / 3 = 512` (Llama rounds up to
a multiple of 64 or 256). As in Llama, these layers have no bias.

## Weight tying

The first and last matrices of the model are similar in meaning. The embedding
`E [V, C]` turns a token into a vector, and the output layer `W [C, V]` turns a vector
into token scores. Tying (Press & Wolf, 2017) uses the same matrix for the output:
`logits = h · Eᵀ`. The score of a token is the dot product of the hidden state with that
token's embedding: "how similar this is to what should come next".

This saves `V × C` parameters. For us the vocabulary is 4000 × 192 = 768 thousand,
almost a third of the model. The gradient to the embedding now arrives from two sides,
so rare tokens are trained better. GPT-2 and small models (Gemma, Llama 3.2 1B/3B) use
tying. Large ones (Llama 2, Llama 3 8B and up) do not: there the embeddings are a small
share of the parameters, and a separate matrix is slightly better.

## Result

The same model and training as in step 8 (BPE, 4 blocks, C = 192, RoPE, AdamW, 3000
steps). Loss per character:

| step        | GPT-2 style (step 8) | RMSNorm + SwiGLU | + weight tying |
| ----------- | -------------------- | ---------------- | -------------- |
| 500         | 1.526                | **1.496**        | 1.514          |
| 1000        | 1.416                | **1.393**        | 1.410          |
| 1500        | 1.334                | **1.311**        | 1.331          |
| 2000        | 1.300                | **1.283**        | 1.304          |
| 2500        | 1.281                | **1.267**        | 1.284          |
| 3000        | 1.266                | **1.254**        | 1.270          |
| parameters  | 3.32 M               | 3.31 M           | **2.54 M**     |
| ms per step | ~390                 | ~350             | **~300**       |

- **RMSNorm + SwiGLU** with the same number of parameters is better at every stage:
  1.254 versus 1.266. The difference is small but steady throughout training.
- **Weight tying** removed 23% of the parameters and sped up the step (a smaller matrix
  for the gradient and AdamW), while quality returned to the level of step 8: 1.270
  versus 1.266. For a model this small the conclusion is two-sided: tying pays off per
  parameter, but in absolute quality it loses slightly to a separate matrix. That is
  exactly why large models dropped it.
- Each variant was trained once with one seed. A difference of 0.01 is close to noise,
  so the conclusions should be read as "not worse", not as exact numbers.

We kept the full Llama style with tying as the default: the model is smaller and faster,
and the text is of the same quality.

```
$ npm run generate -- "Князь"
```

## Code

```
src/infrastructure/model/layers/RmsNorm.ts        RMSNorm
src/infrastructure/model/layers/Norm.ts           Norm interface, createNorm('layer' | 'rms')
src/infrastructure/model/layers/FeedForward.ts    SwiGluFeedForward, createFeedForward
src/infrastructure/model/layers/Linear.ts         layer without bias
src/infrastructure/model/GptModel.ts              norm, feedForward, tieEmbeddings
```

## Running

```bash
npm run train-gpt              # Llama style: RMSNorm, SwiGLU, tying
npm run train-gpt -- untied    # RMSNorm and SwiGLU with a separate output layer
npm run train-gpt -- gpt2      # LayerNorm, GELU, separate output layer (as in step 8)
```
