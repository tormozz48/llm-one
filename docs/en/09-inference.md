# Step 9. Inference: KV cache and top-p

## How it went

Once the model was finally trained, it bothered me how wastefully it wrote text. To produce the hundredth token, it re-read all the previous 99 again, although it had already worked everything out about them on the previous step. It is like re-reading a book from page one every time you want to write the next word.

The fix is called a KV cache: the keys and values of past tokens can be computed once and kept, like a set of study notes. The trickiest part was shifting positions and the mask carefully, but a test showed the cached result matches a full recomputation almost to the last digit. And at 256 tokens the time per token fell from 44.4 to 2.9 milliseconds, a 15-fold speedup. The cache costs little on our model, around 800 KB.

Then I ran into a different problem: if you always pick the most likely word, the text loops ("I cannot say that I cannot say..."). Random picking, on the other hand, sometimes drags nonsense out of the long tail of rare tokens. Top-p helped: at every step you keep just as many options as it takes to collect the chosen share of probability. Where the model is sure, one token remains; where it doubts, hundreds do.

Generation became fast and pleasant, and I could go back to the model itself.

The model is trained, and now it needs to be **used** quickly and well. This step covers
two techniques found in any text generation system: the KV cache speeds up generation, and
top-p (nucleus sampling) improves the choice of the next token.

## KV cache

### The problem

Generation is autoregressive: the model predicts one token, appends it to the text, and
runs again on the whole text. To get token number 100, the model reprocesses all 99
previous ones, even though everything for them was already computed on the previous step.
The work per token grows with the length of the text, and over the whole text it grows
quadratically.

### What can be remembered

Let us see what inside attention depends on past tokens. For position `t`:

```
q_t = x_t · W_q             query of the new token
k_1..k_t, v_1..v_t          keys and values of all tokens up to and including t
out_t = softmax(q_t · K^T / √d) · V
```

The key `k_i` and value `v_i` of token `i` depend only on tokens `1..i`: the mask forbids
looking ahead, so the arrival of new tokens does not change them. This means they can be
computed once and **stored**. This is the KV cache: for each layer, the key and value
tensors of all tokens read so far, `[1, heads, length, headSize]`.

A new token then costs one position of work:

1. the embedding of the new token only;
2. in each layer, `q, k, v` only for it; `k` and `v` are appended to the cache;
3. the new token's query is compared with **all** the keys in the cache;
4. the output layer is computed only for the last position.

### Positions

The new token is not at position 0 but at position `cache length`. That is why `offset`
appeared in the code: for learned positions (GPT-2), the table row `offset` is taken, and
RoPE rotates `q` and `k` by the angle `(offset + t)·θ`. The mask shifts too: query `i` sees
keys `j ≤ offset + i`.

```
causalMask(2, offset 3):      keys  0 1 2 3 4
  query 0 (position 3)              ✓ ✓ ✓ ✓ ·
  query 1 (position 4)              ✓ ✓ ✓ ✓ ✓
```

This way the cached pass mathematically matches the full one. A test compares the logits
after every step for both kinds of positions (discrepancy < 1e-5).

### When the context is full

The cache cannot be longer than the model's context (128 tokens). Without a cache, we
simply took the last 128 tokens at each step. With a cache this is not possible: all the
tokens' positions would shift, and the cache would become wrong. We do what many simple
implementations do: when the cache is full, it is rebuilt from the last half of the text
(64 tokens), and generation continues. This is one full rebuild over 64 tokens instead of
64 full passes.

### Result

`npm run bench-inference`: the same text (greedy choice) with and without the cache, time
per token (Apple M1, WASM, single thread):

| tokens | no cache | with cache | speedup |
| ------ | -------- | ---------- | ------- |
| 32     | 9.8 ms   | 2.9 ms     | 3.4×    |
| 64     | 15.6 ms  | 3.8 ms     | 4.1×    |
| 128    | 29.3 ms  | 3.0 ms     | 9.6×    |
| 256    | 44.4 ms  | 2.9 ms     | 15.1×   |

Without the cache the time per token grows with the text length; with the cache it is
almost constant. At 256 tokens the cache gives **15×**. For large models with a long
context the difference is even bigger, and without a KV cache, generation in ChatGPT or
Llama would be impossible.

The price is memory: 2 tensors per layer. For us that is 4 layers × 2 × 128 × 192 numbers,
~800 KB. For Llama-2 70B with a 4096 context it is already gigabytes per request. This is
why grouped-query attention (several heads share one `k, v`) and cache quantization
appeared.

## Top-p (nucleus sampling)

Greedy choice (always the most probable token) quickly gets stuck in a loop. Here is what
the benchmark produced:

```
Князь, и я не могу понять, что я не могу сказать, что я не могу сказать, что я не могу…
```

So the token is **chosen randomly** according to the model's probabilities. But a
vocabulary of 4000 tokens has a long tail: thousands of tokens with tiny probability that
together add up to a noticeable share. Sometimes something meaningless drops out of the
tail, and the text breaks.

Before, we had **top-k**: keep the k most probable. Its weakness is that k is constant.
After "Князь Андрей" there are many reasonable continuations, while after "Наташ" it is
almost certainly "а". A single k either cuts off good options or leaves junk.

**Top-p** (Holtzman et al., 2019) picks k itself at every step: tokens are sorted by
probability and taken until their sum reaches p. The rest are zeroed out, and the remaining
ones are renormalized.

```
probabilities: 0.64  0.24  0.09  0.03
p = 0.85:      0.64 + 0.24 = 0.88 ≥ 0.85  →  take 2 tokens: 0.73, 0.27
```

How much the nucleus varies on our model (a phrase of 20 tokens, temperature 0.8):

| p    | tokens in nucleus: min | median | max |
| ---- | ---------------------- | ------ | --- |
| 0.5  | 1                      | 2      | 20  |
| 0.9  | 1                      | 13     | 232 |
| 0.95 | 1                      | 48     | 446 |

Where the model is confident, 1 token remains; where it is unsure, hundreds. The defaults
are now temperature 0.8 and top-p 0.95, as often set in APIs.

```
$ npm run generate -- "Князь Андрей"
```

## Code

```
src/domain/model/LanguageModel.ts           InferenceSession, CachingLanguageModel
src/application/generation/GenerateText.ts  generation with cache (prefill, per token, rebuild)
src/infrastructure/model/layers/MultiHeadAttention.ts  attendCached, shifted mask
src/infrastructure/model/layers/RotaryEmbedding.ts     apply(x, offset)
src/infrastructure/model/GptModel.ts        forwardCached, GptSession
src/domain/generation/Sampler.ts            topP
src/cli/bench-inference.ts                  speedup measurement
```

## Running

```bash
npm run bench-inference                          # with and without cache, ~1 min
npm run generate -- "Князь Андрей" 0.8 200 0.95  # prompt, temperature, tokens, top-p
```
