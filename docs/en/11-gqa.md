# Step 11. Grouped-query attention

> **Chronology.** This step was done after steps 13 and 14 (the site shows it after them).

## How it went

What caught me was a single number. Our model keeps a cache (its notebook of everything it has already read, so it does not recompute it for every new word) of just 768 KB. For Llama 2 70B the same notebook is 10.7 GB per reader, and a server for 16 users holds 170 GB, more than the model itself. I wanted to know how people deal with that.

It turns out each attention head (picture several attentive readers going through the same text) normally keeps its own set of notes, even though the notes largely duplicate each other. In grouped-query attention the heads are split into groups, and each group shares one stack. The annoying part came first: I copied the notes with tile, and training on the GPU crashed, because tfjs has no gradient for that. I had to find a way to multiply without copying.

The outcome was honest and a bit modest. The cache shrank 3 and 6 times, quality slipped by 0.01 to 0.02, and speed did not change, because our small model does not spend its time reading memory. So I left ordinary attention as the default. But now I see why big models need this trick, and I got curious what else can be squeezed without losing meaning.

## Why

During generation the model stores the keys and values of all tokens read so far (KV
cache, step 9). Its size:

```
2 (k and v) × layers × heads × head size × context length × bytes per number
```

For us that is 2 × 4 × 6 × 32 × 128 × 4 bytes = 768 KB, a trifle. But for Llama 2 70B
(80 layers, 64 heads of 128, context 4096, float16) it is **10.7 GB per sequence**. A
server that handles 16 users at once holds 170 GB of cache, more than the model itself.
In addition, when each token is generated the whole cache is read from memory, so speed
is limited by memory bandwidth, not by computation.

## The idea

In ordinary multi-head attention (MHA) every head has its own q, k and v. The
observation: the keys and values of different heads largely duplicate each other, and
mostly the queries need to be different.

- **Multi-query attention** (MQA, Shazeer 2019): one k/v pair for all heads. The cache
  is `heads` times smaller, but quality drops noticeably.
- **Grouped-query attention** (GQA, Ainslie et al. 2023): heads are split into groups,
  and each group has one k/v pair. An intermediate option: Llama 2 70B, Llama 3 and
  Mistral use 8 k/v heads for 32–64 query heads.

```
MHA, 6 heads:      q1 q2 q3 q4 q5 q6        GQA, 2 groups:   q1 q2 q3 | q4 q5 q6
                   k1 k2 k3 k4 k5 k6                            k1    |    k2
                   v1 v2 v3 v4 v5 v6                            v1    |    v2
```

For Llama 2 70B: 8 k/v heads instead of 64, cache 1.3 GB instead of 10.7.

## How it is done

The `kvHeads` parameter of `MultiHeadAttention` (and `GptSettings`,
`config.gpt.kvHeads`, `npm run train-gpt -- kv=2`):

- The `qkv` matrix is now `[C, C + 2 · kvHeads · headSize]`: q for all heads, k and v
  only for `kvHeads`. With `kvHeads = heads` it is the same as before, `[C, 3C]`, so old
  checkpoints load unchanged.
- Only `kvHeads` heads go into the cache.
- How do you multiply 6 query heads by 2 key heads? You could copy each k/v head 3 times
  (`tile`), but that wastes memory and time. Instead, the queries of a group are stacked
  one under another: `q [B, 6, T, hs]` → `[B, 2, 3·T, hs]`. Now each group is multiplied
  by its single k/v head with one `matMul`. The causal mask is repeated 3 times along the
  rows. The result is turned back into `[B, 6, T, hs]`.

A test checks that GQA with one k/v head gives exactly the same as MHA whose head weights
are copied into all heads. That is the definition of GQA.

The first version copied k/v with `tile` on a 5-dimensional tensor. tfjs has no gradient
for rank-5 `tile`, and training on the GPU crashed. The WebGPU test now covers GQA too.

## Result

The same model (6 query heads), the corpus from step 14, 3000 steps. Loss is measured on
the same 40 val batches:

| k/v heads | parameters | val per character | KV cache (128 tokens) | cached generation, 256 tokens |
| --------- | ---------- | ----------------- | --------------------- | ----------------------------- |
| 6 (MHA)   | 2 542 272  | 1.326             | 768 KB                | 3.4 ms/token                  |
| 2 (GQA)   | 2 344 640  | 1.343             | 256 KB                | 3.0 ms/token                  |
| 1 (MQA)   | 2 295 232  | 1.336             | 128 KB                | 3.1 ms/token                  |

- The cache shrank by 3x and 6x, as it should.
- Loss is worse by 0.01–0.02 per character. The difference between GQA and MQA is within
  the noise of a single run.
- Generation and training speed (~235 ms/step) did not change: our model's cache is tiny,
  and the time goes to tfjs per-operation overhead, not to reading memory.

Conclusion: GQA is a tool for large models and long contexts, where the cache takes
gigabytes. For our model there is no gain, so the default stays `kvHeads: 6` (ordinary
MHA). It can be enabled with `npm run train-gpt -- kv=2`.

## Code

```
src/infrastructure/model/layers/MultiHeadAttention.ts  kvHeads, project(), grouped()
src/infrastructure/model/layers/TransformerBlock.ts    BlockOptions.kvHeads
src/infrastructure/model/GptModel.ts                   GptSettings.kvHeads
src/cli/train-gpt.ts                                   -- kv=N
src/cli/bench-inference.ts                             KV cache size in the header
```
