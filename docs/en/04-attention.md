# Step 4. Self-attention: a single attention head

## How it went

What annoyed me about the bigram was that after "пр" and after just "р" it predicted the same thing, even though in the first case a vowel almost surely comes next. It needed to look back, so I took on attention, the central idea of transformers.

Imagine every letter asks "what do I need?", and each earlier letter answers "here is what I have". The better the question fits the answer, the more attention the letter pays to that spot. I also forbade peeking into the future, otherwise the task becomes far too easy.

The result first disappointed me a little: an error of 2.50 against 2.60 for the bigram, a modest gain. So I printed a map of attention to see where the head was looking, and things fell into place. It was looking at itself almost all the time. Its output was the only road to the answer, so it had to carry the current letter along instead of searching for context.

It is nice when a failure points so clearly to the next move. Let the current letter bypass attention, and add several heads so they can look in different places. I also noticed the price: a step got about three times slower, because attention grows quadratically with the length of the context.

## The problem with the bigram

A bigram sees only the current character. After "пр" and after "р" it predicts the same thing,
even though in the first case a vowel is almost certainly next. To take context into account, every
position must be able to **gather information from the previous positions**. How exactly to gather it
is decided by the attention mechanism, the main idea of the transformer (the paper "Attention Is
All You Need", 2017).

## Step 0: just average the past

The simplest way to mix in context: for position `t`, take the mean of the vectors at positions
`0..t`. This is a multiplication by a lower-triangular weight matrix:

```
       0    1    2    3
t=0  [1.0  0    0    0  ]
t=1  [0.5  0.5  0    0  ]
t=2  [0.33 0.33 0.33 0  ]
t=3  [0.25 0.25 0.25 0.25]
```

The zeros above the diagonal forbid looking into the future: during training the model predicts
character `t+1`, and if it could see it, the task would become trivial. This is called the
**causal mask**.

The drawback: all past characters weigh the same. But we need the weights to depend on
the content: after "пр" the last two letters matter more than the start of the string.

## Query, Key, Value

Self-attention makes the weights **data-dependent**. Each position produces three vectors
(linear projections of its embedding `x`):

- **query** `q = x·Wq`: "what I am looking for";
- **key** `k = x·Wk`: "what I contain";
- **value** `v = x·Wv`: "what I will give if someone looks at me".

Position `i` compares its query with the key of every past position `j` using a dot
product. The larger `q_i · k_j`, the more `i` is "interested" in `j`:

```
scores  = q · kᵀ / √H                 [T, T]
weights = softmax(scores + mask)      each row sums to 1, future = 0
out     = weights · v                 [T, H]
```

The mask here is additive: above the diagonal we add −10⁹, and after softmax that becomes 0.

### Why divide by √H

If the components of `q` and `k` are on the order of 1, their dot product of `H` terms has a
spread on the order of `√H`. Large scores make softmax almost one-hot: all the mass is on a single
element, the gradients of the others vanish, and training slows down. Dividing by `√H` brings the
scores back to a scale of ~1. This is the "scaled" in scaled dot-product attention.

### Why "self"

Q, K and V come from the same sequence: the text looks at itself. In
translators there is cross-attention, where the query comes from one text and the keys and values from
another. GPT uses only self-attention with a causal mask ("decoder-only").

## Positional embeddings

Attention by itself does not know order: if you permute the characters, the weights simply
permute along with them. For language, order matters ("кот" and "ток"). So we add a **position
embedding** to the character embedding, a separate learnable vector for each position
`0..T−1`:

```
x = tokenEmbedding[id] + positionEmbedding[t]
```

This is the simplest variant, as in GPT-2. In step 6 we will look at its drawbacks and replace it with RoPE,
as in Llama.

## The whole model

```mermaid
flowchart TD
    ids["ids [B, T]"] --> E["x = embed(ids) + pos<br/>[B, T, C], C = 64"]
    E --> QKV["q, k, v = x·Wq, x·Wk, x·Wv<br/>[B, T, H], H = 64"]
    QKV --> W["weights = softmax(q·kᵀ/√H + mask)<br/>[B, T, T]"]
    W --> O["out = weights · v<br/>[B, T, H]"]
    O --> LG["logits = out · Wout<br/>[B, T, V]"]
```

36,992 parameters, context of 64 characters. The loss, training, and generation are taken entirely from
step 2: the new model only implements `forward` in `TfjsLanguageModel`.

## Result

```
[single-head self-attention] context 64, C = 64, head 64, 36 992 parameters
step     0: train 5.081, val 5.081
step   250: train 2.850, val 2.826  (133.1 ms/step)
step   500: train 2.639, val 2.615
step  1000: train 2.546, val 2.546
step  1500: train 2.537, val 2.539
step  2000: train 2.514, val 2.503
```

Val loss **2.50**, while the bigram ceiling is 2.60: for the first time the model benefits from context.
The improvement is modest so far, and the reason is clearly visible in the attention weights.

### Where the head looks

After training, `npm run train-attention` prints the weights for the string "Мой дядя самых честных
правил" (row = the position that is looking; dark cell = large weight):

```
    Мой␣дядя␣самых␣честных␣правил
 М  █                               М@0 100%
 о  ░▓                              о@1 68%, М@0 32%
 й  ░ ▒                             й@2 59%, М@0 36%
 ␣     █                            ␣@3 96%
 д      █                           д@4 87%, ␣@3 12%
 я    ░  ▒                          я@5 52%, й@2 23%
 ...
 н                    ░▒            н@19 59%, т@18 37%
 р                         ▒░       п@23 54%, р@24 34%
```

The head mostly looks **at itself**, with a small admixture of previous characters. This is
logical: in our model the head's output is the only path to the logits, so it has to
spend attention on "carrying through" the current character, without which prediction is
impossible. Little is left for context.

This points directly to the next step. A **residual connection** (`x + attention(x)`) will carry the
current character around the attention, freeing the head to look for context. And
**multiple heads** will be able to look at different places at once: one at the previous
letter, another at the start of the word.

### Generation

```
--- temperature 0.5 ---
Князь окой овост сто ома но перазал дожи на ом полоне и восто сто в ми сену поло это...
```

Short plausible pieces have appeared ("перазал", "полоне", "это"), but there are still almost
no real words.

## The cost of context

~140 ms per step versus ~45 for the bigram. The attention matrix has size `T × T`, so
the cost grows **quadratically** with context length. This is the main limitation of
transformers, and the KV cache (step 9) and all the long-context tricks of
large models are tied to it.

## Code

```
src/infrastructure/model/SingleHeadAttentionModel.ts   model: embeddings, Q/K/V, mask, attentionWeights
src/cli/train-attention.ts                             training, generation, attention map
```

The tests check the output shape, the starting loss ≈ ln V, causality (future weights equal 0,
the prediction at position `t` does not change with characters after `t`), the row sums of the weights, training
on a task the bigram cannot solve, and the absence of tensor leaks.

## Running

```bash
npm run train-attention   # ~5 minutes
```
