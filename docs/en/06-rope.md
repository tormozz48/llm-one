# Step 6. RoPE: positions via rotation

## How it went

What bothered me was how my model learned the order of letters. Every position got its own learned vector, like a coat-check ticket, and the model had to memorize separately that positions 57 and 55 resemble positions 12 and 10. For position 129 there simply was no ticket. For language, what matters is "two letters earlier", not "position 57".

The fix I found is called RoPE, and I liked how simple it is: instead of adding a position, you use it to rotate the vectors inside attention, a bit like the hands of a clock. When both vectors are rotated, only the difference between positions survives the comparison, and the absolute numbers cancel out. A test confirmed it: the score for the pair of positions (5, 2) matched the score for (9, 6).

I ran the same experiment as before, changing only the positions, and RoPE learned faster: by the end the validation error was 1.534 against 1.573, and the model had 24,576 fewer parameters. A step got a bit slower, about 280 milliseconds instead of 240. I also noticed a warning sign: for the first time the error on training text (1.495) pulled away from the validation one, so the model had started to memorize a little. That suggested it was time to teach it more seriously.

## What is wrong with learned positions

So far the model learned the order of characters from **learned position embeddings**: a
position vector `positionEmbedding[t]` was added to the character vector (as in GPT-2).
This approach has three drawbacks.

1. **Absolute rather than relative positions.** For language, what matters is "this letter
   stands 2 positions earlier", not "this letter is at position 57". The model has to
   learn separately that the pair (57, 55) is similar to the pair (12, 10).
2. **No generalization beyond the training range.** There is simply no vector for position
   129, and positions that were rarely seen are trained worse.
3. **Position is mixed with content.** The position vector is added to the character vector
   and then passes through all the layers, taking up part of the "room" in the embedding.

## The idea of RoPE

RoPE (Rotary Position Embedding, Su et al., 2021) is used in Llama, Mistral, Qwen and most
modern open models. The position is not added to the token but **rotates** the query and
key vectors inside attention.

Take a pair of coordinates in the vector `q` and treat it as a point on a plane. At
position `m`, rotate it by the angle `m·θ`. Rotate the key `k` at position `n` by `n·θ`.
The dot product of two vectors depends only on their lengths and the angle between them,
so:

```
⟨rotate(q, m·θ), rotate(k, n·θ)⟩ = ⟨q, rotate(k, (n − m)·θ)⟩
```

Only the **position difference** `m − n` enters the score. Absolute positions cancel out,
and attention itself becomes relative. The test `makes q·k depend only on the
distance between positions` checks exactly this: the score for the position pair (5, 2)
equals the score for (9, 6).

## Different frequencies

A head vector of size `d` is cut into `d/2` pairs, and each pair has its own rotation
speed:

```
θ_i = 10000^(−2i/d),   i = 0 … d/2 − 1
```

The first pairs rotate fast (θ_0 = 1 radian per position) and distinguish neighboring
characters. The last ones rotate very slowly and change noticeably only over distances of
hundreds and thousands of positions. It is like the hands of a clock: the second, minute,
and hour hands together specify the time unambiguously.

## Implementation

Rotating a pair `(a, b)` by the angle φ gives `(a·cos φ − b·sin φ, a·sin φ + b·cos φ)`.
For the whole vector at once, the "rotate half" trick is used (as in Hugging Face Llama):
pairs are formed from coordinates `i` and `i + d/2`, and then

```
rope(x) = x · cos + rotate_half(x) · sin,    rotate_half(x1, x2) = (−x2, x1)
```

where `cos` and `sin` are precomputed `[T, d]` tables. This is three elementwise
operations and one concatenation, and they work on any backend, including the GPU.

```
src/infrastructure/model/layers/RotaryEmbedding.ts   cos/sin tables, apply(x)
src/infrastructure/model/layers/MultiHeadAttention.ts q, k = rope(q), rope(k) before scores
src/infrastructure/model/GptModel.ts                  positional: 'learned' | 'rope'
```

With RoPE the model has **no learned parameters for positions**: the
`positionEmbedding [T, C]` table disappears. Values (`v`) are not rotated: position is
needed to decide _where_ to look, not what to take.

## Result

The same model as in step 5.2 (4 blocks × 6 heads, C = 192, context 128), the same seed and
the same 3000 steps. Only the positions differ:

| step | learned positions (5.2), val | RoPE, val |
| ---- | ---------------------------- | --------- |
| 500  | 2.200                        | **1.974** |
| 1000 | 1.873                        | **1.745** |
| 1500 | 1.738                        | **1.636** |
| 2000 | 1.649                        | **1.581** |
| 2500 | 1.584                        | **1.534** |
| 3000 | 1.573                        | **1.534** |

- RoPE **learns faster**: by step 500 it is where learned positions would be at about
  step 800, and by the end it wins by 0.04 in val loss.
- It has 24,576 fewer parameters (1,841,825 versus 1,866,401): no position table is needed.
- A step is slightly more expensive (~280 ms versus ~240): rotating q and k adds a few
  operations in every layer.
- At the end train is 1.495 and val is 1.534: a gap appears for the first time, and the
  model starts to memorize the training texts a little.

```
--- temperature 0.5 ---
Князь Андрей Петрович по предании мальчика в политической последнее и присутствие.
Совершения этого поставило он лет дома, и на продолжали в гостиную и отвечали на меня...
```

Why RoPE helps even on a small model: relative position is built into attention itself. A
head that looks "2 characters back" does not need to learn this rule separately for each of
the 128 positions: the same rule works everywhere.

## Running

```bash
npm run train-gpt              # RoPE (config.gpt.positional)
npm run train-gpt -- learned   # learned positions, for comparison
```
