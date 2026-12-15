# Step 22. Network shape at the same parameter count

## How it went

After tuning the settings, one question kept nagging me: is the network itself even built the right way? The same two and a half million parameters can be assembled in different ways, like the same pile of bricks turned into a tall tower or a low wide house. Many thin layers, where the text is processed step by step, or a few wide ones, where each word is described more richly.

I tested four shapes with the same budget. I expected one of them to be noticeably better, and I waited for it with interest. But the winner was the one I already had, 4 layers of 192. The deep 8-layer network was both worse and 60% slower: layers are computed one after another, and tiny matrices load the graphics card poorly. Three layers lost slightly, by 0.005: three processing steps are already a bit too few.

It was slightly disappointing that the idea gave no gain, but the result is useful. It says the model is already close to the best layout for its size, and shuffling the bricks further is pointless. The only thing left is to let it learn for longer, and that is exactly what I did in the next step.

## The idea

The same ~2.5M parameters can be laid out in different ways: many thin layers or a few wide
ones. Each layer is one more step of "processing" the text (depth); the width C is how many
features each token carries. A block costs about 12·C² parameters (attention 4C², SwiGLU
8C²), and the embedding table costs V·C: with a vocabulary of 4000 and C = 192 that is 768K,
almost a third of the model.

Scaling-law research (Kaplan et al., 2020) showed that over a wide range the shape affects
loss only weakly, while for very small models the difference is more noticeable. Let us check
on ours.

`npm run train-gpt -- layers=N embed=N heads=N`. The number of heads is chosen so that the
head size is 32 (for 3 × 208 it is 26); everything else as in the step-21 baseline: 3000
steps, LR 4e-3.

## Result

Loss per character, `npm run evaluate`:

| shape                                  | parameters | ms/step | literature | Wikipedia | overall    | EMA, overall |
| -------------------------------------- | ---------- | ------- | ---------- | --------- | ---------- | ------------ |
| 3 layers × 208, 8 heads                | 2,433,392  | 239     | 1.4447     | 1.2910    | 1.3153     | 1.3118       |
| **4 layers × 192, 6 heads (baseline)** | 2,542,272  | 240     | 1.4383     | 1.2863    | **1.3104** | **1.3064**   |
| 6 layers × 160, 5 heads                | 2,550,560  | 278     | 1.4453     | 1.2924    | 1.3166     | 1.3138       |
| 8 layers × 144, 6 heads                | 2,573,712  | 383     | 1.4528     | 1.2980    | 1.3225     | 1.3189       |

**The current shape is the best.** Both sides of it are worse:

- **Deeper and narrower** is worse and slower. Layers are computed sequentially, and small
  matrices load the GPU poorly: 8 layers take 60% longer at the same parameter count. A deep
  network also needs more steps to "open up": in 3000 steps the wide one learns faster.
- **Wider and shallower**: 3 layers lose by 0.005, although they match the baseline in speed.
  Three processing steps are already too few.

A smaller vocabulary (the second half of the step-22 plan) was not tested: it requires a new
tokenizer and re-encoding the corpus, and the network shape has already shown that the model
is close to the optimum for its size. A smaller vocabulary would also produce more tokens for
the same text, so fewer characters would fit into the 128 context.

## Conclusion

We keep 4 layers × 192. Redistributing parameters at this budget gives no gain; the main
thing left is more training steps (step 23).

## Code

```
src/cli/train-gpt.ts   -- layers= embed= heads= (kvHeads defaults to heads)
```
