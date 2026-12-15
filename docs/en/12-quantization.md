# Step 12. int8 and int4 quantization

> **Chronology.** This step was done after steps 13 and 14 (the site shows it after them).

## How it went

At some point I caught myself wondering: Llama 3 8B weighs 32 GB in its usual form, yet people run it on laptops in about five. How? The answer is quantization: instead of exact decimal numbers, store small whole numbers plus one shared multiplier per group. It is like swapping a precise ruler for a coarser one with a clearly labelled scale.

I expected the model to get noticeably dumber. At first it did: with a single multiplier for a whole matrix, the 4-bit version simply wrecked the model, a loss of 0.16 per character. The click came when I gave every 32 neighbouring numbers their own multiplier. The loss dropped to 0.012 and the file got 6.3 times smaller. The 8-bit version was literally free, with no visible loss.

One letdown: the model did not get faster. Our library can only multiply ordinary numbers, so the weights are unpacked again on loading, and the gain is only in file size. Still, it was satisfying to watch a simple idea about groups save the quality. Now a small model can be carried around, which made me want to look at how to train it faster.

## Why

Trained weights are stored in float32: 4 bytes per number. Llama 3 8B weighs 32 GB in
float32 and 16 GB in float16. On a laptop it is run in 4-bit form, which is about 5 GB.
Quantization means replacing floating-point numbers with small integers that share a
common multiplier. It gives three benefits:

1. **Size** of the file and of memory: 4–8 times smaller.
2. **Generation speed.** For every new token all the weights must be read from memory,
   and when generating one token at a time the time goes exactly to that reading, not to
   computation. Half as many bytes means almost twice as fast.
3. It works **after training**, with no retraining.

The price is a loss of precision, and the question is how much that hurts the model.

## How it works

Symmetric quantization by the maximum absolute value (absmax), like the Q8_0 and Q4_0
formats in llama.cpp:

```
scale = max |w| / 127            (int8: integers −127..127)
q     = round(w / scale)
w'    = q · scale                (reconstructed value)
```

For int4, 7 is used instead of 127: integers −7..7, two numbers per byte.

The key decision is **how many numbers share one scale**. If there is one scale for the
whole matrix, it is fitted to the largest weight, and all the small weights are rounded
coarsely or to zero. If there is one scale per group of 32 neighboring numbers, each
group uses its own range. The cost: 4 bytes of scale per 32 numbers, that is +1 bit per
weight.

```
group weights:  0.012  −0.003  0.008 ... 0.010    max = 0.012, scale = 0.012 / 7
int4:             7      −2      5   ...   6
```

Only matrices are quantized (tensors of 1024 numbers or more). The norm coefficients stay
in float32: there are few of them, and the scale of all activations depends on them.

## Result

`npm run quantize` takes the best checkpoint (MHA, corpus from step 14), quantizes it,
and compares loss on the same 40 val batches:

| variant                    | size    | bits per weight | val per character | loss        |
| -------------------------- | ------- | --------------- | ----------------- | ----------- |
| float32                    | 9931 KB | 32.0            | 1.3187            | —           |
| int8, one scale per tensor | 2497 KB | 8.0             | 1.3192            | +0.0005     |
| int8, groups of 32         | 2807 KB | 9.0             | 1.3187            | 0.0000      |
| int4, one scale per tensor | 1258 KB | 4.1             | 1.4830            | **+0.1643** |
| int4, groups of 32         | 1568 KB | 5.1             | 1.3303            | +0.0117     |

- **int8 is free**: 3.5 times smaller, and the loss is not visible even without groups.
  256 levels are more than enough.
- **int4 without groups destroys the model**: a loss of 0.16 per character, more than the
  difference between our models from steps 8 and 14.
- **int4 with groups** is 6.3 times smaller than float32 at a loss of 0.012 per
  character. That is less than the difference between GQA and MHA in step 11. This is
  exactly why all practical 4-bit formats group the weights.

The grouped variants are saved: `data/checkpoints/gpt-bpe-int8` and `-int4`. Generating
from them:

```bash
npm run generate -- "Князь" 0.8 200 0.95 --int4
```

The texts of all three variants with the same seed come out different: the slightest
difference in logits changes the chosen token, and the continuation diverges from there.
You should compare loss, not individual texts.

## And speed?

Generation in all variants runs at ~3.4 ms per token. There is no speedup, and that is
expected. tfjs can only multiply float32, so on loading the weights are unpacked back to
float32. We gain only file size.

To gain speed you need kernels that multiply directly by the packed int4 weights and
unpack them in processor registers, as in llama.cpp, MLX or bitsandbytes. Then 6 times
fewer bytes are read from memory. But all of our model's weights (10 MB) already fit in
the processor cache, and the time goes to tfjs per-operation overhead. The gain shows up
on gigabyte-sized models, where generation is bound by memory reads.

## What we did not do

- **Activation quantization** (int8 × int8 matrix multiplications, as in TensorRT): the
  ranges have to be calibrated on example data.
- **Smart quantization** (GPTQ, AWQ): chooses the rounding so that the error at the
  layer's output is minimal, rather than the error of each weight. Needed for 3 and 2
  bits.
- **Quantization-aware training** (QAT): the model learns from the very start to be
  robust to rounding.

## Code

```
src/domain/quantization/Quantizer.ts              group-wise absmax, int4 packing
src/domain/quantization/QuantizedModel.ts         which tensors to quantize, size
src/infrastructure/quantization/FileQuantizedModelRepository.ts   model.json + weights.bin
src/cli/quantize.ts                               variant comparison, saving, samples
src/cli/gptFiles.ts                               loadBestGpt(kind, bits)
src/cli/generate.ts                               -- --int8 / --int4
```
