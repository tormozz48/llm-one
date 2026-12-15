---
term: 'Quantization'
short: 'Replacing float32 with small integers sharing a scale.'
---

## In plain words

Quantisation is a "simplification" of the model's numbers. Instead of storing each number with high precision, we round it to the nearest of a small set of values and remember a shared multiplier. The model file becomes several times smaller and loads faster.

The price is a small loss of precision, so it is important to check that the model still works well after the simplification.

## A real-life example

It is like saving a photograph with fewer colours. The picture takes much less space, and for most purposes it looks almost the same as the original.

## Technically

scale = max|w| / 127 (or 7 for int4), q = round(w / scale). What matters is how many weights share one scale: groups of 32 make int4 usable (loss 0.012 instead of 0.164 per character).

## In science and AI more broadly

The word comes from physics and signal processing, where "to quantise" means to replace a smoothly changing quantity with a set of discrete steps. This is how analogue sound is turned into digital, and a photograph is saved with a limited number of shades.

In neural networks the idea is to store the numbers inside the model with fewer bits. Models are usually robust to small roundings, so quantisation often reduces size two to eight times with little loss of quality. Thanks to this, large models can run on ordinary laptops and phones.

Caveats: strong compression can noticeably hurt the result, especially in small models, where every number matters more. That is why quality after quantisation should always be checked rather than taken on trust.
