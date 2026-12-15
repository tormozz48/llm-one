# llm-one

A small GPT-style language model for Russian text generation, built step by step
in TypeScript on Node.js. This is a learning project: the goal is to understand
how modern language models work, from predicting the next character to training
a transformer and generating text efficiently.

Tokenizers, model architecture, a scalar autograd engine, the optimizer, sampling,
and checkpoint handling are implemented in the project. TensorFlow.js provides
tensor operations and automatic differentiation for the tensor-based models,
with WASM for CPU execution and WebGPU for GPU training.

Read the illustrated walkthrough, experiment results, generated samples, and glossary
on the project website:

- [English](https://tormozz48.github.io/llm-one/en/)
- [Русский](https://tormozz48.github.io/llm-one/ru/)

## Implemented stages

- **Data and tokenization:** Russian literature and Wikipedia corpus, character and
  BPE tokenizers, train/validation splits, and batch sampling.
- **First models:** counting and gradient-based bigrams, softmax, cross-entropy,
  and a scalar autograd engine with a small MLP.
- **Transformers:** causal self-attention, multi-head attention, residual connections,
  feed-forward layers, normalization, and a GPT model with learned positions or RoPE.
- **Training:** worker-thread parallelism, WebGPU acceleration, profiling, AdamW,
  warmup and cosine learning-rate decay, gradient clipping, resumable checkpoints,
  and exponential moving averages of weights.
- **Modern architecture and inference:** RMSNorm, SwiGLU, weight tying,
  grouped-query attention, KV caching, temperature and top-p sampling, and int8/int4
  checkpoint quantization.
- **Experiments and scaling:** evaluation by corpus source, literature fine-tuning,
  context extension to 256 tokens, learning-rate and batch-size tuning, network-shape
  comparisons, longer training runs, and a 12.2-million-parameter model.

The default configuration keeps a smaller model for quick experiments. The website
documents the larger model and the training recipes used for each experiment.

## Getting started

Use **Node.js 24** and npm. Run commands from the repository root unless stated
otherwise. GPU training requires a working WebGPU adapter; training automatically
falls back to WASM on the CPU when WebGPU is unavailable. CPU training is slower;
the recorded GPU experiments were run on an Apple M1.

```bash
git clone https://github.com/tormozz48/llm-one.git
cd llm-one
npm ci
npm run check-backend
```

The CLI runs TypeScript directly through `tsx`; no separate compilation step is needed.

### Prepare the data

```bash
npm run data
npm run prepare-dataset
```

The first command downloads and caches RusLit texts and a Russian Wikipedia shard
(roughly 600 MB for the shard alone), then builds `data/corpus.txt`. The second
trains both tokenizers and previews the train/validation batches. Allow disk space
for the raw downloads, corpus, and model checkpoints. Generated data and checkpoints
live under `data/` and are excluded from Git.

### Train and generate text

```bash
npm run train-gpt
npm run generate -- "Князь" 0.8 200 0.95
```

By default, GPT uses BPE tokens, RoPE, RMSNorm, SwiGLU, tied embeddings, and 3,000
training steps. Training prints loss and sample text and saves these checkpoints:

| Directory                       | Contents                                         |
| ------------------------------- | ------------------------------------------------ |
| `data/checkpoints/gpt-bpe`      | Latest training state, including optimizer state |
| `data/checkpoints/gpt-bpe-best` | Weights with the lowest validation loss          |
| `data/checkpoints/gpt-bpe-ema`  | Latest exponential moving average of weights     |

Generation loads the best checkpoint by default, so train a model first. Positional
arguments are the prompt, temperature, number of new tokens, and top-p threshold.
Use `--seed=N` for repeatable sampling or `--from=directory` to select a checkpoint.

```bash
# Continue the latest checkpoint toward a larger total step count.
npm run train-gpt -- --resume steps=6000

# Train a character-level model instead of BPE.
npm run train-gpt -- char
npm run generate -- "Князь" 0.8 200 0.95 --char

# Generate from the EMA checkpoint with a fixed sampling seed.
npm run generate -- "Князь" 0.8 200 0.95 --from=data/checkpoints/gpt-bpe-ema --seed=42
```

Shared settings live in `src/config.ts`. Training also accepts overrides such as
`steps=`, `lr=`, `minlr=`, `warmup=`, `batch=`, `ctx=`, `layers=`, `embed=`, `heads=`,
and `kv=` after `--`. New runs of the same tokenizer kind reuse the same checkpoint
directories; copy checkpoints you want to keep before starting another experiment.
Keep the matching tokenizer files with saved checkpoints.

### Explore the earlier stages

After preparing the data, run each experiment independently:

| Command                    | What it demonstrates                                                |
| -------------------------- | ------------------------------------------------------------------- |
| `npm run train-bigram`     | Counting versus gradient-based next-character prediction            |
| `npm run autograd-demo`    | Scalar backpropagation, numerical gradient checks, and MLP training |
| `npm run train-attention`  | Single-head causal self-attention and attention maps                |
| `npm run profile-training` | Time spent in the parts of a training step                          |

### Evaluate, fine-tune, and quantize

These commands use the GPT checkpoints produced above:

```bash
# Compare best and EMA validation loss on fixed batches, separately by corpus source.
npm run evaluate

# Continue the best model on literature with a lower learning rate.
npm run finetune -- steps=1500 lr=0.0003
npm run evaluate -- data/checkpoints/gpt-bpe-best data/checkpoints/gpt-bpe-finetune
npm run generate -- "Князь" 0.8 200 0.95 --from=data/checkpoints/gpt-bpe-finetune

# Measure generation speed with and without the KV cache.
npm run bench-inference

# Create int8 and int4 copies of the best model, then generate from either copy.
npm run quantize
npm run generate -- "Князь" 0.8 200 0.95 --int8
npm run generate -- "Князь" 0.8 200 0.95 --int4
```

Quantization reduces checkpoint size. Weights are converted back to float32 for
TensorFlow.js execution, so it does not accelerate inference.

## Development

```bash
npm run check          # TypeScript, lint, formatting, and tests
npm test               # Node.js built-in test runner
npm run test:coverage  # Tests with coverage
npm run format         # Apply formatting
```

Code is organized into `src/domain` (models and interfaces without I/O or TensorFlow.js),
`src/application` (use cases), `src/infrastructure` (tensor models, workers, and file/network
adapters), and `src/cli` (command entry points). Dependencies point inward toward the domain.
Tests live next to the code as `*.test.ts` and use Node.js built-ins.

Work on a branch and open a pull request; `main` is protected. Run `npm run check`
before submitting changes.

### Run the documentation website locally

The bilingual Astro site has its own dependencies:

```bash
cd site
npm ci
npm run dev
```

Open [the local site](http://localhost:4321/llm-one/). Use `npm run build` in `site/`
to build the static website, or `npm run preview` to preview the build.
Stage explanations live in `docs/en/` and `docs/ru/`; keep both languages in sync.
