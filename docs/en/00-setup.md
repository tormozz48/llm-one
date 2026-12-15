# Step 0. Project skeleton and data

## What was done

- A TypeScript project, run via `tsx` (no separate build step), with type checking via `tsc --noEmit`.
- The `oxlint` linter and the `oxfmt` formatter. `npm run check` runs everything together.
- Tensors and automatic differentiation: `@tensorflow/tfjs` with the WASM backend.
- Dataset: public-domain Russian prose (Pushkin, Lermontov, Gogol,
  Turgenev, Chekhov, Tolstoy) from the [RusLit](https://github.com/d0rj/RusLit) collection.

## Architecture: DDD + SOLID + OOP

The code is split into layers. Dependencies point only inward: `cli → application → domain`,
and `infrastructure` implements the domain interfaces.

```
src/
  domain/          pure domain logic, no I/O and no libraries
    corpus/        Document, Corpus, CorpusStats, TextNormalizer, ports (interfaces)
  application/     use cases, wire up the domain through interfaces
    corpus/        BuildCorpus
  infrastructure/  interface implementations: network, files, tfjs
    corpus/        RusLitDocumentSource, CachedDocumentSource, FileCorpusRepository
    tensor/        TensorBackend
  cli/             entry points (composition root): create objects and connect them
  config.ts        project settings
```

Where the SOLID principles show up:

- **S**: each class does one thing. `TextNormalizer` only cleans text,
  `FileCorpusRepository` only stores the corpus.
- **O**: caching was added as a decorator, `CachedDocumentSource`, without modifying
  `RusLitDocumentSource`.
- **L**: any `DocumentSource` (network, cache, a local folder in the future) works with `BuildCorpus`.
- **I**: the interfaces are small: `DocumentSource` and `CorpusRepository` have two methods each.
- **D**: `BuildCorpus` depends on the interfaces from `domain/corpus/ports.ts`, and the concrete
  classes are supplied by `cli/download-corpus.ts`.

## Why tfjs + WASM

A neural network is mostly matrix multiplication plus gradients for training. Writing
both from scratch in plain JS is slow (we will do it once, on scalars, in step 3,
for the sake of understanding). For the real model we use tfjs:

| backend                 | matMul 256×256 on M1 |
| ----------------------- | -------------------- |
| `cpu` (plain JS)        | ~36 ms               |
| `wasm` (SIMD + threads) | ~1 ms                |

We do not use `@tensorflow/tfjs-node` (native TensorFlow): its install script
is blocked by npm 12, the package has not been updated since January 2025, and it pulls in vulnerable dependencies.

A WASM limitation: `tf.gather` has no gradient (the `UnsortedSegmentSum` kernel is missing).
So we will implement embeddings as `oneHot(ids) × E`. Mathematically it is the same thing:
multiplying a one-hot vector by a matrix simply selects one of its rows.

## Data

`npm run data` downloads 158 works into `data/raw/` and concatenates them into `data/corpus.txt`
(~17 million characters, 206 unique characters). Cleaning is minimal: Unicode normalization,
line breaks, non-breaking spaces. We keep punctuation and paragraphs, since the model should
learn them. The `data/` folder is not committed to git.

## Commands

```bash
npm install
npm run check-backend   # matMul speed and autograd check
npm run data            # download the corpus
npm run check           # types + linter + formatting
npm run format          # format the code
```
