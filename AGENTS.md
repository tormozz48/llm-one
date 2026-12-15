# AGENTS.md

Learning project: a tiny GPT-style model for Russian text generation, written from scratch in
TypeScript on Node.js and built step by step. Goal is understanding modern LLM architecture,
so code stays simple and every step is explained.

## Where things are

- `docs/PLAN.md`: step plan, status of each step, agreed decisions. Read first.
- `docs/CHANGELOG.md`: what was done, newest first. Read to resume work.
- `docs/ru/NN-*.md`: per-step explanations in Russian, `docs/en/NN-*.md`: the same in English (same file names); the site renders them, so they are the source of truth for stage text. Glossary term texts live in `docs/{ru,en}/glossary/<id>.md`. Keep both in sync. Draw diagrams as ```mermaid blocks, not ASCII art.
- `site/`: bilingual Astro site for GitHub Pages; content rules in `site/README.md`.
- `.claude/skills/`: detailed how-tos. `implement-step` (workflow for a plan step),
  `tfjs-wasm` (tensor library gotchas).

## Commands

```bash
npm install
npm run check          # tsc + oxlint (warnings fail) + oxfmt --check + tests; must pass before a PR
npm test               # node:test + node:assert, files src/**/*.test.ts
npm run test:coverage  # same with built-in coverage report
npm run format         # apply oxfmt
npm run data           # RusLit + Russian Wikipedia shard (560 MB once) -> data/corpus.txt (~30 s)
npm run prepare-dataset  # char and BPE tokenizers, train/val split, sample rows (~2 min)
npm run train-bigram   # counting vs gradient-descent bigram, samples (~50 s)
npm run autograd-demo  # own scalar autograd vs numeric vs tfjs, tiny MLP training (~30 s)
npm run train-attention  # single-head self-attention model, attention map (~5 min)
npm run train-gpt      # GPT on BPE tokens (`-- char`), RoPE, AdamW, checkpoints (`-- --resume`), ~20 min
npm run generate       # text from the best checkpoint: `-- "prompt" [temperature] [tokens] [top-p] [--int8|--int4] [--from=dir] [--seed=N]`
npm run bench-inference  # generation with vs without KV cache (~1 min)
npm run quantize       # int8/int4 copies of the best checkpoint, loss and size (~6 min)
npm run evaluate       # val loss per corpus source on fixed batches: `-- checkpoint-dir ...` (~1 min each)
npm run finetune       # continue the best GPT on literature: `-- steps=N lr=X from=dir source=all` (~6 min)
npm run profile-training # where a training step's time goes (~1 min)
npm run check-backend  # tfjs WASM sanity check
```

## Rules

- `main` is protected. Work on a branch, open a PR; CI runs `npm run lint` and `npm test`.
- Tests: only Node built-ins (`node:test`, `node:assert/strict`), no test libraries. Put
  `X.test.ts` next to the code; shared fakes of domain ports live in `src/testing/fakes.ts`.
  New code comes with tests.
- The session env may carry an invalid `GH_TOKEN`: run `env -u GH_TOKEN gh ...` (e.g.
  `env -u GH_TOKEN gh pr create`, allowed in `.claude/settings.json`) to use the keyring login.
- OOP, DDD layers, SOLID. Dependencies point inward:
  `cli → application → domain`; `infrastructure` implements `domain` interfaces (`ports.ts`).
  `domain` has no I/O and no tfjs.
- Talk to the user and write docs in Russian; code, comments and commits in English.
- After each step: update `docs/PLAN.md` status and add a `docs/CHANGELOG.md` entry in the same PR; for the site add `site/src/content/stage-data/<slug>.yaml` and the English `docs/en/NN-*.md` (see `site/README.md`).
