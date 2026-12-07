# AGENTS.md

Learning project: a tiny GPT-style model for Russian text generation, written from scratch in
TypeScript on Node.js and built step by step. Goal is understanding modern LLM architecture,
so code stays simple and every step is explained.

## Where things are

- `docs/PLAN.md`: step plan, status of each step, agreed decisions. Read first.
- `docs/CHANGELOG.md`: what was done, newest first. Read to resume work.
- `docs/NN-*.md`: per-step explanations (in Russian).
- `.claude/skills/`: detailed how-tos. `implement-step` (workflow for a plan step),
  `tfjs-wasm` (tensor library gotchas).

## Commands

```bash
npm install
npm run check          # tsc + oxlint (warnings fail) + oxfmt --check; must pass before a PR
npm run format         # apply oxfmt
npm run data           # download corpus to data/ (gitignored)
npm run prepare-dataset  # build char vocabulary, train/val split, sample batch
npm run train-bigram   # counting vs gradient-descent bigram, samples (~50 s)
npm run check-backend  # tfjs WASM sanity check
```

## Rules

- `main` is protected. Work on a branch, open a PR; CI runs `npm run lint`.
- The session env may carry an invalid `GH_TOKEN`: run `env -u GH_TOKEN gh ...` (e.g.
  `env -u GH_TOKEN gh pr create`, allowed in `.claude/settings.json`) to use the keyring login.
- OOP, DDD layers, SOLID. Dependencies point inward:
  `cli → application → domain`; `infrastructure` implements `domain` interfaces (`ports.ts`).
  `domain` has no I/O and no tfjs.
- Talk to the user and write docs in Russian; code, comments and commits in English.
- After each step: update `docs/PLAN.md` status and add a `docs/CHANGELOG.md` entry in the same PR.
