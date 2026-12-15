---
name: implement-step
description: Workflow for implementing the next step of the llm-one plan (branch, code, Russian docs, plan/changelog update, checks, PR). Use when starting or finishing any plan step.
---

# Implementing a plan step

1. Read `docs/PLAN.md` and the top of `docs/CHANGELOG.md`. Pick the first step not marked done.
2. `git checkout main && git pull`, then `git checkout -b step-NN-<short-name>`.
3. Place code by layer:
   - `src/domain/<context>/`: entities, value objects, domain services, `ports.ts` interfaces.
     No I/O, no tfjs.
   - `src/application/<context>/`: use cases (one class, `execute()`), depend on ports only.
   - `src/infrastructure/<context>/`: implementations of ports (files, network, tfjs).
   - `src/cli/<name>.ts`: composition root; wires objects, prints results. Add an npm script.
   - Settings go to `src/config.ts`.
     Model math that needs tensors lives in `infrastructure` (or a dedicated `model` context
     behind interfaces) so the domain stays testable.
4. Keep it small and readable: this is a teaching codebase. No speculative abstractions.
   Add tests (`node:test` + `node:assert/strict`) for every new domain class, use case
   (with fakes from `src/testing/fakes.ts`) and tfjs model (shapes, initial loss ln V,
   loss decreases on a learnable pattern, no tensor leaks).
5. Write `docs/ru/NN-<name>.md` in Russian (and the English `docs/en/NN-<name>.md`): what was built, the concept explained from first
   principles (formulas where useful), how to run it, what output to expect. Link it from
   `README.md`.
6. Mark the step done in `docs/PLAN.md` (oxfmt pads the table columns, so edit the row
   itself rather than search-and-replace an exact string; verify the diff) (plus any new decisions) and add a dated entry at the
   top of `docs/CHANGELOG.md`: what changed, results (loss, speed, samples), open questions.
7. `npm run format && npm run check` (includes tests) until it passes. Run the new CLI and paste key output
   into the doc.
8. Commit, push, open a PR to `main`. Then stop and explain the step to the user; wait for
   their go-ahead before the next step.
