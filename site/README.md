# Site (Astro, GitHub Pages)

Bilingual (ru/en) story of the project. Published at https://tormozz48.github.io/llm-one/.

```bash
cd site && npm install
npm run dev      # http://localhost:4321/llm-one/
npm run build    # validates all content against the schemas in src/content.config.ts
```

## Where content lives

- **Russian text of a stage: `docs/NN-*.md` in the repo root. This is the single source of truth**:
  the site renders it as is (its H1 is dropped, links between docs become links between stages).
  Edit the text there, not in `site/`.
- `src/content/stage-data/<slug>.yaml`: everything else about a stage: `step`, `order`, `docs`
  (path of the source doc), `title` and `summary` (ru/en), `components` (interactive blocks shown
  under the text, registered in `StageExtras.astro`), `metrics`, `samples`. Numbers live only here.
- `src/content/stages/<slug>/en.mdx`: English text (short summary until a full translation exists).
  `status`: `draft`, `needs-review`, `done`.
- `src/content/glossary/<id>.yaml`: a term with `term`, `short`, `long` in both languages,
  `related` (term ids) and `stages` (stage slugs).
- `src/i18n.ts`: UI strings. `src/components/`: shared components.

To add a stage: write `docs/NN-name.md`, then copy `23-long-run` (yaml plus `en.mdx`) and point `docs`
at the new file. `<slug>` of the yaml and the `en.mdx` folder must match. A missing field fails the build.
