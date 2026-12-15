# Site (Astro, GitHub Pages)

Bilingual (ru/en) story of the project. Published at https://tormozz48.github.io/llm-one/.

```bash
cd site && npm install
npm run dev      # http://localhost:4321/llm-one/
npm run build    # validates all content against the schemas in src/content.config.ts
```

## Where content lives

- **Text of a stage: `docs/ru/NN-*.md` (Russian) and `docs/en/NN-*.md` (English), same file names. This is the
  single source of truth**: the site renders them as is (the H1 is dropped, links between docs become
  links between stages). Edit the text there, not in `site/`.
- `src/content/stage-data/<slug>.yaml`: everything else about a stage: `step`, `order`, `docs`
  (path of the Russian doc in `docs/ru/`; the English one is `docs/en/` with the same name), `title` and `summary` (ru/en), `components` (interactive blocks shown
  under the text, registered in `StageExtras.astro`), `metrics`, `samples`. Numbers live only here.
- **Glossary text: `docs/ru/glossary/<id>.md` and `docs/en/glossary/<id>.md`.** Front matter: `term`, `short`, optional
  `aliases`; four sections in this order: plain words, real-life example, technical, science and AI background.
- `src/content/glossary/<id>.yaml`: language-neutral metadata of a term: `category`, `diagram` (optional),
  `related` (term ids) and `stages` (stage slugs, kept in sync by `npm run sync:terms`).
- `src/i18n.ts`: UI strings. `src/components/`: shared components.

Diagrams in docs are ` ```mermaid ` blocks (GitHub renders them natively; the site renders them lazily in the
browser, see `MermaidRenderer.astro`). Do not draw diagrams as ASCII art.

To add a stage: write `docs/ru/NN-name.md` and `docs/en/NN-name.md`, then copy `stage-data/23-long-run.yaml`
and point `docs` at the new file. A missing field or doc file fails the build.
