# Site (Astro, GitHub Pages)

Bilingual (ru/en) story of the project. Published at https://tormozz48.github.io/llm-one/.

```bash
cd site && npm install
npm run dev      # http://localhost:4321/llm-one/
npm run build    # validates all content against the schemas in src/content.config.ts
```

## Where content lives

- `src/content/stage-data/<slug>.yaml`: language-neutral data of a stage: `step`, `order`,
  `docs` (source doc in `docs/`), `metrics`, `samples`. Numbers live only here.
- `src/content/stages/<slug>/ru.mdx` and `en.mdx`: prose. Sections: Зачем/Why, В чём идея/The
  idea, Схема реализации/How it is built. `status`: `draft`, `needs-review`, `done`.
- `src/content/glossary/<id>.yaml`: a term with `term`, `short`, `long` in both languages,
  `related` (term ids) and `stages` (stage slugs).
- `src/i18n.ts`: UI strings. `src/components/`: shared components.

To add a stage: copy `23-long-run` (yaml plus both mdx), keep `<slug>` identical everywhere.
A missing language or field fails the build.
