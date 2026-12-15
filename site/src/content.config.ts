import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';

const localized = z.object({ ru: z.string().min(1), en: z.string().min(1) });
const lang = z.enum(['ru', 'en']);

// English prose: `stages/<slug>/en.mdx` (short summaries until docs/en/ exists). Russian prose is read from docs/ (see `docs`).
const stages = defineCollection({
  loader: glob({ pattern: '*/*.mdx', base: './src/content/stages' }),
  schema: z.object({
    lang,
    status: z.enum(['draft', 'needs-review', 'done']).default('draft'),
  }),
});

// Language-neutral data: one YAML per stage, `stage-data/<slug>.yaml`.
const stageData = defineCollection({
  loader: glob({ pattern: '*.yaml', base: './src/content/stage-data' }),
  schema: z.object({
    step: z.string(), // "23", "5.1"
    order: z.number(),
    docs: z.string(), // docs/NN-*.md in the repo: the source of the Russian text
    title: localized,
    summary: localized,
    components: z.array(z.string()).default([]), // interactive blocks shown under the text, see StageExtras.astro
    chart: z.object({ series: z.enum(['classics', 'mixed']), value: z.number() }).optional(), // point on the loss chart: val loss per character
    metrics: z
      .array(
        z.object({
          label: localized,
          value: z.string(),
          baseline: z.string().optional(),
          note: localized.optional(),
        }),
      )
      .default([]),
    samples: z
      .array(
        z.object({
          prompt: z.string(),
          seed: z.number().optional(),
          temperature: z.number().optional(),
          text: z.string(), // generated text, shown as is in both languages
          caption: localized.optional(),
        }),
      )
      .default([]),
  }),
});

// Russian stage descriptions live in the repository docs/ folder: the single source of truth.
const docs = defineCollection({
  loader: glob({
    pattern: '[0-9]*.md',
    base: '../docs',
    generateId: ({ entry }) => entry.replace(/\.md$/, ''),
  }),
});

const glossary = defineCollection({
  loader: glob({ pattern: '*.yaml', base: './src/content/glossary' }),
  schema: z.object({
    category: z.enum([
      'basics',
      'data',
      'architecture',
      'training',
      'metrics',
      'optimization',
      'generation',
    ]),
    diagram: z.string().optional(), // id from components/TermDiagram.astro
    term: localized,
    short: localized,
    long: localized,
    explain: localized.optional(), // plain-language explanation for a non-specialist (paragraphs split by a blank line)
    analogy: localized.optional(), // an example from real life
    aliases: z
      .object({ ru: z.array(z.string()).default([]), en: z.array(z.string()).default([]) })
      .optional(),
    related: z.array(z.string()).default([]),
    stages: z.array(z.string()).default([]),
  }),
});

export const collections = { stages, stageData, glossary, docs };
