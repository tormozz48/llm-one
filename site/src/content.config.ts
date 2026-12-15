import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';

const localized = z.object({ ru: z.string().min(1), en: z.string().min(1) });

// Language-neutral data: one YAML per stage, `stage-data/<slug>.yaml`.
const stageData = defineCollection({
  loader: glob({ pattern: '*.yaml', base: './src/content/stage-data' }),
  schema: z.object({
    step: z.string(), // "23", "5.1"
    order: z.number(),
    icon: z.string(), // key from components/StageIcon.astro
    phase: z.enum(['foundations', 'architecture', 'data', 'training', 'inference']),
    docs: z.string(), // docs/ru/NN-*.md in the repo: Russian text; English is docs/en/NN-*.md
    note: localized.optional(), // shown next to the stage when its order differs from its number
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

// Stage descriptions live in the repository: docs/ru/ (Russian) and docs/en/ (English): the single source of truth.
const docs = defineCollection({
  loader: glob({
    pattern: ['ru/[0-9]*.md', 'en/[0-9]*.md'],
    base: '../docs',
    generateId: ({ entry }) => entry.replace(/\.md$/, ''),
  }),
});

// Language-neutral glossary metadata; the text of a term lives in docs/<lang>/glossary/<id>.md.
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
    related: z.array(z.string()).default([]),
    stages: z.array(z.string()).default([]),
  }),
});

// Localized glossary text: docs/ru/glossary/<id>.md and docs/en/glossary/<id>.md.
const glossaryText = defineCollection({
  loader: glob({
    pattern: ['ru/glossary/*.md', 'en/glossary/*.md'],
    base: '../docs',
    generateId: ({ entry }) => entry.replace(/\.md$/, ''),
  }),
  schema: z.object({
    term: z.string(),
    short: z.string(),
    aliases: z.array(z.string()).default([]), // other spellings that get auto-linked in stage texts
  }),
});

export const collections = { stageData, glossary, glossaryText, docs };
