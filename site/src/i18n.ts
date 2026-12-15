export const LANGS = ['ru', 'en'] as const;
export type Lang = (typeof LANGS)[number];
export type Localized = Record<Lang, string>;

const ui = {
  siteTitle: { ru: 'LLM-one: путь маленькой GPT', en: 'LLM-one: the path of a tiny GPT' },
  tagline: {
    ru: 'Как мы с нуля собрали и обучили русскую языковую модель на TypeScript, шаг за шагом.',
    en: 'How we built and trained a Russian language model from scratch in TypeScript, step by step.',
  },
  stages: { ru: 'Этапы', en: 'Stages' },
  glossary: { ru: 'Словарь', en: 'Glossary' },
  why: { ru: 'Зачем', en: 'Why' },
  idea: { ru: 'В чём идея', en: 'The idea' },
  scheme: { ru: 'Схема реализации', en: 'How it is built' },
  results: { ru: 'Что это дало', en: 'What it changed' },
  metrics: { ru: 'Метрики', en: 'Metrics' },
  samples: { ru: 'Примеры генерации', en: 'Generated samples' },
  related: { ru: 'См. также', en: 'See also' },
  usedIn: { ru: 'Этапы', en: 'Stages' },
  step: { ru: 'Этап', en: 'Stage' },
  progress: { ru: 'Путь loss', en: 'Loss journey' },
} satisfies Record<string, Localized>;

export type UiKey = keyof typeof ui;
export const t = (lang: Lang, key: UiKey): string => ui[key][lang];
export const other = (lang: Lang): Lang => (lang === 'ru' ? 'en' : 'ru');
