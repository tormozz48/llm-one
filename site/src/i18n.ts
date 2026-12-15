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
  plain: { ru: 'Простыми словами', en: 'In plain words' },
  analogy: { ru: 'Пример из жизни', en: 'A real-life example' },
  technical: { ru: 'Технически', en: 'Technically' },
  allTerms: { ru: 'Все термины', en: 'All terms' },
  glossaryIntro: {
    ru: 'Объяснения терминов, которыми мы пользуемся на всём пути. Выберите термин в меню слева.',
    en: 'Explanations of the terms we use along the way. Pick a term in the menu on the left.',
  },
  tryIt: { ru: 'Попробуйте сами', en: 'Try it yourself' },
  mapTitle: { ru: 'Карта пути', en: 'Journey map' },
  mapHint: {
    ru: 'Этапы идут сверху вниз. Нажмите на карточку, чтобы открыть этап.',
    en: 'Stages go from top to bottom. Click a card to open the stage.',
  },
  allPhases: { ru: 'Все', en: 'All' },
  phase_foundations: { ru: 'Основы', en: 'Foundations' },
  phase_architecture: { ru: 'Архитектура', en: 'Architecture' },
  phase_data: { ru: 'Данные и токены', en: 'Data and tokens' },
  phase_training: { ru: 'Обучение', en: 'Training' },
  phase_inference: { ru: 'Запуск и сжатие', en: 'Inference and compression' },
  background: { ru: 'В науке и в ИИ вообще', en: 'In science and AI more broadly' },
  whereUsed: { ru: 'Где встречается на пути', en: 'Where it appears on the journey' },
  stageTerms: { ru: 'Термины этого этапа', en: 'Terms of this stage' },
  progress: { ru: 'Путь loss', en: 'Loss journey' },
} satisfies Record<string, Localized>;

export const CATEGORIES = [
  'basics',
  'data',
  'architecture',
  'training',
  'metrics',
  'optimization',
  'generation',
] as const;
export type Category = (typeof CATEGORIES)[number];
export const categoryNames: Record<Category, Localized> = {
  basics: { ru: 'Основные понятия', en: 'Core concepts' },
  data: { ru: 'Данные и токенизация', en: 'Data and tokenization' },
  architecture: { ru: 'Архитектура модели', en: 'Model architecture' },
  training: { ru: 'Обучение и оптимизаторы', en: 'Training and optimisers' },
  metrics: { ru: 'Метрики и оценка', en: 'Metrics and evaluation' },
  optimization: { ru: 'Оптимизации скорости и памяти', en: 'Speed and memory optimisations' },
  generation: { ru: 'Генерация текста', en: 'Text generation' },
};

export type UiKey = keyof typeof ui;
export const t = (lang: Lang, key: UiKey): string => ui[key][lang];
export const other = (lang: Lang): Lang => (lang === 'ru' ? 'en' : 'ru');
