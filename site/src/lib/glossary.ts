import { getCollection } from 'astro:content';
import type { Lang } from '../i18n';

// A glossary term = language-neutral metadata (src/content/glossary/<id>.yaml)
// + localized text (docs/<lang>/glossary/<id>.md).
export async function getTerms(lang: Lang) {
  const meta = await getCollection('glossary');
  const text = await getCollection('glossaryText');
  return meta.map((m) => {
    const entry = text.find((x) => x.id === `${lang}/glossary/${m.id}`);
    if (!entry) throw new Error(`missing docs/${lang}/glossary/${m.id}.md`);
    return {
      id: m.id,
      category: m.data.category,
      diagram: m.data.diagram,
      related: m.data.related,
      stages: m.data.stages,
      term: entry.data.term,
      short: entry.data.short,
      entry,
    };
  });
}
