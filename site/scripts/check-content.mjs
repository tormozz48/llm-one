// Referential integrity of site content: glossary links, stage slugs, language pairs.
import { readdirSync, readFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';

const root = new URL('../src/content/', import.meta.url).pathname;
const ids = (dir) =>
  readdirSync(join(root, dir))
    .filter((f) => f.endsWith('.yaml'))
    .map((f) => f.slice(0, -5));
const list = (text, key) => {
  const m = text.match(new RegExp(`^${key}: \\[(.*)\\]\\s*$`, 'm'));
  return m
    ? m[1]
        .split(',')
        .map((s) => s.trim().replace(/^["']|["']$/g, ''))
        .filter(Boolean)
    : [];
};

const errors = [];
const terms = new Set(ids('glossary'));
const stages = new Set(ids('stage-data'));

for (const id of terms) {
  const text = readFileSync(join(root, 'glossary', `${id}.yaml`), 'utf8');
  for (const r of list(text, 'related'))
    if (!terms.has(r)) errors.push(`glossary/${id}: unknown related term "${r}"`);
  for (const s of list(text, 'stages'))
    if (!stages.has(s)) errors.push(`glossary/${id}: unknown stage "${s}"`);
}
for (const id of terms) {
  const text = readFileSync(join(root, 'glossary', `${id}.yaml`), 'utf8');
  for (const key of ['explain', 'analogy', 'background'])
    if (!new RegExp(`^${key}:`, 'm').test(text)) errors.push(`glossary/${id}: missing "${key}"`);
}
const registry = readFileSync(
  new URL('../src/components/TermDiagram.astro', import.meta.url),
  'utf8',
);
for (const id of terms) {
  const text = readFileSync(join(root, 'glossary', `${id}.yaml`), 'utf8');
  const m = text.match(/^diagram: (\S+)/m);
  if (m && !new RegExp(`['"]?${m[1]}['"]?:`).test(registry))
    errors.push(`glossary/${id}: unknown diagram "${m[1]}"`);
}
for (const id of stages) {
  const text = readFileSync(join(root, 'stage-data', `${id}.yaml`), 'utf8');
  const docs = text.match(/^docs: (\S+)/m)?.[1];
  const icon = text.match(/^icon: (\S+)/m)?.[1];
  if (
    !icon ||
    !new RegExp(`'?${icon}'?:`).test(
      readFileSync(new URL('../src/components/StageIcon.astro', import.meta.url), 'utf8'),
    )
  )
    errors.push(`stage-data/${id}: unknown icon "${icon}"`);
  for (const file of [docs, docs?.replace('docs/ru/', 'docs/en/')])
    if (!file || !existsSync(join(root, '../../..', file)))
      errors.push(`stage-data/${id}: docs file "${file}" not found`);
  for (const c of text
    .match(/^components: \[(.*)\]/m)?.[1]
    .split(',')
    .map((s) => s.trim()) ?? []) {
    const stageExtras = readFileSync(
      new URL('../src/components/StageExtras.astro', import.meta.url),
      'utf8',
    );
    if (!stageExtras.includes(c)) errors.push(`stage-data/${id}: unknown component "${c}"`);
  }
}

if (errors.length > 0) {
  console.error(errors.join('\n'));
  process.exit(1);
}
console.log(`content ok: ${stages.size} stages, ${terms.size} glossary terms`);
