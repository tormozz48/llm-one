// Keeps `stages` in glossary YAML equal to: stages listed by hand + stages whose text mentions the term.
// Usage: node scripts/sync-term-stages.mjs [--check]
import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { parse } from 'yaml';
import { loadTerms } from '../plugins/rehype-glossary.mjs';

const root = new URL('../src/content/', import.meta.url).pathname;
const check = process.argv.includes('--check');
const terms = loadTerms(join(root, 'glossary'));
const stageIds = readdirSync(join(root, 'stage-data'))
  .filter((f) => f.endsWith('.yaml'))
  .map((f) => f.slice(0, -5))
  .toSorted();

const mentioned = new Map(); // term id -> Set(stage)
for (const stage of stageIds) {
  for (const lang of ['ru', 'en']) {
    const file =
      lang === 'ru'
        ? join(
            root,
            '../../../',
            parse(readFileSync(join(root, 'stage-data', `${stage}.yaml`), 'utf8')).docs,
          )
        : join(root, 'stages', stage, 'en.mdx');
    let text;
    try {
      text = readFileSync(file, 'utf8');
    } catch {
      continue;
    }
    text = text
      .replace(/^---[\s\S]*?---/, '')
      .replace(/```[\s\S]*?```/g, ' ')
      .replace(/^import .*$/gm, '');
    const t = terms[lang];
    for (const m of text.matchAll(t.re)) {
      const id = t.map.get(m[1].toLowerCase());
      if (!id) continue;
      if (!mentioned.has(id)) mentioned.set(id, new Set());
      mentioned.get(id).add(stage);
    }
  }
}

let changed = 0;
for (const f of readdirSync(join(root, 'glossary')).filter((n) => n.endsWith('.yaml'))) {
  const id = f.slice(0, -5);
  const path = join(root, 'glossary', f);
  const text = readFileSync(path, 'utf8');
  const m = text.match(/^stages:\s*\[[\s\S]*?\]\s*$/m);
  const current = parse(text).stages ?? [];
  const merged = [...new Set([...current, ...(mentioned.get(id) ?? [])])].toSorted();
  const line = `stages: [${merged.join(', ')}]`;
  if (
    !m ||
    current.length !== merged.length ||
    current.some((s, i) => s !== merged.toSorted()[i] && !merged.includes(s))
  ) {
    changed++;
    if (check) console.error(`glossary/${id}: stages out of date (expected ${line})`);
    else writeFileSync(path, m ? text.replace(m[0], line) : `${text.trimEnd()}\n${line}\n`);
  }
}
if (check && changed > 0) process.exit(1);
console.log(check ? 'term stages up to date' : `term stages synced, ${changed} files changed`);
