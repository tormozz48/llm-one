// Links the first occurrence of every glossary term on a page to the glossary.
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { parse } from 'yaml';

const SKIP = new Set(['a', 'code', 'pre', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6']);
const esc = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

export function loadTerms(dir) {
  const byLang = { ru: new Map(), en: new Map() };
  for (const f of readdirSync(dir)) {
    if (!f.endsWith('.yaml')) continue;
    const id = f.slice(0, -5);
    const data = parse(readFileSync(join(dir, f), 'utf8'));
    for (const lang of ['ru', 'en']) {
      const names = [data.term[lang], ...(data.aliases?.[lang] ?? [])];
      for (const raw of names) {
        const name = raw.replace(/\s*\(.*?\)\s*/g, '').trim();
        if (name.length < 3 || name.includes(',') || / и | and /.test(name)) continue;
        byLang[lang].set(name.toLowerCase(), id);
      }
    }
  }
  const out = {};
  for (const lang of ['ru', 'en']) {
    const names = [...byLang[lang].keys()].toSorted((a, b) => b.length - a.length);
    const suffix = lang === 'ru' ? '[\\p{L}]{0,3}' : '';
    out[lang] = {
      map: byLang[lang],
      re: names.length
        ? new RegExp(
            `(?<![\\p{L}\\p{N}_-])(${names.map(esc).join('|')})${suffix}(?![\\p{L}\\p{N}_])`,
            'giu',
          )
        : null,
    };
  }
  return out;
}

export default function rehypeGlossary({ dir, base }) {
  const terms = loadTerms(dir);
  return (tree, file) => {
    const lang = file.data?.astro?.frontmatter?.lang;
    const t = terms[lang];
    if (!t?.re) return;
    const seen = new Set();

    const split = (text) => {
      const parts = [];
      let last = 0;
      for (const m of text.matchAll(t.re)) {
        const full = m[0];
        const id = t.map.get(m[1].toLowerCase());
        if (!id || seen.has(id)) continue;
        seen.add(id);
        if (m.index > last) parts.push({ type: 'text', value: text.slice(last, m.index) });
        parts.push({
          type: 'element',
          tagName: 'a',
          properties: { href: `${base}/${lang}/glossary/${id}/`, className: ['term'] },
          children: [{ type: 'text', value: full }],
        });
        last = m.index + full.length;
      }
      if (parts.length === 0) return null;
      if (last < text.length) parts.push({ type: 'text', value: text.slice(last) });
      return parts;
    };

    const walk = (node) => {
      if (!node.children) return;
      if (node.type === 'element' && SKIP.has(node.tagName)) return;
      if (node.type === 'mdxJsxFlowElement' || node.type === 'mdxJsxTextElement') return;
      const next = [];
      for (const child of node.children) {
        if (child.type === 'text') {
          next.push(...(split(child.value) ?? [child]));
        } else {
          walk(child);
          next.push(child);
        }
      }
      node.children = next;
    };
    walk(tree);
  };
}
