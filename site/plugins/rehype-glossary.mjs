// Links the first occurrence of every glossary term on a page to the glossary.
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { parse } from 'yaml';

const SKIP = new Set(['a', 'code', 'pre', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6']);
const esc = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

// Term names come from the front matter of docs/<lang>/glossary/<id>.md.
export function loadTerms(docsDir) {
  const byLang = { ru: new Map(), en: new Map() };
  for (const lang of ['ru', 'en']) {
    const dir = join(docsDir, lang, 'glossary');
    for (const f of readdirSync(dir)) {
      if (!f.endsWith('.md')) continue;
      const id = f.slice(0, -3);
      const fm = parse(readFileSync(join(dir, f), 'utf8').match(/^---\n([\s\S]*?)\n---/)[1]);
      for (const raw of [fm.term, ...(fm.aliases ?? [])]) {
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

const REPO = 'https://github.com/tormozz48/llm-one/blob/main';

// docs/<lang>/NN-name.md is the source text of a stage: the page renders its own title,
// so drop the H1 and turn links to sibling docs into links to site stages.
function adaptDocs(tree, base, lang) {
  tree.children = tree.children.filter(
    (n, i, all) => !(n.tagName === 'h1' && all.findIndex((x) => x.tagName === 'h1') === i),
  );
  // The first-person story at the top of a stage doc is shown as a highlighted block.
  const text = (n) => (n.children ?? []).map((c) => c.value ?? text(c)).join('');
  const from = tree.children.findIndex(
    (n) => n.tagName === 'h2' && /^(Как это было|How it went)$/.test(text(n).trim()),
  );
  if (from >= 0) {
    let to = tree.children.findIndex((n, i) => i > from && n.tagName === 'h2');
    if (to < 0) to = tree.children.length;
    const inner = tree.children.slice(from, to);
    tree.children.splice(from, to - from, {
      type: 'element',
      tagName: 'section',
      properties: { className: ['story'] },
      children: inner,
    });
  }
  const visit = (node) => {
    if (node.tagName === 'a' && typeof node.properties?.href === 'string') {
      const href = node.properties.href;
      const m = href.match(/^(?:\.\/)?(\d\d(?:\.\d)?-[\w-]+)\.md(#.*)?$/);
      if (m)
        node.properties.href = `${base}/${lang}/stages/${m[1].replace('.', '-')}/${m[2] ?? ''}`;
      else if (!/^([a-z]+:|#|\/)/i.test(href))
        node.properties.href = `${REPO}/docs/${lang}/${href.replace(/^\.\//, '')}`;
    }
    for (const c of node.children ?? []) visit(c);
  };
  visit(tree);
}

// docs/<lang>/glossary/<id>.md: the term page renders its own title; mark up the example block
// and leave a slot where the interactive diagram goes (before the "Technically" section).
function adaptTerm(tree) {
  const text = (n) => (n.children ?? []).map((c) => c.value ?? text(c)).join('');
  const heads = tree.children.flatMap((n, i) =>
    n.tagName === 'h2' ? [{ i, t: text(n).trim() }] : [],
  );
  const out = [];
  heads.forEach((h, k) => {
    const end = heads[k + 1]?.i ?? tree.children.length;
    const nodes = tree.children.slice(h.i, end);
    if (/^(Пример из жизни|A real-life example)$/.test(h.t))
      out.push({
        type: 'element',
        tagName: 'section',
        properties: { className: ['analogy'] },
        children: nodes,
      });
    else if (/^(Технически|Technically)$/.test(h.t))
      out.push(
        { type: 'element', tagName: 'div', properties: { 'data-diagram-slot': '' }, children: [] },
        ...nodes,
      );
    else out.push(...nodes);
  });
  tree.children = [...tree.children.slice(0, heads[0]?.i ?? 0), ...out];
}

export default function rehypeGlossary({ dir, base }) {
  const terms = loadTerms(dir);
  return (tree, file) => {
    const path = String(file.path ?? '');
    if (/\/docs\/(ru|en)\/glossary\/[^/]+\.md$/.test(path)) return adaptTerm(tree);
    const isDocs = /\/docs\/(ru|en)\/[^/]+\.md$/.test(path);
    const lang = isDocs
      ? path.includes('/docs/en/')
        ? 'en'
        : 'ru'
      : file.data?.astro?.frontmatter?.lang;
    if (isDocs) adaptDocs(tree, base, lang);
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
          properties: {
            href: `${base}/${lang}/glossary/${id}/`,
            className: ['term'],
            target: '_blank',
            rel: 'noopener',
          },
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
