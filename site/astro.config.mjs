import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import { unified } from '@astrojs/markdown-remark';
import rehypeGlossary from './plugins/rehype-glossary.mjs';

export default defineConfig({
  site: 'https://tormozz48.github.io',
  base: '/llm-one',
  trailingSlash: 'always',
  markdown: {
    syntaxHighlight: { type: 'shiki', excludeLangs: ['math', 'mermaid'] }, // mermaid blocks are rendered in the browser
    processor: unified({
      smartypants: false, // keep `--flag` and straight quotes exactly as written in docs/
      rehypePlugins: [
        [rehypeGlossary, { dir: new URL('../docs', import.meta.url).pathname, base: '/llm-one' }],
      ],
    }),
  },
  integrations: [mdx()],
  i18n: {
    defaultLocale: 'ru',
    locales: ['ru', 'en'],
    routing: { prefixDefaultLocale: true },
  },
});
