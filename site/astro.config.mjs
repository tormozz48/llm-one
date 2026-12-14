import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';

export default defineConfig({
  site: 'https://tormozz48.github.io',
  base: '/llm-one',
  trailingSlash: 'always',
  integrations: [mdx()],
  i18n: {
    defaultLocale: 'ru',
    locales: ['ru', 'en'],
    routing: { prefixDefaultLocale: true },
  },
});
