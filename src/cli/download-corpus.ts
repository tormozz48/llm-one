// Composition root: wires concrete implementations into the BuildCorpus use case.
import { BuildCorpus } from '../application/corpus/BuildCorpus.js';
import { config } from '../config.js';
import { TextNormalizer } from '../domain/corpus/TextNormalizer.js';
import { CachedDocumentSource } from '../infrastructure/corpus/CachedDocumentSource.js';
import { FileCorpusRepository } from '../infrastructure/corpus/FileCorpusRepository.js';
import { RusLitDocumentSource } from '../infrastructure/corpus/RusLitDocumentSource.js';
import { WikipediaDocumentSource } from '../infrastructure/corpus/WikipediaDocumentSource.js';
import { WikiArticleCleaner } from '../domain/corpus/WikiArticleCleaner.js';
import { CompositeDocumentSource } from '../infrastructure/corpus/CompositeDocumentSource.js';

const { ruslit, wikipedia, rawDir, file } = config.corpus;
const useCase = new BuildCorpus(
  new CompositeDocumentSource([
    new CachedDocumentSource(new RusLitDocumentSource(ruslit), rawDir),
    new WikipediaDocumentSource(wikipedia, new WikiArticleCleaner(wikipedia.cleaner)),
  ]),
  new TextNormalizer(),
  new FileCorpusRepository(file),
);

console.log(
  `Building corpus: RusLit ${ruslit.join(', ')} + Russian Wikipedia ` +
    `(up to ${wikipedia.maxChars.toLocaleString('ru-RU')} characters; the ~600 MB shard ` +
    'is downloaded once)',
);
const corpus = await useCase.execute(
  ({ loaded, total }) => {
    if (loaded % 5000 === 0 || loaded === total) console.log(`  ${loaded}/${total} documents`);
  },
  (d) => (d.author === 'Wikipedia' ? 'Wikipedia' : 'RusLit'),
);

const stats = corpus.stats();
const show = ([ch, n]: readonly [string, number]) => `${JSON.stringify(ch)}×${n}`;
console.log(`\nSaved ${file}`);
console.log(`Characters: ${corpus.length.toLocaleString('ru-RU')}`);
for (const { name, start, end } of corpus.sources) {
  const share = ((100 * (end - start)) / corpus.length).toFixed(0);
  console.log(`  ${name}: ${(end - start).toLocaleString('ru-RU')} (${share}%)`);
}
console.log(`Unique characters: ${stats.uniqueChars}`);
console.log(`Most frequent: ${stats.mostFrequent(15).map(show).join(' ')}`);
console.log(`Rarest: ${stats.rarest(15).map(show).join(' ')}`);
console.log(`\nSample:\n${corpus.text.slice(100_000, 100_400)}`);
