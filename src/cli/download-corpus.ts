// Composition root: wires concrete implementations into the BuildCorpus use case.
import { BuildCorpus } from '../application/corpus/BuildCorpus.js';
import { config } from '../config.js';
import { TextNormalizer } from '../domain/corpus/TextNormalizer.js';
import { CachedDocumentSource } from '../infrastructure/corpus/CachedDocumentSource.js';
import { FileCorpusRepository } from '../infrastructure/corpus/FileCorpusRepository.js';
import { RusLitDocumentSource } from '../infrastructure/corpus/RusLitDocumentSource.js';

const { authors, rawDir, file } = config.corpus;
const useCase = new BuildCorpus(
  new CachedDocumentSource(new RusLitDocumentSource(authors), rawDir),
  new TextNormalizer(),
  new FileCorpusRepository(file),
);

console.log(`Building corpus from: ${authors.join(', ')}`);
const corpus = await useCase.execute(({ loaded, total }) => {
  if (loaded % 50 === 0 || loaded === total) console.log(`  ${loaded}/${total} documents`);
});

const stats = corpus.stats();
const show = ([ch, n]: readonly [string, number]) => `${JSON.stringify(ch)}×${n}`;
console.log(`\nSaved ${file}`);
console.log(`Characters: ${corpus.length.toLocaleString('ru-RU')}`);
console.log(`Unique characters: ${stats.uniqueChars}`);
console.log(`Most frequent: ${stats.mostFrequent(15).map(show).join(' ')}`);
console.log(`Rarest: ${stats.rarest(15).map(show).join(' ')}`);
console.log(`\nSample:\n${corpus.text.slice(100_000, 100_400)}`);
