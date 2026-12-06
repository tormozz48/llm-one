import { PrepareDataset } from '../application/dataset/PrepareDataset.js';
import { config } from '../config.js';
import { Random } from '../domain/dataset/Random.js';
import { FileCorpusRepository } from '../infrastructure/corpus/FileCorpusRepository.js';
import { FileTokenizerRepository } from '../infrastructure/tokenizer/FileTokenizerRepository.js';

const settings = config.dataset;
const useCase = new PrepareDataset(
  new FileCorpusRepository(config.corpus.file),
  new FileTokenizerRepository(settings.tokenizerFile),
  settings,
);

const { tokenizer, train, val, unknownTokens } = await useCase.execute();
const fmt = (n: number) => n.toLocaleString('ru-RU');

console.log(
  `Vocabulary: ${tokenizer.vocabSize} tokens (${settings.minCharCount}+ occurrences, plus <unk>)`,
);
console.log(`Saved ${settings.tokenizerFile}`);
console.log(`Unknown characters replaced by <unk>: ${fmt(unknownTokens)}`);
console.log(`Train: ${fmt(train.length)} tokens, val: ${fmt(val.length)} tokens`);

const sample = 'Мой дядя самых честных правил';
const ids = tokenizer.encode(sample);
console.log(`\nencode("${sample}") = [${ids.join(', ')}]`);
console.log(`decode(...) = "${tokenizer.decode(ids)}"`);

const batch = train.sampleBatch(2, 32, new Random(settings.seed));
console.log(`\nBatch of ${batch.batchSize} rows x ${batch.blockSize} tokens:`);
for (let i = 0; i < batch.batchSize; i++) {
  const { inputs, targets } = batch.row(i);
  console.log(`  x: ${JSON.stringify(tokenizer.decode(inputs))}`);
  console.log(`  y: ${JSON.stringify(tokenizer.decode(targets))}`);
}
const { inputs, targets } = batch.row(0);
console.log('\nWhat the model learns from row 0 (first 6 positions):');
for (let t = 0; t < 6; t++) {
  const context = tokenizer.decode(inputs.subarray(0, t + 1));
  console.log(`  ${JSON.stringify(context)} -> ${JSON.stringify(tokenizer.decode([targets[t]]))}`);
}
