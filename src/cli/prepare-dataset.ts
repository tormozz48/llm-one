import { PrepareDataset } from '../application/dataset/PrepareDataset.js';
import { config } from '../config.js';
import { Random } from '../domain/dataset/Random.js';
import { BpeTokenizer } from '../domain/tokenizer/BpeTokenizer.js';
import { BpeTrainer } from '../domain/tokenizer/BpeTrainer.js';
import { CharTokenizerTrainer } from '../domain/tokenizer/CharTokenizer.js';
import type { TokenizerTrainer } from '../domain/tokenizer/ports.js';
import { FileCorpusRepository } from '../infrastructure/corpus/FileCorpusRepository.js';
import { FileTokenizerRepository } from '../infrastructure/tokenizer/FileTokenizerRepository.js';

const settings = config.dataset;
const corpus = new FileCorpusRepository(config.corpus.file);
const fmt = (n: number) => n.toLocaleString('ru-RU');
const sample = 'Мой дядя самых честных правил';

const variants: { title: string; file: string; trainer: TokenizerTrainer }[] = [
  {
    title: 'Characters',
    file: settings.tokenizerFile,
    trainer: new CharTokenizerTrainer(settings.minCharCount),
  },
  {
    title: `BPE, ${settings.bpe.vocabSize} tokens`,
    file: settings.bpe.file,
    trainer: new BpeTrainer({
      vocabSize: settings.bpe.vocabSize,
      minCharCount: settings.minCharCount,
      sampleChars: settings.bpe.sampleChars,
    }),
  },
];

for (const { title, file, trainer } of variants) {
  const started = performance.now();
  const { tokenizer, train, val, charsPerToken, unknownTokens } = await new PrepareDataset(
    corpus,
    new FileTokenizerRepository(file),
    trainer,
    settings,
  ).execute();
  const seconds = ((performance.now() - started) / 1000).toFixed(1);
  console.log(`\n=== ${title} (${seconds} s) ===`);
  console.log(`Vocabulary: ${tokenizer.vocabSize} tokens, saved ${file}`);
  console.log(`Unknown characters replaced by <unk>: ${fmt(unknownTokens)}`);
  console.log(
    `Train: ${fmt(train.length)} tokens, val: ${fmt(val.length)} tokens, ` +
      `${charsPerToken.toFixed(2)} characters per token`,
  );
  const ids = tokenizer.encode(sample);
  const pieces = [...ids].map((id) => tokenizer.decode([id]));
  console.log(`encode("${sample}") = [${ids.join(', ')}]`);
  console.log(`pieces: ${pieces.map((p) => JSON.stringify(p)).join(' ')}`);

  if (tokenizer instanceof BpeTokenizer) {
    const firstMerges = tokenizer.pieces.slice(
      tokenizer.base.vocabSize,
      tokenizer.base.vocabSize + 20,
    );
    console.log(`First merges: ${firstMerges.map((p) => JSON.stringify(p)).join(' ')}`);
    console.log(
      `Last merges: ${tokenizer.pieces
        .slice(-12)
        .map((p) => JSON.stringify(p))
        .join(' ')}`,
    );
  }

  const batch = train.sampleBatch(1, 24, new Random(settings.seed));
  const { inputs, targets } = batch.row(0);
  console.log('A training row:');
  console.log(`  x: ${JSON.stringify(tokenizer.decode(inputs))}`);
  console.log(`  y: ${JSON.stringify(tokenizer.decode(targets))}`);
}
