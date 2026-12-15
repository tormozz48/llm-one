import { LoadDataset } from '../application/dataset/LoadDataset.js';
import { config } from '../config.js';
import { Random } from '../domain/dataset/Random.js';
import { LossEstimator } from '../domain/model/LossEstimator.js';
import { FileCorpusRepository } from '../infrastructure/corpus/FileCorpusRepository.js';
import { createModel, type ModelSpec } from '../infrastructure/parallel/ModelSpec.js';
import { TensorBackend } from '../infrastructure/tensor/TensorBackend.js';
import { FileTokenizerRepository } from '../infrastructure/tokenizer/FileTokenizerRepository.js';
import { FileCheckpointRepository } from '../infrastructure/training/FileCheckpointRepository.js';
import { gptFiles } from './gptFiles.js';

// Usage: npm run evaluate [-- checkpoint-dir ...] [-- ctx=N]   (default: the best and the EMA checkpoint)
// Val loss per character of each source of the corpus, on the same fixed batches for
// every checkpoint, so that runs of steps 18–23 can be compared.
const kind = config.gpt.tokenizer;
const { checkpointDir, tokenizerFile } = gptFiles(kind);
const args = process.argv.slice(2).filter((a) => !a.startsWith('ctx='));
const ctxArg = process.argv.slice(2).find((a) => a.startsWith('ctx='));
const dirs = args.length > 0 ? args : [`${checkpointDir}-best`, `${checkpointDir}-ema`];
const { batches, batchSize, seed } = config.evaluation;

await new TensorBackend().init();
const { sources } = await new LoadDataset(
  new FileCorpusRepository(config.corpus.file),
  new FileTokenizerRepository(tokenizerFile),
  config.dataset,
).execute();
const totalChars = sources.reduce((n, s) => n + s.val.length * s.charsPerToken, 0);

console.log(`Val loss per character, ${batches} batches × ${batchSize} per source, seed ${seed}`);
console.log(
  `checkpoint`.padEnd(36) + sources.map((s) => s.name.padStart(11)).join('') + '   overall',
);
for (const dir of dirs) {
  const checkpoint = await new FileCheckpointRepository(dir).load();
  if (!checkpoint) {
    console.log(`${dir.padEnd(36)}missing`);
    continue;
  }
  const model = createModel(checkpoint.model as ModelSpec);
  model.setWeights(checkpoint.weights);
  // Windows as long as the model's context: a longer context (step 20) is part of its gain.
  // ctx=N evaluates on shorter windows, to compare models at the same context.
  const { contextSize } = (checkpoint.model as { settings: { contextSize: number } }).settings;
  const window = Math.min(contextSize, ctxArg ? Number(ctxArg.slice(4)) : contextSize);
  const estimator = new LossEstimator(batches, batchSize, window);
  const perChar = sources.map(
    (s) => estimator.estimate(model, s.val, new Random(seed)) / s.charsPerToken,
  );
  // Weighted by each source's share of the validation text.
  const overall = sources.reduce(
    (sum, s, i) => sum + (perChar[i] * s.val.length * s.charsPerToken) / totalChars,
    0,
  );
  const label = `${dir} (step ${checkpoint.step})`;
  console.log(
    label.padEnd(36) +
      perChar.map((l) => l.toFixed(4).padStart(11)).join('') +
      overall.toFixed(4).padStart(10),
  );
}
