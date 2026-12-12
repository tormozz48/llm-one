import { LoadDataset } from '../application/dataset/LoadDataset.js';
import { GenerateText } from '../application/generation/GenerateText.js';
import { TrainModel } from '../application/training/TrainModel.js';
import { config } from '../config.js';
import { Random } from '../domain/dataset/Random.js';
import { Sampler } from '../domain/generation/Sampler.js';
import { LossEstimator } from '../domain/model/LossEstimator.js';
import { FileCorpusRepository } from '../infrastructure/corpus/FileCorpusRepository.js';
import { SingleHeadAttentionModel } from '../infrastructure/model/SingleHeadAttentionModel.js';
import { TfjsTrainer } from '../infrastructure/model/TfjsTrainer.js';
import { TensorBackend } from '../infrastructure/tensor/TensorBackend.js';
import { FileTokenizerRepository } from '../infrastructure/tokenizer/FileTokenizerRepository.js';

await new TensorBackend().init();
const settings = config.attention;
const { seed } = config.dataset;

const { tokenizer, train, val } = await new LoadDataset(
  new FileCorpusRepository(config.corpus.file),
  new FileTokenizerRepository(config.dataset.tokenizerFile),
  config.dataset,
).execute();

const model = new SingleHeadAttentionModel({ vocabSize: tokenizer.vocabSize, seed, ...settings });
console.log(
  `[${model.name}] context ${settings.contextSize}, C = ${settings.embedSize}, ` +
    `head ${settings.headSize}, ${model.parameterCount().toLocaleString('ru-RU')} parameters`,
);
console.log('Bigram ceiling for comparison: val loss ~2.60\n');

await new TrainModel(
  model,
  new TfjsTrainer(model, settings.learningRate),
  new LossEstimator(settings.evalBatches, settings.batchSize, settings.blockSize),
  settings,
).execute({ train, val }, new Random(seed), (r) =>
  console.log(
    `step ${String(r.step).padStart(5)}: train ${r.trainLoss.toFixed(3)}, val ${r.valLoss.toFixed(3)}` +
      (r.msPerStep ? `  (${r.msPerStep.toFixed(1)} ms/step)` : ''),
  ),
);

const generator = new GenerateText(model, tokenizer);
for (const temperature of [0.5, 1.0]) {
  const sampler = new Sampler({ temperature, topK: 0 }, new Random(seed));
  const text = generator.execute(config.generation.prompt, config.generation.maxTokens, sampler);
  console.log(`\n--- temperature ${temperature} ---\n${text}`);
}

// Where does each position look? Rows = query position, columns = earlier positions.
const chars = [...settings.probe].map((c) => (c === ' ' ? '␣' : c));
const weights = model.attentionWeights(tokenizer.encode(settings.probe));
const shade = (w: number) => ' ░▒▓█'[Math.min(4, Math.floor(w * 5))];
console.log(`\nAttention weights for ${JSON.stringify(settings.probe)} (darker = more attention):`);
console.log(`    ${chars.join('')}`);
weights.forEach((row, i) => {
  const top = row
    .map((w, j) => ({ w, j }))
    .toSorted((a, b) => b.w - a.w)
    .slice(0, 2)
    .map(({ w, j }) => `${chars[j]}@${j} ${(w * 100).toFixed(0)}%`)
    .join(', ');
  console.log(` ${chars[i]}  ${row.map(shade).join('')}   ${top}`);
});
