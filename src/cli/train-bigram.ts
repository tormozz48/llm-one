import { LoadDataset } from '../application/dataset/LoadDataset.js';
import { GenerateText } from '../application/generation/GenerateText.js';
import { TrainModel } from '../application/training/TrainModel.js';
import { config } from '../config.js';
import { Random } from '../domain/dataset/Random.js';
import { Sampler } from '../domain/generation/Sampler.js';
import { CountingBigramModel } from '../domain/model/CountingBigramModel.js';
import type { LanguageModel } from '../domain/model/LanguageModel.js';
import { LossEstimator } from '../domain/model/LossEstimator.js';
import { FileCorpusRepository } from '../infrastructure/corpus/FileCorpusRepository.js';
import { BigramModel } from '../infrastructure/model/BigramModel.js';
import { TfjsTrainer } from '../infrastructure/model/TfjsTrainer.js';
import { TensorBackend } from '../infrastructure/tensor/TensorBackend.js';
import { FileTokenizerRepository } from '../infrastructure/tokenizer/FileTokenizerRepository.js';

await new TensorBackend().init();
const settings = config.bigram;
const { seed } = config.dataset;

const { tokenizer, train, val } = await new LoadDataset(
  new FileCorpusRepository(config.corpus.file),
  new FileTokenizerRepository(config.dataset.tokenizerFile),
  config.dataset,
).execute();
const V = tokenizer.vocabSize;
const estimator = new LossEstimator(settings.evalBatches, settings.batchSize, settings.blockSize);

const showSamples = (model: LanguageModel) => {
  const generator = new GenerateText(model, tokenizer);
  for (const temperature of [0.5, 1.0]) {
    const sampler = new Sampler({ temperature, topK: 0 }, new Random(seed));
    const text = generator.execute(config.generation.prompt, config.generation.maxTokens, sampler);
    console.log(`\n--- temperature ${temperature} ---\n${text}`);
  }
};

console.log(
  `Vocabulary V = ${V}. Untrained model guesses uniformly: loss = ln(V) = ${Math.log(V).toFixed(3)}`,
);

// 1. Bigram by counting: the best any bigram model can do.
const counting = new CountingBigramModel(V, train);
const countingVal = estimator.estimate(counting, val, new Random(seed));
console.log(
  `\n[${counting.name}] ${counting.parameterCount()} parameters, val loss ${countingVal.toFixed(3)}`,
);
showSamples(counting);

// 2. The same model learned by gradient descent.
const model = new BigramModel(V);
console.log(
  `\n[${model.name}] ${model.parameterCount()} parameters, training ${settings.steps} steps`,
);
await new TrainModel(
  model,
  new TfjsTrainer(model, settings.learningRate),
  estimator,
  settings,
).execute({ train, val }, new Random(seed), (r) =>
  console.log(
    `step ${String(r.step).padStart(5)}: train ${r.trainLoss.toFixed(3)}, val ${r.valLoss.toFixed(3)}` +
      (r.msPerStep ? `  (${r.msPerStep.toFixed(1)} ms/step)` : ''),
  ),
);
showSamples(model);
