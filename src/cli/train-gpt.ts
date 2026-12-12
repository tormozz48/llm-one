import { LoadDataset } from '../application/dataset/LoadDataset.js';
import { GenerateText } from '../application/generation/GenerateText.js';
import { TrainModel } from '../application/training/TrainModel.js';
import { config } from '../config.js';
import { Random } from '../domain/dataset/Random.js';
import { Sampler } from '../domain/generation/Sampler.js';
import { LossEstimator } from '../domain/model/LossEstimator.js';
import { FileCorpusRepository } from '../infrastructure/corpus/FileCorpusRepository.js';
import { GptModel } from '../infrastructure/model/GptModel.js';
import { ParallelTrainer } from '../infrastructure/parallel/ParallelTrainer.js';
import { TensorBackend } from '../infrastructure/tensor/TensorBackend.js';
import { FileTokenizerRepository } from '../infrastructure/tokenizer/FileTokenizerRepository.js';

await new TensorBackend().init();
const { backend: wanted, workers: workersPerBackend, ...defaults } = config.gpt;
const positional = parsePositional(process.argv[2] ?? defaults.positional);
const settings = { ...defaults, positional };
const { seed } = config.dataset;

const { tokenizer, train, val } = await new LoadDataset(
  new FileCorpusRepository(config.corpus.file),
  new FileTokenizerRepository(config.dataset.tokenizerFile),
  config.dataset,
).execute();

const modelSettings = { vocabSize: tokenizer.vocabSize, seed, ...settings };
const model = new GptModel(modelSettings);
const backend =
  wanted === 'auto' ? ((await TensorBackend.webgpuAvailable()) ? 'webgpu' : 'wasm') : wanted;
const workers = workersPerBackend[backend];
const trainer = await ParallelTrainer.create(
  model,
  { kind: 'gpt', settings: modelSettings },
  { workers, learningRate: settings.learningRate, backend },
);
console.log(
  `[${model.name}] ${settings.layers} blocks × ${settings.heads} heads, C = ${settings.embedSize}, ` +
    `context ${settings.contextSize}, positions: ${settings.positional}, ` +
    `${model.parameterCount().toLocaleString('ru-RU')} parameters`,
);
console.log(
  `Gradients: ${workers} worker thread(s) on ${backend === 'webgpu' ? 'the GPU (WebGPU)' : 'CPU (WASM)'}. ` +
    'For comparison: bigram val ~2.60, single head (step 4) val ~2.50, step 5 GPT val ~2.01, learned positions (step 5.2) val ~1.57\n',
);

await new TrainModel(
  model,
  trainer,
  new LossEstimator(settings.evalBatches, settings.batchSize, settings.blockSize),
  settings,
).execute({ train, val }, new Random(seed), (r) =>
  console.log(
    `step ${String(r.step).padStart(5)}: train ${r.trainLoss.toFixed(3)}, val ${r.valLoss.toFixed(3)}` +
      (r.msPerStep ? `  (${r.msPerStep.toFixed(0)} ms/step)` : ''),
  ),
);

await trainer.close();

const generator = new GenerateText(model, tokenizer);
for (const temperature of [0.5, 0.8]) {
  const sampler = new Sampler({ temperature, topK: 0 }, new Random(seed));
  const text = generator.execute(config.generation.prompt, config.generation.maxTokens, sampler);
  console.log(`\n--- temperature ${temperature} ---\n${text}`);
}

// For every layer and head: where does the last letter of each word look on average?
const chars = [...settings.probe].map((c) => (c === ' ' ? '␣' : c));
const maps = model.attentionMaps(tokenizer.encode(settings.probe));
console.log(
  `\nMean attention distance (positions back) per head for ${JSON.stringify(settings.probe)}:`,
);
maps.forEach((layer, l) => {
  const distances = layer.map((head) => {
    let total = 0;
    head.forEach((row, i) => row.forEach((w, j) => (total += w * (i - j))));
    return (total / head.length).toFixed(1);
  });
  console.log(`  layer ${l + 1}: ${distances.join('  ')}`);
});
const shade = (w: number) => ' ░▒▓█'[Math.min(4, Math.floor(w * 5))];
maps.forEach((layer, l) =>
  layer.forEach((head, h) => {
    console.log(`\nlayer ${l + 1}, head ${h + 1}:\n    ${chars.join('')}`);
    head.forEach((row, i) => console.log(` ${chars[i]}  ${row.map(shade).join('')}`));
  }),
);

function parsePositional(value: string): 'rope' | 'learned' {
  if (value === 'rope' || value === 'learned') return value;
  throw new Error(`usage: npm run train-gpt [-- rope|learned], got ${value}`);
}
