import { LoadDataset } from '../application/dataset/LoadDataset.js';
import { GenerateText } from '../application/generation/GenerateText.js';
import { TrainModel } from '../application/training/TrainModel.js';
import { config } from '../config.js';
import { Random } from '../domain/dataset/Random.js';
import { Sampler } from '../domain/generation/Sampler.js';
import { LossEstimator } from '../domain/model/LossEstimator.js';
import { WarmupCosineSchedule } from '../domain/training/LearningRateSchedule.js';
import { FileCorpusRepository } from '../infrastructure/corpus/FileCorpusRepository.js';
import { GptModel, type GptSettings } from '../infrastructure/model/GptModel.js';
import type { ModelSpec } from '../infrastructure/parallel/ModelSpec.js';
import { ParallelTrainer } from '../infrastructure/parallel/ParallelTrainer.js';
import { TensorBackend } from '../infrastructure/tensor/TensorBackend.js';
import { FileTokenizerRepository } from '../infrastructure/tokenizer/FileTokenizerRepository.js';
import { FileCheckpointRepository } from '../infrastructure/training/FileCheckpointRepository.js';

// Usage: npm run train-gpt [-- rope|learned] [-- --resume]
const args = process.argv.slice(2);
const resume = args.includes('--resume');
const positionalArg = args.find((a) => !a.startsWith('--'));

await new TensorBackend().init();
const { backend: wanted, workers: workersPerBackend, ...settings } = config.gpt;
const { seed } = config.dataset;

const { tokenizer, train, val } = await new LoadDataset(
  new FileCorpusRepository(config.corpus.file),
  new FileTokenizerRepository(config.dataset.tokenizerFile),
  config.dataset,
).execute();

const latest = new FileCheckpointRepository(settings.checkpointDir);
const best = new FileCheckpointRepository(`${settings.checkpointDir}-best`);
const checkpoint = resume ? await latest.load() : undefined;
if (resume && !checkpoint) throw new Error(`no checkpoint in ${settings.checkpointDir}`);

const spec: ModelSpec = (checkpoint?.model as ModelSpec | undefined) ?? {
  kind: 'gpt',
  settings: {
    vocabSize: tokenizer.vocabSize,
    contextSize: settings.contextSize,
    embedSize: settings.embedSize,
    heads: settings.heads,
    layers: settings.layers,
    seed,
    positional: parsePositional(positionalArg ?? settings.positional),
  },
};
const modelSettings = spec.settings as GptSettings;
const model = new GptModel(modelSettings);
if (checkpoint) model.setWeights(checkpoint.weights);

const backend =
  wanted === 'auto' ? ((await TensorBackend.webgpuAvailable()) ? 'webgpu' : 'wasm') : wanted;
const workers = workersPerBackend[backend];
const { max, min, warmupSteps } = settings.learningRate;
const trainer = await ParallelTrainer.create(model, spec, {
  workers,
  backend,
  learningRate: new WarmupCosineSchedule(max, min, warmupSteps, settings.steps),
  adamW: settings.adamW,
  clipNorm: settings.clipNorm,
  optimizerState: checkpoint?.optimizer,
});

console.log(
  `[${model.name}] ${modelSettings.layers} blocks × ${modelSettings.heads} heads, ` +
    `C = ${modelSettings.embedSize}, context ${modelSettings.contextSize}, ` +
    `positions: ${modelSettings.positional}, ` +
    `${model.parameterCount().toLocaleString('ru-RU')} parameters`,
);
console.log(
  `AdamW (weight decay ${settings.adamW.weightDecay}), lr warmup ${warmupSteps} steps to ${max}, ` +
    `cosine to ${min}, clip ${settings.clipNorm}. ${workers} worker(s) on ${backend}.` +
    (checkpoint ? ` Resuming from step ${checkpoint.step}.` : '') +
    '\nFor comparison: step 6 (Adam, constant lr 1e-3) val 1.534 after 3000 steps\n',
);

let bestVal = checkpoint ? ((await best.load())?.valLoss ?? Infinity) : Infinity;
const startStep = checkpoint?.step ?? 0;
await new TrainModel(
  model,
  trainer,
  new LossEstimator(settings.evalBatches, settings.batchSize, settings.blockSize),
  settings,
).execute(
  { train, val },
  // A different stream of batches after a resume, so the same ones are not repeated.
  new Random(seed + startStep),
  async (r) => {
    const stats = trainer.lastStep;
    console.log(
      `step ${String(r.step).padStart(5)}: train ${r.trainLoss.toFixed(3)}, val ${r.valLoss.toFixed(3)}` +
        (stats
          ? `  lr ${stats.learningRate.toExponential(1)}, |g| ${stats.gradNorm.toFixed(2)}`
          : '') +
        (r.msPerStep ? `  (${r.msPerStep.toFixed(0)} ms/step)` : ''),
    );
    const saved = { model: spec, step: r.step, valLoss: r.valLoss, ...trainer.snapshot() };
    await latest.save(saved);
    if (r.valLoss < bestVal) {
      bestVal = r.valLoss;
      await best.save(saved);
    }
  },
  startStep,
);
await trainer.close();
console.log(
  `\nCheckpoints: ${settings.checkpointDir} (last), ${settings.checkpointDir}-best (val ${bestVal.toFixed(3)})`,
);

const generator = new GenerateText(model, tokenizer);
for (const temperature of [0.5, 0.8]) {
  const sampler = new Sampler({ temperature, topK: 0 }, new Random(seed));
  const text = generator.execute(config.generation.prompt, config.generation.maxTokens, sampler);
  console.log(`\n--- temperature ${temperature} ---\n${text}`);
}

// For every layer and head: how far back does attention look on average?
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
  throw new Error(`usage: npm run train-gpt [-- rope|learned] [-- --resume], got ${value}`);
}
