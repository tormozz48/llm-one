import { LoadDataset } from '../application/dataset/LoadDataset.js';
import { config } from '../config.js';
import { Random } from '../domain/dataset/Random.js';
import { LossEstimator } from '../domain/model/LossEstimator.js';
import { WarmupCosineSchedule } from '../domain/training/LearningRateSchedule.js';
import { FileCorpusRepository } from '../infrastructure/corpus/FileCorpusRepository.js';
import { GptModel } from '../infrastructure/model/GptModel.js';
import type { ModelSpec } from '../infrastructure/parallel/ModelSpec.js';
import { ParallelTrainer, type StepTimings } from '../infrastructure/parallel/ParallelTrainer.js';
import { TensorBackend } from '../infrastructure/tensor/TensorBackend.js';
import { FileTokenizerRepository } from '../infrastructure/tokenizer/FileTokenizerRepository.js';
import { gptFiles } from './gptFiles.js';

// Usage: npm run profile-training [-- steps]
// Times every part of a training step of the default GPT, and one loss evaluation.
const steps = Number(process.argv[2] ?? 30);
const { backend: wanted, workers: workersPerBackend, ...settings } = config.gpt;
const { seed } = config.dataset;

await new TensorBackend().init();
const { tokenizer, train, val } = await new LoadDataset(
  new FileCorpusRepository(config.corpus.file),
  new FileTokenizerRepository(gptFiles(settings.tokenizer).tokenizerFile),
  config.dataset,
).execute();

const spec: ModelSpec = {
  kind: 'gpt',
  settings: {
    vocabSize: tokenizer.vocabSize,
    contextSize: settings.contextSize,
    embedSize: settings.embedSize,
    heads: settings.heads,
    layers: settings.layers,
    seed,
    positional: settings.positional,
    norm: settings.norm,
    feedForward: settings.feedForward,
    tieEmbeddings: settings.tieEmbeddings,
  },
};
const model = new GptModel(spec.settings as GptModel['settings']);
const backend =
  wanted === 'auto' ? ((await TensorBackend.webgpuAvailable()) ? 'webgpu' : 'wasm') : wanted;
const { max, min, warmupSteps } = settings.learningRate;
const trainer = await ParallelTrainer.create(model, spec, {
  workers: workersPerBackend[backend],
  backend,
  learningRate: new WarmupCosineSchedule(max, min, warmupSteps, settings.steps),
  adamW: settings.adamW,
  clipNorm: settings.clipNorm,
});
console.log(
  `${model.parameterCount().toLocaleString('ru-RU')} parameters, batch ${settings.batchSize} × ` +
    `${settings.blockSize}, ${workersPerBackend[backend]} worker(s) on ${backend}; ` +
    'main thread on wasm\n',
);

const random = new Random(seed);
const totals: Record<string, number> = {};
let wall = 0;
const warmup = 3;
for (let i = 0; i < warmup + steps; i++) {
  const batch = train.sampleBatch(settings.batchSize, settings.blockSize, random);
  const started = performance.now();
  await trainer.step(batch);
  if (i < warmup) continue; // shader compilation and first allocations
  wall += performance.now() - started;
  const timings: StepTimings = trainer.lastStep!.timings;
  for (const [k, v] of Object.entries(timings)) totals[k] = (totals[k] ?? 0) + v;
}
const ms = (k: string) => totals[k] / steps;
const row = (label: string, value: number) =>
  console.log(
    `  ${label.padEnd(40)} ${value.toFixed(1).padStart(7)} ms  ${((100 * value) / (wall / steps)).toFixed(0).padStart(3)}%`,
  );
console.log(`Training step, mean of ${steps}:`);
row('total', wall / steps);
row('workers (round trip)', ms('workers'));
row('  in worker: upload weights', ms('workerSetWeights'));
row('  in worker: forward + backward + read', ms('workerGradients'));
row(
  '  messaging (copy weights and gradients)',
  ms('workers') - ms('workerSetWeights') - ms('workerGradients'),
);
row('main: average gradients', ms('average'));
row('main: clip', ms('clip'));
row('main: AdamW', ms('optimizer'));
row('main: copy weights into the model', ms('setWeights'));

const estimator = new LossEstimator(settings.evalBatches, settings.batchSize, settings.blockSize);
const started = performance.now();
await estimator.estimateAsync(trainer, train, new Random(seed));
await estimator.estimateAsync(trainer, val, new Random(seed));
const evalMs = performance.now() - started;
await trainer.close();
console.log(
  `\nLoss evaluation (${settings.evalBatches} batches × train and val, in the worker): ` +
    `${(evalMs / 1000).toFixed(1)} s, every ${settings.evalInterval} steps = ` +
    `${(evalMs / settings.evalInterval).toFixed(1)} ms per step`,
);
