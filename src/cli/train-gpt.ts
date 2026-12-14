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
import { gptFiles, pickArg } from './gptFiles.js';
import { TensorBackend } from '../infrastructure/tensor/TensorBackend.js';
import { FileTokenizerRepository } from '../infrastructure/tokenizer/FileTokenizerRepository.js';
import { FileCheckpointRepository } from '../infrastructure/training/FileCheckpointRepository.js';

// Usage: npm run train-gpt [-- bpe|char] [-- rope|learned] [-- gpt2|untied] [-- kv=N] [-- ctx=N batch=N]
//   [-- steps=N lr=X minlr=X warmup=N] [-- layers=N embed=N heads=N] [-- --resume]
const args = process.argv.slice(2);
const resume = args.includes('--resume');
const { backend: wanted, workers: workersPerBackend, ...defaults } = config.gpt;
const numberArg = (name: string) => {
  const found = args.find((a) => a.startsWith(`${name}=`));
  return found ? Number(found.slice(name.length + 1)) : undefined;
};
// Step 20: ctx=N trains on windows of N tokens with a context of N.
const context = numberArg('ctx') ?? defaults.contextSize;
const settings = {
  ...defaults,
  contextSize: context,
  blockSize: context,
  batchSize: numberArg('batch') ?? defaults.batchSize,
  // Step 22: the shape of the network.
  layers: numberArg('layers') ?? defaults.layers,
  embedSize: numberArg('embed') ?? defaults.embedSize,
  heads: numberArg('heads') ?? defaults.heads,
  // Step 21: the schedule for tuning runs.
  steps: numberArg('steps') ?? defaults.steps,
  learningRate: {
    max: numberArg('lr') ?? defaults.learningRate.max,
    min: numberArg('minlr') ?? defaults.learningRate.min,
    warmupSteps: numberArg('warmup') ?? defaults.learningRate.warmupSteps,
  },
};
const tokenizerKind = pickArg(args, ['bpe', 'char'], settings.tokenizer);
const positional = pickArg(args, ['rope', 'learned'], settings.positional);
const style = pickArg(args, ['gpt2', 'untied', 'llama'], 'llama');
const kvArg = args.find((a) => a.startsWith('kv='));
// Ordinary multi-head attention by default, also when heads= changes the number of heads.
const kvHeads = kvArg
  ? Number(kvArg.slice(3))
  : defaults.kvHeads === defaults.heads
    ? settings.heads
    : settings.kvHeads;
const { seed } = config.dataset;
const { tokenizerFile, checkpointDir } = gptFiles(tokenizerKind);

await new TensorBackend().init();
const { tokenizer, train, val, charsPerToken } = await new LoadDataset(
  new FileCorpusRepository(config.corpus.file),
  new FileTokenizerRepository(tokenizerFile),
  config.dataset,
).execute();

const latest = new FileCheckpointRepository(checkpointDir);
const best = new FileCheckpointRepository(`${checkpointDir}-best`);
const checkpoint = resume ? await latest.load() : undefined;
if (resume && !checkpoint) throw new Error(`no checkpoint in ${checkpointDir}`);

const spec: ModelSpec = (checkpoint?.model as ModelSpec | undefined) ?? {
  kind: 'gpt',
  settings: {
    vocabSize: tokenizer.vocabSize,
    contextSize: settings.contextSize,
    embedSize: settings.embedSize,
    heads: settings.heads,
    layers: settings.layers,
    seed,
    positional,
    norm: style === 'gpt2' ? 'layer' : settings.norm,
    feedForward: style === 'gpt2' ? 'gelu' : settings.feedForward,
    tieEmbeddings: style === 'llama' && settings.tieEmbeddings,
    kvHeads,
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
  emaDecay: settings.emaDecay,
});
const averaged = new FileCheckpointRepository(`${checkpointDir}-ema`);
const averageEvaluator = trainer.averageEvaluator();

console.log(
  `Tokens: ${tokenizerKind}, vocabulary ${tokenizer.vocabSize}, ` +
    `${charsPerToken.toFixed(2)} characters per token, ${train.length.toLocaleString('ru-RU')} train tokens`,
);
console.log(
  `[${model.name}] ${modelSettings.layers} blocks × ${modelSettings.heads} heads ` +
    `(${modelSettings.kvHeads ?? modelSettings.heads} with own keys and values), ` +
    `C = ${modelSettings.embedSize}, context ${modelSettings.contextSize}, ` +
    `positions: ${modelSettings.positional}, norm: ${modelSettings.norm ?? 'layer'}, ` +
    `feed-forward: ${modelSettings.feedForward ?? 'gelu'}, ` +
    `${modelSettings.tieEmbeddings ? 'tied' : 'own'} output layer, ` +
    `${model.parameterCount().toLocaleString('ru-RU')} parameters`,
);
console.log(
  `AdamW (weight decay ${settings.adamW.weightDecay}), lr warmup ${warmupSteps} steps to ${max}, ` +
    `cosine to ${min}, clip ${settings.clipNorm}. ${workers} worker(s) on ${backend}.` +
    (checkpoint ? ` Resuming from step ${checkpoint.step}.` : '') +
    '\nLoss per character = loss per token / characters per token; ' +
    'step 8 (BPE, GPT-2 style) reached 1.266 per character\n',
);

let bestVal = checkpoint ? ((await best.load())?.valLoss ?? Infinity) : Infinity;
const startStep = checkpoint?.step ?? 0;
const estimator = new LossEstimator(settings.evalBatches, settings.batchSize, settings.blockSize);
await new TrainModel(
  model,
  trainer,
  estimator,
  settings,
  trainer, // evaluation runs in the worker (on the GPU), not on the main thread
).execute(
  { train, val },
  // A different stream of batches after a resume, so the same ones are not repeated.
  new Random(seed + startStep),
  async (r) => {
    const stats = trainer.lastStep;
    console.log(
      `step ${String(r.step).padStart(5)}: train ${r.trainLoss.toFixed(3)}, val ${r.valLoss.toFixed(3)} ` +
        `(${(r.valLoss / charsPerToken).toFixed(3)} per char)` +
        (stats
          ? `  lr ${stats.learningRate.toExponential(1)}, |g| ${stats.gradNorm.toFixed(2)}`
          : '') +
        (r.msPerStep ? `  (${r.msPerStep.toFixed(0)} ms/step)` : ''),
    );
    if (averageEvaluator) {
      // Own random stream: evaluating the average must not change the training batches.
      const emaVal = await estimator.estimateAsync(averageEvaluator, val, new Random(r.step));
      console.log(
        `             EMA of the weights: val ${(emaVal / charsPerToken).toFixed(3)} per char`,
      );
      const weights = trainer.averagedWeights()!;
      await averaged.save({
        model: spec,
        step: r.step,
        valLoss: emaVal,
        ...trainer.snapshot(),
        weights,
      });
    }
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
  `\nCheckpoints: ${checkpointDir} (last), ${checkpointDir}-best ` +
    `(val ${bestVal.toFixed(3)}, ${(bestVal / charsPerToken).toFixed(3)} per char)` +
    (averageEvaluator ? `, ${checkpointDir}-ema (average of the weights)` : ''),
);

const generator = new GenerateText(model, tokenizer);
for (const temperature of [0.5, 0.8]) {
  const sampler = new Sampler({ temperature, topK: 0 }, new Random(seed));
  const text = generator.execute(config.generation.prompt, config.generation.maxTokens, sampler);
  console.log(`\n--- temperature ${temperature} ---\n${text}`);
}

// For every layer and head: how far back does attention look on average?
const probe = tokenizer.encode(settings.probe);
const labels = [...probe].map((id) => JSON.stringify(tokenizer.decode([id])));
const width = Math.max(...labels.map((l) => l.length));
const maps = model.attentionMaps(probe);
console.log(
  `\nProbe ${JSON.stringify(settings.probe)} = ${probe.length} tokens: ${labels.join(' ')}`,
);
console.log('Mean attention distance (tokens back) per head:');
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
    console.log(`\nlayer ${l + 1}, head ${h + 1}:`);
    head.forEach((row, i) =>
      console.log(` ${labels[i].padStart(width)}  ${row.map(shade).join('')}`),
    );
  }),
);
