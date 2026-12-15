import { LoadDataset } from '../application/dataset/LoadDataset.js';
import { GenerateText } from '../application/generation/GenerateText.js';
import { TrainModel } from '../application/training/TrainModel.js';
import { config } from '../config.js';
import { Random } from '../domain/dataset/Random.js';
import { Sampler } from '../domain/generation/Sampler.js';
import { LossEstimator } from '../domain/model/LossEstimator.js';
import { WarmupCosineSchedule } from '../domain/training/LearningRateSchedule.js';
import { FileCorpusRepository } from '../infrastructure/corpus/FileCorpusRepository.js';
import { createModel, type ModelSpec } from '../infrastructure/parallel/ModelSpec.js';
import { ParallelTrainer } from '../infrastructure/parallel/ParallelTrainer.js';
import { TensorBackend } from '../infrastructure/tensor/TensorBackend.js';
import { FileTokenizerRepository } from '../infrastructure/tokenizer/FileTokenizerRepository.js';
import { FileCheckpointRepository } from '../infrastructure/training/FileCheckpointRepository.js';
import { gptFiles } from './gptFiles.js';

// Usage: npm run finetune [-- steps=N] [-- lr=X] [-- from=checkpoint-dir] [-- source=all] [-- ctx=N]
// Step 19: continues training a GPT trained on the whole corpus on one source only
// (literature by default), with a small learning rate and a fresh optimizer.
// `source=all` continues on the whole corpus instead: the control experiment.
// `ctx=N` (step 20) extends the context to N tokens: RoPE has no weights per position, so
// the same weights work with a longer context and only need to get used to it.
const args = process.argv.slice(2);
const arg = (name: string) => args.find((a) => a.startsWith(`${name}=`))?.slice(name.length + 1);
const settings = config.finetune;
const steps = Number(arg('steps') ?? settings.steps);
const maxLr = Number(arg('lr') ?? settings.learningRate.max);
const minLr = maxLr * settings.learningRate.minRatio;
const kind = config.gpt.tokenizer;
const { checkpointDir, tokenizerFile } = gptFiles(kind);
const from = arg('from') ?? `${checkpointDir}-best`;
const { seed } = config.dataset;

await new TensorBackend().init();
const { tokenizer, sources, train, val, charsPerToken } = await new LoadDataset(
  new FileCorpusRepository(config.corpus.file),
  new FileTokenizerRepository(tokenizerFile),
  config.dataset,
).execute();
const sourceName = arg('source') ?? settings.source;
const source =
  sourceName === 'all'
    ? { name: 'all', train, val, charsPerToken }
    : sources.find((s) => s.name === sourceName);
if (!source) throw new Error(`no source ${sourceName}: rebuild the corpus with npm run data`);

const checkpoint = await new FileCheckpointRepository(from).load();
if (!checkpoint) throw new Error(`no checkpoint in ${from}: run npm run train-gpt first`);
const saved = checkpoint.model as ModelSpec;
const ctx = arg('ctx');
const spec = (
  ctx ? { ...saved, settings: { ...saved.settings, contextSize: Number(ctx) } } : saved
) as ModelSpec;
const model = createModel(spec);
model.setWeights(checkpoint.weights);

const backend = (await TensorBackend.webgpuAvailable()) ? 'webgpu' : 'wasm';
const { workers, adamW, clipNorm, emaDecay } = config.gpt;
// The same number of tokens per step whatever the context.
const blockSize = ctx ? Number(ctx) : config.gpt.blockSize;
const batchSize = Math.round((config.gpt.batchSize * config.gpt.blockSize) / blockSize);
const trainer = await ParallelTrainer.create(model, spec, {
  workers: workers[backend],
  backend,
  learningRate: new WarmupCosineSchedule(maxLr, minLr, settings.learningRate.warmupSteps, steps),
  adamW,
  clipNorm,
  emaDecay,
});
const dir = `${checkpointDir}-finetune`;
const latest = new FileCheckpointRepository(dir);
const averaged = new FileCheckpointRepository(`${dir}-ema`);
const averageEvaluator = trainer.averageEvaluator();
const perChar = (loss: number) => (loss / source.charsPerToken).toFixed(3);

console.log(
  `Fine-tuning ${from} (step ${checkpoint.step}) on ${source.name}: ` +
    `${source.train.length.toLocaleString('ru-RU')} train tokens, ${steps} steps, ` +
    `lr warmup ${settings.learningRate.warmupSteps} to ${maxLr}, cosine to ${minLr}\n`,
);
const estimator = new LossEstimator(config.gpt.evalBatches, batchSize, blockSize);
await new TrainModel(
  model,
  trainer,
  estimator,
  { steps, batchSize, blockSize, evalInterval: settings.evalInterval },
  trainer,
).execute({ train: source.train, val: source.val }, new Random(seed + 19), async (r) => {
  let line =
    `step ${String(r.step).padStart(5)}: ${source.name} train ${perChar(r.trainLoss)}, ` +
    `val ${perChar(r.valLoss)} per char`;
  if (averageEvaluator) {
    const emaVal = await estimator.estimateAsync(averageEvaluator, source.val, new Random(r.step));
    line += `, EMA val ${perChar(emaVal)}`;
    const weights = trainer.averagedWeights()!;
    await averaged.save({
      model: spec,
      step: r.step,
      valLoss: emaVal,
      ...trainer.snapshot(),
      weights,
    });
  }
  console.log(line + (r.msPerStep ? `  (${r.msPerStep.toFixed(0)} ms/step)` : ''));
  await latest.save({ model: spec, step: r.step, valLoss: r.valLoss, ...trainer.snapshot() });
});
await trainer.close();
console.log(
  `\nSaved ${dir} and ${dir}-ema. Compare with: npm run evaluate -- ${from} ${dir} ${dir}-ema`,
);

const sampler = new Sampler({ temperature: 0.8, topK: 0, topP: 0.95 }, new Random(seed));
const text = new GenerateText(model, tokenizer).execute(config.generation.prompt, 200, sampler);
console.log(`\n--- temperature 0.8, top-p 0.95 ---\n${text}`);
