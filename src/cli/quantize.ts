import { GenerateText } from '../application/generation/GenerateText.js';
import { LoadDataset } from '../application/dataset/LoadDataset.js';
import { config } from '../config.js';
import { Random } from '../domain/dataset/Random.js';
import { Sampler } from '../domain/generation/Sampler.js';
import { LossEstimator } from '../domain/model/LossEstimator.js';
import {
  dequantizeWeights,
  quantizeWeights,
  storedBytes,
} from '../domain/quantization/QuantizedModel.js';
import { type QuantBits, Quantizer } from '../domain/quantization/Quantizer.js';
import { FileCorpusRepository } from '../infrastructure/corpus/FileCorpusRepository.js';
import { FileQuantizedModelRepository } from '../infrastructure/quantization/FileQuantizedModelRepository.js';
import { TensorBackend } from '../infrastructure/tensor/TensorBackend.js';
import { FileTokenizerRepository } from '../infrastructure/tokenizer/FileTokenizerRepository.js';
import { gptFiles, loadBestGpt, quantizedDir } from './gptFiles.js';

// Usage: npm run quantize
// Quantizes the best GPT checkpoint to int8 and int4, compares size and val loss with
// float32, and saves the grouped variants for npm run generate -- --int8 / --int4.
const kind = config.gpt.tokenizer;
const { groupSize, evalBatches, evalBatchSize } = config.quantization;
await new TensorBackend().init();
const { model, tokenizer, checkpoint } = await loadBestGpt(kind);
const { val, charsPerToken } = await new LoadDataset(
  new FileCorpusRepository(config.corpus.file),
  new FileTokenizerRepository(gptFiles(kind).tokenizerFile),
  config.dataset,
).execute();

const estimator = new LossEstimator(evalBatches, evalBatchSize, config.gpt.blockSize);
// The same batches for every variant, so differences are the quantization's only.
const valLoss = (weights: Float32Array[]) => {
  model.setWeights(weights);
  return estimator.estimate(model, val, new Random(config.dataset.seed));
};
const float = checkpoint.weights;
const floatLoss = valLoss(float);
const floatBytes = storedBytes(float);
const kb = (bytes: number) => `${(bytes / 1024).toFixed(0)} KB`.padStart(9);

console.log(
  `[${model.name}] ${model.parameterCount().toLocaleString('ru-RU')} parameters; val loss on ` +
    `${evalBatches} batches × ${evalBatchSize}, per character\n`,
);
console.log('variant                      size     bits/weight   val      change');
const row = (name: string, bytes: number, loss: number) =>
  console.log(
    `${name.padEnd(24)} ${kb(bytes)}   ${((8 * bytes) / model.parameterCount()).toFixed(1).padStart(8)}` +
      `   ${(loss / charsPerToken).toFixed(4)}   ${((loss - floatLoss) / charsPerToken).toFixed(4).padStart(7)}`,
  );
row('float32', floatBytes, floatLoss);

const variants: { bits: QuantBits; group: number; save: boolean }[] = [
  { bits: 8, group: Infinity, save: false },
  { bits: 8, group: groupSize, save: true },
  { bits: 4, group: Infinity, save: false },
  { bits: 4, group: groupSize, save: true },
];
for (const { bits, group, save } of variants) {
  const tensors = quantizeWeights(float, new Quantizer(bits, group));
  const name = `int${bits}, ${group === Infinity ? 'one scale per tensor' : `groups of ${group}`}`;
  row(name, storedBytes(tensors), valLoss(dequantizeWeights(tensors)));
  if (!save) continue;
  const { step, valLoss: loss } = checkpoint;
  await new FileQuantizedModelRepository(quantizedDir(kind, bits)).save({
    model: checkpoint.model,
    step,
    valLoss: loss,
    tensors,
  });
}

console.log(`\nSaved ${quantizedDir(kind, 8)} and ${quantizedDir(kind, 4)}.`);
console.log('Generation from each (temperature 0.8, top-p 0.95, same random seed):');
for (const bits of [undefined, 8, 4] as const) {
  const loaded = await loadBestGpt(kind, bits);
  const sampler = new Sampler({ temperature: 0.8, topK: 0, topP: 0.95 }, new Random(5));
  const generator = new GenerateText(loaded.model, tokenizer);
  generator.execute(config.generation.prompt, 5, sampler); // warm-up
  const started = performance.now();
  const text = generator.execute(config.generation.prompt, 120, sampler);
  const ms = (performance.now() - started) / 120;
  console.log(
    `\n--- ${bits ? `int${bits}` : 'float32'} (${ms.toFixed(1)} ms per token) ---\n${text}`,
  );
}
