import { GenerateText } from '../application/generation/GenerateText.js';
import { config } from '../config.js';
import { Random } from '../domain/dataset/Random.js';
import { Sampler } from '../domain/generation/Sampler.js';
import { createModel, type ModelSpec } from '../infrastructure/parallel/ModelSpec.js';
import { TensorBackend } from '../infrastructure/tensor/TensorBackend.js';
import { FileTokenizerRepository } from '../infrastructure/tokenizer/FileTokenizerRepository.js';
import { FileCheckpointRepository } from '../infrastructure/training/FileCheckpointRepository.js';

// Usage: npm run generate [-- "prompt" [temperature [tokens]]]
const [prompt = config.generation.prompt, temperature = '0.7', tokens = '400'] =
  process.argv.slice(2);

await new TensorBackend().init();
const dir = `${config.gpt.checkpointDir}-best`;
const checkpoint = await new FileCheckpointRepository(dir).load();
if (!checkpoint) throw new Error(`no checkpoint in ${dir}: run npm run train-gpt first`);

const model = createModel(checkpoint.model as ModelSpec);
model.setWeights(checkpoint.weights);
const tokenizer = await new FileTokenizerRepository(config.dataset.tokenizerFile).load();
console.log(
  `[${model.name}] checkpoint from step ${checkpoint.step}, val ${checkpoint.valLoss.toFixed(3)}, ` +
    `temperature ${temperature}\n`,
);
const sampler = new Sampler({ temperature: Number(temperature), topK: 0 }, new Random(Date.now()));
console.log(new GenerateText(model, tokenizer).execute(prompt, Number(tokens), sampler));
