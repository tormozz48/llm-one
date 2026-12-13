import { GenerateText } from '../application/generation/GenerateText.js';
import { config } from '../config.js';
import { Random } from '../domain/dataset/Random.js';
import { Sampler } from '../domain/generation/Sampler.js';
import { createModel, type ModelSpec } from '../infrastructure/parallel/ModelSpec.js';
import { gptFiles } from './gptFiles.js';
import { TensorBackend } from '../infrastructure/tensor/TensorBackend.js';
import { FileTokenizerRepository } from '../infrastructure/tokenizer/FileTokenizerRepository.js';
import { FileCheckpointRepository } from '../infrastructure/training/FileCheckpointRepository.js';

// Usage: npm run generate [-- "prompt" [temperature [tokens]]] [-- --char]
const args = process.argv.slice(2);
const kind = args.includes('--char') ? 'char' : config.gpt.tokenizer;
const [prompt = config.generation.prompt, temperature = '0.7', tokens = '200'] = args.filter(
  (a) => a !== '--char',
);
const { tokenizerFile, checkpointDir } = gptFiles(kind);

await new TensorBackend().init();
const dir = `${checkpointDir}-best`;
const checkpoint = await new FileCheckpointRepository(dir).load();
if (!checkpoint) throw new Error(`no checkpoint in ${dir}: run npm run train-gpt first`);

const model = createModel(checkpoint.model as ModelSpec);
model.setWeights(checkpoint.weights);
const tokenizer = await new FileTokenizerRepository(tokenizerFile).load();
console.log(
  `[${model.name}] checkpoint from step ${checkpoint.step}, val ${checkpoint.valLoss.toFixed(3)}, ` +
    `temperature ${temperature}\n`,
);
const sampler = new Sampler({ temperature: Number(temperature), topK: 0 }, new Random(Date.now()));
console.log(new GenerateText(model, tokenizer).execute(prompt, Number(tokens), sampler));
