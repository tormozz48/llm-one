import { GenerateText } from '../application/generation/GenerateText.js';
import { config } from '../config.js';
import { Random } from '../domain/dataset/Random.js';
import { Sampler } from '../domain/generation/Sampler.js';
import { TensorBackend } from '../infrastructure/tensor/TensorBackend.js';
import { loadBestGpt } from './gptFiles.js';

// Usage: npm run generate [-- "prompt" [temperature [tokens [top-p]]]] [-- --char] [-- --int8|--int4]
const args = process.argv.slice(2);
const kind = args.includes('--char') ? 'char' : config.gpt.tokenizer;
const flags = ['--char', '--int8', '--int4'];
const bits = args.includes('--int8') ? 8 : args.includes('--int4') ? 4 : undefined;
const g = config.generation;
const [prompt = g.prompt, temperature = g.temperature, tokens = g.maxTokens, topP = g.topP] = args
  .filter((a) => !flags.includes(a))
  .map((a, i) => (i === 0 ? a : Number(a))) as [string?, number?, number?, number?];

await new TensorBackend().init();
const { model, tokenizer, checkpoint } = await loadBestGpt(kind, bits);
console.log(
  `[${model.name}${bits ? `, int${bits}` : ''}] checkpoint from step ${checkpoint.step}, ` +
    `val ${checkpoint.valLoss.toFixed(3)}; ` +
    `temperature ${temperature}, top-p ${topP}\n`,
);
const sampler = new Sampler({ temperature, topK: 0, topP }, new Random(Date.now()));
const started = performance.now();
console.log(new GenerateText(model, tokenizer).execute(prompt, tokens, sampler));
const ms = (performance.now() - started) / tokens;
console.log(`\n(${tokens} tokens, ${ms.toFixed(1)} ms per token with the KV cache)`);
