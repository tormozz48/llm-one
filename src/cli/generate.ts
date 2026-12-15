import { GenerateText } from '../application/generation/GenerateText.js';
import { config } from '../config.js';
import { Random } from '../domain/dataset/Random.js';
import { Sampler } from '../domain/generation/Sampler.js';
import { TensorBackend } from '../infrastructure/tensor/TensorBackend.js';
import { loadBestGpt } from './gptFiles.js';

// Usage: npm run generate [-- "prompt" [temperature [tokens [top-p]]]] [-- --char] [-- --int8|--int4]
//   [-- --from=checkpoint-dir] [-- --seed=N]
const args = process.argv.slice(2);
const kind = args.includes('--char') ? 'char' : config.gpt.tokenizer;
const flags = ['--char', '--int8', '--int4'];
const bits = args.includes('--int8') ? 8 : args.includes('--int4') ? 4 : undefined;
const option = (name: string) =>
  args.find((a) => a.startsWith(`--${name}=`))?.slice(name.length + 3);
const from = option('from');
const seed = option('seed');
const g = config.generation;
const [prompt = g.prompt, temperature = g.temperature, tokens = g.maxTokens, topP = g.topP] = args
  .filter((a) => !flags.includes(a) && !a.startsWith('--from=') && !a.startsWith('--seed='))
  .map((a, i) => (i === 0 ? a : Number(a))) as [string?, number?, number?, number?];

await new TensorBackend().init();
const { model, tokenizer, checkpoint } = await loadBestGpt(kind, from ? undefined : bits, from);
console.log(
  `[${model.name}${bits ? `, int${bits}` : ''}] checkpoint from step ${checkpoint.step}, ` +
    `val ${checkpoint.valLoss.toFixed(3)}; ` +
    `temperature ${temperature}, top-p ${topP}\n`,
);
const sampler = new Sampler(
  { temperature, topK: 0, topP },
  new Random(seed ? Number(seed) : Date.now()),
);
const started = performance.now();
console.log(new GenerateText(model, tokenizer).execute(prompt, tokens, sampler));
const ms = (performance.now() - started) / tokens;
console.log(`\n(${tokens} tokens, ${ms.toFixed(1)} ms per token with the KV cache)`);
