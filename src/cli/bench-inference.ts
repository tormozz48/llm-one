import { GenerateText } from '../application/generation/GenerateText.js';
import { config } from '../config.js';
import { Random } from '../domain/dataset/Random.js';
import { Sampler } from '../domain/generation/Sampler.js';
import { TensorBackend } from '../infrastructure/tensor/TensorBackend.js';
import type { GptSettings } from '../infrastructure/model/GptModel.js';
import { loadBestGpt } from './gptFiles.js';

// Usage: npm run bench-inference [-- --char]
// Generates the same text with and without the KV cache and compares the time.
const kind = process.argv.includes('--char') ? 'char' : config.gpt.tokenizer;
await new TensorBackend().init();
const { model, tokenizer, checkpoint } = await loadBestGpt(kind);
const generator = new GenerateText(model, tokenizer);
const prompt = config.generation.prompt;
// Greedy decoding (always the most likely token), so both runs must produce the same text.
const greedy = () => new Sampler({ temperature: 1, topK: 1 }, new Random(1));
generator.execute(prompt, 5, greedy()); // warm-up: compile kernels

const {
  layers,
  heads,
  embedSize,
  kvHeads = heads,
} = (checkpoint.model as { settings: GptSettings }).settings;
const cacheBytes = layers * 2 * kvHeads * (embedSize / heads) * model.contextSize * 4;
console.log(
  `[${model.name}] ${kind} tokens, context ${model.contextSize}, greedy decoding; ` +
    `${kvHeads} of ${heads} heads with own keys and values, ` +
    `full KV cache ${(cacheBytes / 1024).toFixed(0)} KB\n`,
);
console.log('tokens  without cache   with cache   speed-up');
let text = { plain: '', cached: '' };
for (const tokens of [32, 64, 128, 256]) {
  const time = (cache: boolean) => {
    const started = performance.now();
    const out = generator.execute(prompt, tokens, greedy(), { cache });
    return { out, ms: (performance.now() - started) / tokens };
  };
  const plain = time(false);
  const cached = time(true);
  text = { plain: plain.out, cached: cached.out };
  console.log(
    `${String(tokens).padStart(6)}  ${plain.ms.toFixed(1).padStart(10)} ms  ` +
      `${cached.ms.toFixed(1).padStart(8)} ms  ${(plain.ms / cached.ms).toFixed(1).padStart(7)}×`,
  );
}
console.log('\nPer-token times. Same text with and without cache within the first context:');
const firstContext = (s: string) => [...tokenizer.encode(s)].slice(0, model.contextSize).join();
console.log(firstContext(text.plain) === firstContext(text.cached) ? '  yes' : '  NO');
console.log(`\n${text.cached}`);
