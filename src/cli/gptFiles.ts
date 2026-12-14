import { config } from '../config.js';
import { dequantizeWeights } from '../domain/quantization/QuantizedModel.js';
import type { QuantBits } from '../domain/quantization/Quantizer.js';
import { createModel, type ModelSpec } from '../infrastructure/parallel/ModelSpec.js';
import { FileQuantizedModelRepository } from '../infrastructure/quantization/FileQuantizedModelRepository.js';
import { FileTokenizerRepository } from '../infrastructure/tokenizer/FileTokenizerRepository.js';
import { FileCheckpointRepository } from '../infrastructure/training/FileCheckpointRepository.js';

export type TokenizerKind = 'bpe' | 'char';

/** Tokenizer file and checkpoint directory of a GPT trained on `kind` tokens. */
export function gptFiles(kind: TokenizerKind): { tokenizerFile: string; checkpointDir: string } {
  const { checkpointDir } = config.gpt;
  return kind === 'bpe'
    ? { tokenizerFile: config.dataset.bpe.file, checkpointDir: `${checkpointDir}-bpe` }
    : { tokenizerFile: config.dataset.tokenizerFile, checkpointDir };
}

/** The argument from `choices` found in `args`, or `fallback`. */
export function pickArg<T extends string>(args: string[], choices: readonly T[], fallback: T): T {
  return choices.find((c) => args.includes(c)) ?? fallback;
}

/** Directory of the best checkpoint quantized to `bits` (written by npm run quantize). */
export function quantizedDir(kind: TokenizerKind, bits: QuantBits): string {
  return `${gptFiles(kind).checkpointDir}-int${bits}`;
}

/**
 * The best checkpoint of a GPT trained on `kind` tokens, with its tokenizer; with
 * `bits`, its quantized copy, dequantized back to float32 weights.
 */
export async function loadBestGpt(kind: TokenizerKind, bits?: QuantBits, from?: string) {
  const { tokenizerFile, checkpointDir } = gptFiles(kind);
  const dir = from ?? (bits ? quantizedDir(kind, bits) : `${checkpointDir}-best`);
  const checkpoint = bits
    ? await loadQuantized(dir)
    : await new FileCheckpointRepository(dir).load();
  if (!checkpoint) {
    throw new Error(`no model in ${dir}: run npm run ${bits ? 'quantize' : 'train-gpt'} first`);
  }
  const model = createModel(checkpoint.model as ModelSpec);
  model.setWeights(checkpoint.weights);
  const tokenizer = await new FileTokenizerRepository(tokenizerFile).load();
  return { model, tokenizer, checkpoint };
}

async function loadQuantized(dir: string) {
  const quantized = await new FileQuantizedModelRepository(dir).load();
  return quantized && { ...quantized, weights: dequantizeWeights(quantized.tensors) };
}
