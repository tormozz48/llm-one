import { config } from '../config.js';
import { createModel, type ModelSpec } from '../infrastructure/parallel/ModelSpec.js';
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

/** The best checkpoint of a GPT trained on `kind` tokens, with its tokenizer. */
export async function loadBestGpt(kind: TokenizerKind) {
  const { tokenizerFile, checkpointDir } = gptFiles(kind);
  const dir = `${checkpointDir}-best`;
  const checkpoint = await new FileCheckpointRepository(dir).load();
  if (!checkpoint) throw new Error(`no checkpoint in ${dir}: run npm run train-gpt first`);
  const model = createModel(checkpoint.model as ModelSpec);
  model.setWeights(checkpoint.weights);
  const tokenizer = await new FileTokenizerRepository(tokenizerFile).load();
  return { model, tokenizer, checkpoint };
}
