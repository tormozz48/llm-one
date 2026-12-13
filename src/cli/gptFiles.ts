import { config } from '../config.js';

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
