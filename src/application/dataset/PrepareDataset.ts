import type { CorpusRepository } from '../../domain/corpus/ports.js';
import { TokenDataset } from '../../domain/dataset/TokenDataset.js';
import { CharTokenizer } from '../../domain/tokenizer/CharTokenizer.js';
import type { TokenizerRepository, TokenizerTrainer } from '../../domain/tokenizer/ports.js';
import type { Tokenizer } from '../../domain/tokenizer/Tokenizer.js';

export interface DatasetSettings {
  chunkSize: number;
  valEvery: number;
}

export interface PreparedDataset {
  tokenizer: Tokenizer;
  train: TokenDataset;
  val: TokenDataset;
  /** Average characters of text per token: 1 for characters, more for BPE. */
  charsPerToken: number;
  unknownTokens: number;
}

/** Use case: train a tokenizer on the corpus, save it, encode and split the text. */
export class PrepareDataset {
  constructor(
    private readonly corpora: CorpusRepository,
    private readonly tokenizers: TokenizerRepository,
    private readonly trainer: TokenizerTrainer,
    private readonly settings: DatasetSettings,
  ) {}

  async execute(): Promise<PreparedDataset> {
    const { text } = await this.corpora.load();
    const tokenizer = this.trainer.train(text);
    await this.tokenizers.save(tokenizer);
    const tokens = tokenizer.encode(text);
    const unknownTokens = tokens.filter((id) => id === CharTokenizer.UNK_ID).length;
    const { train, val } = new TokenDataset(tokens).split(
      this.settings.chunkSize,
      this.settings.valEvery,
    );
    return { tokenizer, train, val, charsPerToken: text.length / tokens.length, unknownTokens };
  }
}
