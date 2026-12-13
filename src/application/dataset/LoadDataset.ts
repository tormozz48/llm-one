import type { CorpusRepository } from '../../domain/corpus/ports.js';
import { TokenDataset } from '../../domain/dataset/TokenDataset.js';
import type { TokenizerRepository } from '../../domain/tokenizer/ports.js';
import type { DatasetSettings, PreparedDataset } from './PrepareDataset.js';

/** Use case: load the saved tokenizer, encode the corpus and split it into train/val. */
export class LoadDataset {
  constructor(
    private readonly corpora: CorpusRepository,
    private readonly tokenizers: TokenizerRepository,
    private readonly settings: DatasetSettings,
  ) {}

  async execute(): Promise<Omit<PreparedDataset, 'unknownTokens'>> {
    const tokenizer = await this.tokenizers.load();
    const { text } = await this.corpora.load();
    const tokens = tokenizer.encode(text);
    const { train, val } = new TokenDataset(tokens).split(
      this.settings.chunkSize,
      this.settings.valEvery,
    );
    return { tokenizer, train, val, charsPerToken: text.length / tokens.length };
  }
}
