import type { CorpusRepository } from '../../domain/corpus/ports.js';
import { TokenDataset } from '../../domain/dataset/TokenDataset.js';
import type { CharTokenizer } from '../../domain/tokenizer/CharTokenizer.js';
import type { TokenizerRepository } from '../../domain/tokenizer/ports.js';
import type { DatasetSettings, PreparedDataset } from './PrepareDataset.js';

/** Use case: load the saved vocabulary, encode the corpus and split it into train/val. */
export class LoadDataset {
  constructor(
    private readonly corpora: CorpusRepository,
    private readonly tokenizers: TokenizerRepository,
    private readonly settings: DatasetSettings,
  ) {}

  async execute(): Promise<Omit<PreparedDataset, 'unknownTokens'>> {
    const tokenizer: CharTokenizer = await this.tokenizers.load();
    const { text } = await this.corpora.load();
    const { train, val } = new TokenDataset(tokenizer.encode(text)).split(
      this.settings.chunkSize,
      this.settings.valEvery,
    );
    return { tokenizer, train, val };
  }
}
