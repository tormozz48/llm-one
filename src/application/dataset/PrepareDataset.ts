import type { CorpusRepository } from '../../domain/corpus/ports.js';
import { TokenDataset } from '../../domain/dataset/TokenDataset.js';
import { CharTokenizer } from '../../domain/tokenizer/CharTokenizer.js';
import type { TokenizerRepository } from '../../domain/tokenizer/ports.js';

export interface DatasetSettings {
  minCharCount: number;
  chunkSize: number;
  valEvery: number;
}

export interface PreparedDataset {
  tokenizer: CharTokenizer;
  train: TokenDataset;
  val: TokenDataset;
  unknownTokens: number;
}

/** Use case: build the vocabulary from the corpus, save it, encode and split the text. */
export class PrepareDataset {
  constructor(
    private readonly corpora: CorpusRepository,
    private readonly tokenizers: TokenizerRepository,
    private readonly settings: DatasetSettings,
  ) {}

  async execute(): Promise<PreparedDataset> {
    const { text } = await this.corpora.load();
    const tokenizer = CharTokenizer.fromText(text, this.settings.minCharCount);
    await this.tokenizers.save(tokenizer);

    const tokens = tokenizer.encode(text);
    const unknownTokens = tokens.filter((id) => id === CharTokenizer.UNK_ID).length;
    const { train, val } = new TokenDataset(tokens).split(
      this.settings.chunkSize,
      this.settings.valEvery,
    );
    return { tokenizer, train, val, unknownTokens };
  }
}
