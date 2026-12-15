import type { CorpusRepository } from '../../domain/corpus/ports.js';
import { TokenDataset } from '../../domain/dataset/TokenDataset.js';
import type { TokenizerRepository } from '../../domain/tokenizer/ports.js';
import type { TokenIds } from '../../domain/tokenizer/Tokenizer.js';
import type { DatasetSettings, PreparedDataset } from './PrepareDataset.js';

/** The train and validation tokens of one source of the corpus (e.g. literature or Wikipedia). */
export interface SourceSplit {
  name: string;
  train: TokenDataset;
  val: TokenDataset;
  charsPerToken: number;
}

export type LoadedDataset = Omit<PreparedDataset, 'unknownTokens'> & {
  sources: SourceSplit[];
};

/** Use case: load the saved tokenizer, encode the corpus and split it into train/val. */
export class LoadDataset {
  constructor(
    private readonly corpora: CorpusRepository,
    private readonly tokenizers: TokenizerRepository,
    private readonly settings: DatasetSettings,
  ) {}

  async execute(): Promise<LoadedDataset> {
    const tokenizer = await this.tokenizers.load();
    const { text, sources } = await this.corpora.load();
    const { chunkSize, valEvery } = this.settings;
    // Each source is encoded on its own so that its token range is known. Ranges start at
    // a document separator, so the tokens are the same as for the whole text.
    const ranges = sources.length > 0 ? sources : [{ name: 'all', start: 0, end: text.length }];
    const parts = ranges.map((r) => tokenizer.encode(text.slice(r.start, r.end)));
    const all = new TokenDataset(concat(parts));
    const { train, val } = all.split(chunkSize, valEvery);
    let offset = 0;
    const sourceSets = ranges.map((r, i): SourceSplit => {
      const from = offset;
      offset += parts[i].length;
      return {
        name: r.name,
        ...all.splitRange(chunkSize, valEvery, from, offset),
        charsPerToken: (r.end - r.start) / parts[i].length,
      };
    });
    const charsPerToken = text.length / all.length;
    return { tokenizer, train, val, charsPerToken, sources: sourceSets };
  }
}

function concat(parts: readonly TokenIds[]): Uint16Array {
  const tokens = new Uint16Array(parts.reduce((n, p) => n + p.length, 0));
  let offset = 0;
  for (const p of parts) {
    tokens.set(p, offset);
    offset += p.length;
  }
  return tokens;
}
