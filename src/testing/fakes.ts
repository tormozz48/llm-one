import { Corpus } from '../domain/corpus/Corpus.js';
import type { Document } from '../domain/corpus/Document.js';
import type { CorpusRepository, DocumentSource } from '../domain/corpus/ports.js';
import type { Batch } from '../domain/dataset/Batch.js';
import type {
  CachingLanguageModel,
  InferenceSession,
  LanguageModel,
  ModelTrainer,
} from '../domain/model/LanguageModel.js';
import type { Tokenizer } from '../domain/tokenizer/Tokenizer.js';
import type { TokenizerRepository } from '../domain/tokenizer/ports.js';

/** In-memory test doubles for the domain ports. */

export class InMemoryDocumentSource implements DocumentSource {
  readonly loaded: string[] = [];

  constructor(private readonly documents: readonly Document[]) {}

  async listIds(): Promise<string[]> {
    return this.documents.map((d) => d.id);
  }

  async load(id: string): Promise<Document> {
    this.loaded.push(id);
    const doc = this.documents.find((d) => d.id === id);
    if (!doc) throw new Error(`unknown document ${id}`);
    return doc;
  }
}

export class InMemoryCorpusRepository implements CorpusRepository {
  constructor(public corpus: Corpus = new Corpus('')) {}

  async save(corpus: Corpus): Promise<void> {
    this.corpus = corpus;
  }

  async load(): Promise<Corpus> {
    return this.corpus;
  }
}

export class InMemoryTokenizerRepository implements TokenizerRepository {
  constructor(public tokenizer?: Tokenizer) {}

  async save(tokenizer: Tokenizer): Promise<void> {
    this.tokenizer = tokenizer;
  }

  async load(): Promise<Tokenizer> {
    if (!this.tokenizer) throw new Error('no tokenizer saved');
    return this.tokenizer;
  }
}

/** Always predicts `next` with certainty; records the contexts it was asked about. */
export class FixedNextTokenModel implements LanguageModel {
  readonly name = 'fixed';
  readonly contexts: number[][] = [];

  constructor(
    readonly vocabSize: number,
    readonly contextSize: number,
    private readonly next: number,
  ) {}

  parameterCount(): number {
    return 0;
  }

  nextTokenLogits(context: ArrayLike<number>): Float32Array {
    this.contexts.push(Array.from(context));
    const logits = new Float32Array(this.vocabSize).fill(-1e9);
    logits[this.next] = 0;
    return logits;
  }

  loss(_batch: Batch): number {
    return 1;
  }
}

/**
 * Like FixedNextTokenModel, with a cache: records what each session was fed, and how
 * many sessions are still open.
 */
export class FixedCachingModel extends FixedNextTokenModel implements CachingLanguageModel {
  readonly feeds: number[][][] = [];
  openSessions = 0;

  startSession(): InferenceSession {
    const fed: number[][] = [];
    this.feeds.push(fed);
    this.openSessions++;
    let length = 0;
    let open = true;
    return {
      get length() {
        return length;
      },
      feed: (ids) => {
        if (length + ids.length > this.contextSize) throw new Error('cache overflow');
        fed.push(Array.from(ids));
        length += ids.length;
        return this.nextTokenLogits([]);
      },
      dispose: () => {
        if (open) this.openSessions--;
        open = false;
      },
    };
  }
}

export class CountingTrainer implements ModelTrainer {
  steps = 0;

  step(_batch: Batch): number {
    this.steps++;
    return 1;
  }
}
