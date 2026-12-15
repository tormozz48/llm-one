import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { Corpus } from '../domain/corpus/Corpus.js';
import { Document } from '../domain/corpus/Document.js';
import { TextNormalizer } from '../domain/corpus/TextNormalizer.js';
import { Random } from '../domain/dataset/Random.js';
import { TokenDataset } from '../domain/dataset/TokenDataset.js';
import { Sampler } from '../domain/generation/Sampler.js';
import { LossEstimator } from '../domain/model/LossEstimator.js';
import { CharTokenizer, CharTokenizerTrainer } from '../domain/tokenizer/CharTokenizer.js';
import {
  CountingTrainer,
  FixedCachingModel,
  FixedNextTokenModel,
  InMemoryCorpusRepository,
  InMemoryDocumentSource,
  InMemoryTokenizerRepository,
} from '../testing/fakes.js';
import { BuildCorpus } from './corpus/BuildCorpus.js';
import { LoadDataset } from './dataset/LoadDataset.js';
import { PrepareDataset } from './dataset/PrepareDataset.js';
import { GenerateText } from './generation/GenerateText.js';
import { TrainModel, type TrainingReport } from './training/TrainModel.js';

describe('BuildCorpus', () => {
  it('loads every document in order, normalizes and saves the corpus', async () => {
    const source = new InMemoryDocumentSource([
      new Document('b', 'A', ' второй\r\n'),
      new Document('a', 'A', 'первый  '),
    ]);
    const repo = new InMemoryCorpusRepository();
    const progress: number[] = [];
    const corpus = await new BuildCorpus(source, new TextNormalizer(), repo, 2).execute((p) =>
      progress.push(p.loaded),
    );
    assert.equal(corpus.text, `второй${Corpus.DOCUMENT_SEPARATOR}первый`);
    assert.equal(repo.corpus, corpus);
    assert.deepEqual(progress, [1, 2]);
  });

  it('records the character range of each source', async () => {
    const source = new InMemoryDocumentSource([
      new Document('a', 'Chekhov', 'рассказ'),
      new Document('b', 'Wikipedia', 'статья'),
      new Document('c', 'Wikipedia', 'ещё'),
    ]);
    const useCase = new BuildCorpus(source, new TextNormalizer(), new InMemoryCorpusRepository());
    const corpus = await useCase.execute(undefined, (d) => d.author);
    // The separator before a source's first document belongs to that source.
    assert.deepEqual(corpus.sources, [
      { name: 'Chekhov', start: 0, end: 7 },
      { name: 'Wikipedia', start: 7, end: corpus.length },
    ]);
    assert.equal(corpus.text.slice(7, 13), `${Corpus.DOCUMENT_SEPARATOR}ста`);
  });
});

describe('PrepareDataset and LoadDataset', () => {
  const text = 'абв'.repeat(100) + 'ж';
  const settings = { chunkSize: 30, valEvery: 5 };

  it('builds and saves the vocabulary, encodes and splits the corpus', async () => {
    const tokenizers = new InMemoryTokenizerRepository();
    const result = await new PrepareDataset(
      new InMemoryCorpusRepository(new Corpus(text)),
      tokenizers,
      new CharTokenizerTrainer(2),
      settings,
    ).execute();
    assert.deepEqual((result.tokenizer as CharTokenizer).chars, ['а', 'б', 'в']);
    assert.equal(result.charsPerToken, 1);
    assert.equal(tokenizers.tokenizer, result.tokenizer);
    assert.equal(result.unknownTokens, 1);
    assert.equal(result.train.length + result.val.length, text.length);
    assert.equal(result.val.length, 60);
  });

  it('LoadDataset reuses the saved vocabulary', async () => {
    const saved = new CharTokenizer(['а', 'б']);
    const result = await new LoadDataset(
      new InMemoryCorpusRepository(new Corpus(text)),
      new InMemoryTokenizerRepository(saved),
      settings,
    ).execute();
    assert.equal(result.tokenizer, saved);
    assert.equal(result.train.length + result.val.length, text.length);
  });

  it('LoadDataset gives the validation part of every source of the corpus', async () => {
    const sources = [
      { name: 'A', start: 0, end: 200 },
      { name: 'B', start: 200, end: text.length },
    ];
    const result = await new LoadDataset(
      new InMemoryCorpusRepository(new Corpus(text, sources)),
      new InMemoryTokenizerRepository(new CharTokenizer(['а', 'б', 'в'])),
      settings,
    ).execute();
    // Validation chunks are tokens [120, 150) and [270, 300): one in each source.
    assert.deepEqual(
      result.sources.map((s) => [s.name, s.train.length, s.val.length, s.charsPerToken]),
      [
        ['A', 170, 30, 1],
        ['B', 71, 30, 1],
      ],
    );
    assert.deepEqual([...result.sources[1].val.tokens], [...result.val.tokens.subarray(30)]);
  });
});

describe('GenerateText', () => {
  const tokenizer = new CharTokenizer(['а', 'б', 'в']);

  it('appends maxTokens sampled tokens to the prompt', () => {
    const model = new FixedNextTokenModel(tokenizer.vocabSize, 2, 3);
    const sampler = new Sampler({ temperature: 1, topK: 0 }, new Random(1));
    const text = new GenerateText(model, tokenizer).execute('аб', 3, sampler);
    assert.equal(text, 'абввв');
  });

  it('crops the context to the model context size', () => {
    const model = new FixedNextTokenModel(tokenizer.vocabSize, 2, 1);
    const sampler = new Sampler({ temperature: 1, topK: 0 }, new Random(1));
    new GenerateText(model, tokenizer).execute('абв', 2, sampler);
    assert.deepEqual(model.contexts, [
      [2, 3],
      [3, 1],
    ]);
  });

  it('with a cache reads the prompt once, then one token per step', () => {
    const model = new FixedCachingModel(tokenizer.vocabSize, 8, 3);
    const sampler = new Sampler({ temperature: 1, topK: 0 }, new Random(1));
    const text = new GenerateText(model, tokenizer).execute('аб', 3, sampler);
    assert.equal(text, 'абввв');
    assert.deepEqual(model.feeds, [[[1, 2], [3], [3]]]);
    assert.equal(model.openSessions, 0);
    assert.equal(model.contexts.length, 3); // logits only, no full-context passes
  });

  it('rebuilds a full cache from the last half of the text', () => {
    const model = new FixedCachingModel(tokenizer.vocabSize, 4, 3);
    const sampler = new Sampler({ temperature: 1, topK: 0 }, new Random(1));
    new GenerateText(model, tokenizer).execute('абва', 3, sampler);
    // context 4 is full after the prompt: next sessions start from the last 2 tokens
    assert.deepEqual(model.feeds, [[[1, 2, 3, 1]], [[1, 3], [3]]]);
    assert.equal(model.openSessions, 0);
  });

  it('can be told not to use the cache; an empty prompt is an error', () => {
    const model = new FixedCachingModel(tokenizer.vocabSize, 8, 3);
    const sampler = new Sampler({ temperature: 1, topK: 0 }, new Random(1));
    new GenerateText(model, tokenizer).execute('а', 2, sampler, { cache: false });
    assert.deepEqual(model.feeds, []);
    assert.throws(() => new GenerateText(model, tokenizer).execute('', 2, sampler), /prompt/);
  });
});

describe('TrainModel', () => {
  it('takes `steps` training steps and reports every evalInterval and at the end', async () => {
    const data = new TokenDataset(Uint16Array.from({ length: 200 }, (_, i) => i % 4));
    const trainer = new CountingTrainer();
    const reports: TrainingReport[] = [];
    await new TrainModel(new FixedNextTokenModel(4, 1, 0), trainer, new LossEstimator(2, 2, 4), {
      steps: 25,
      batchSize: 2,
      blockSize: 4,
      evalInterval: 10,
    }).execute({ train: data, val: data }, new Random(1), (r) => reports.push(r));
    assert.equal(trainer.steps, 25);
    assert.deepEqual(
      reports.map((r) => r.step),
      [0, 10, 20, 25],
    );
    assert.ok(reports.every((r) => r.trainLoss === 1 && r.valLoss === 1));
  });

  it('continues from startStep and awaits async reports', async () => {
    const data = new TokenDataset(Uint16Array.from({ length: 200 }, (_, i) => i % 4));
    const trainer = new CountingTrainer();
    const saved: number[] = [];
    await new TrainModel(new FixedNextTokenModel(4, 1, 0), trainer, new LossEstimator(2, 2, 4), {
      steps: 25,
      batchSize: 2,
      blockSize: 4,
      evalInterval: 10,
    }).execute(
      { train: data, val: data },
      new Random(1),
      async (r) => {
        await Promise.resolve();
        saved.push(r.step);
      },
      20,
    );
    assert.equal(trainer.steps, 5);
    assert.deepEqual(saved, [20, 25]);
  });

  it('evaluates with the given evaluator instead of the model', async () => {
    const data = new TokenDataset(Uint16Array.from({ length: 200 }, (_, i) => i % 4));
    const reports: TrainingReport[] = [];
    const evaluator = { loss: async () => 0.5 };
    await new TrainModel(
      new FixedNextTokenModel(4, 1, 0),
      new CountingTrainer(),
      new LossEstimator(2, 2, 4),
      { steps: 10, batchSize: 2, blockSize: 4, evalInterval: 10 },
      evaluator,
    ).execute({ train: data, val: data }, new Random(1), (r) => reports.push(r));
    assert.ok(reports.every((r) => r.trainLoss === 0.5 && r.valLoss === 0.5));
  });
});
