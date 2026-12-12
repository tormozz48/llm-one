/** Project-wide settings. */
export const config = {
  corpus: {
    authors: ['Pushkin', 'Lermontov', 'Gogol', 'Turgenev', 'Chekhov', 'Tolstoy'],
    rawDir: 'data/raw',
    file: 'data/corpus.txt',
  },
  dataset: {
    tokenizerFile: 'data/tokenizer.json',
    // Characters seen fewer times become <unk>: too rare to learn anything about.
    minCharCount: 50,
    // Every 10th chunk of 100k tokens goes to validation (~10%).
    chunkSize: 100_000,
    valEvery: 10,
    seed: 42,
  },
  bigram: {
    steps: 1000,
    batchSize: 32,
    blockSize: 64,
    learningRate: 0.1,
    evalInterval: 100,
    evalBatches: 20,
  },
  attention: {
    contextSize: 64,
    embedSize: 64,
    headSize: 64,
    steps: 2000,
    batchSize: 32,
    blockSize: 64,
    learningRate: 3e-3,
    evalInterval: 250,
    evalBatches: 20,
    // Text whose attention weights are printed after training.
    probe: 'Мой дядя самых честных правил',
  },
  gpt: {
    contextSize: 64,
    embedSize: 64,
    heads: 4,
    layers: 2,
    /** Worker threads for data-parallel training; 1 = train on the main thread. */
    workers: 4,
    steps: 1500,
    batchSize: 32,
    blockSize: 64,
    learningRate: 3e-3,
    evalInterval: 250,
    evalBatches: 10,
    probe: 'Мой дядя самых честных правил',
  },
  autograd: {
    // The 11 most frequent characters; everything else becomes <unk>, so V = 12.
    alphabet: [' ', 'а', 'в', 'е', 'и', 'л', 'н', 'о', 'р', 'с', 'т'],
    hiddenSize: 16,
    steps: 600,
    batchSize: 8,
    blockSize: 8,
    learningRate: 1.0,
    evalInterval: 200,
    evalBatches: 30,
  },
  generation: {
    prompt: 'Князь ',
    maxTokens: 200,
  },
} as const;
