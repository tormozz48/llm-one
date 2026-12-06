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
} as const;
