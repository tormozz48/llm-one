/** Project-wide settings. */
export const config = {
  corpus: {
    /**
     * Step 14: all of RusLit (prose, poems, essays; ~37M characters) plus Russian
     * Wikipedia articles up to `wikipedia.maxChars`. Steps 0–13 used only the prose of
     * Pushkin, Lermontov, Gogol, Turgenev, Chekhov and Tolstoy (17M characters).
     */
    ruslit: ['prose/', 'poems/', 'publicism/'],
    wikipedia: {
      url: 'https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.ru/train-00000-of-00021.parquet',
      file: 'data/raw/wikipedia-ru/train-00000-of-00021.parquet',
      maxChars: 210_000_000,
      /** WikiArticleCleaner: skip stubs and list-like articles (~10% of the text). */
      cleaner: { minChars: 1000, minProseShare: 0.7, paragraphChars: 100 },
    },
    rawDir: 'data/raw',
    file: 'data/corpus.txt',
  },

  dataset: {
    /** Character tokenizer, used by steps 1–7. */
    tokenizerFile: 'data/tokenizer.json',
    /** BPE tokenizer (step 8): characters plus learned merges up to `vocabSize` tokens. */
    bpe: { file: 'data/tokenizer-bpe.json', vocabSize: 4000, sampleChars: 60_000_000 },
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
    contextSize: 128,
    embedSize: 192,
    heads: 6,
    layers: 4,
    /** 'bpe' (step 8) or 'char'; `npm run train-gpt -- char` overrides it. */
    tokenizer: 'bpe' as 'bpe' | 'char',
    /** 'rope' (Llama) or 'learned' (GPT-2); `npm run train-gpt -- learned` overrides it. */
    positional: 'rope' as 'rope' | 'learned',
    /**
     * Llama-style details (step 10): RMSNorm, SwiGLU feed-forward, output layer tied to
     * the token embedding. `npm run train-gpt -- gpt2` uses LayerNorm, GELU, own head;
     * `-- untied` keeps RMSNorm and SwiGLU with an own head.
     */
    norm: 'rms' as 'rms' | 'layer',
    feedForward: 'swiglu' as 'swiglu' | 'gelu',
    tieEmbeddings: true,
    /**
     * Grouped-query attention (step 11): heads with own keys and values. 6 = ordinary
     * multi-head attention, 1 = multi-query. `npm run train-gpt -- kv=2` overrides it.
     */
    kvHeads: 6,
    /**
     * Where gradients are computed: 'webgpu' (GPU), 'wasm' (CPU) or 'auto' (GPU if
     * available). Worker threads per backend; 1 GPU worker is fastest, 4 on CPU.
     */
    backend: 'auto' as 'auto' | 'wasm' | 'webgpu',
    workers: { webgpu: 1, wasm: 4 },
    steps: 3000,
    batchSize: 32,
    blockSize: 128,
    /** Linear warmup to `max`, cosine decay to `min` at the last step (tuned in step 21). */
    learningRate: { max: 4e-3, min: 4e-4, warmupSteps: 200 },
    adamW: { beta1: 0.9, beta2: 0.95, epsilon: 1e-8, weightDecay: 0.1 },
    clipNorm: 1,
    /** Step 18: average of the weights saved to `<dir>-ema`; undefined turns it off. */
    emaDecay: 0.999 as number | undefined,
    evalInterval: 500,
    evalBatches: 5,
    /** Saved at every evaluation; the best one by val loss also goes to `<dir>-best`. */
    checkpointDir: 'data/checkpoints/gpt',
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
  /**
   * Step 19: npm run finetune continues the best GPT on one source of the corpus with a
   * small learning rate (`-- steps=N`, `-- lr=X` override).
   */
  finetune: {
    source: 'RusLit',
    steps: 1500,
    learningRate: { max: 3e-4, minRatio: 0.1, warmupSteps: 50 },
    evalInterval: 100,
  },
  /** Steps 18–23: npm run evaluate, val loss per source on fixed batches. */
  evaluation: { batches: 40, batchSize: 16, seed: 7 },
  /** Step 12: post-training quantization (npm run quantize). */
  quantization: {
    /** Values per scale, as in llama.cpp's Q8_0 and Q4_0. */
    groupSize: 32,
    evalBatches: 40,
    evalBatchSize: 16,
  },
  generation: {
    // No trailing space: with BPE a lone space is a rare token (see docs/ru/08-bpe.md).
    prompt: 'Князь',
    maxTokens: 200,
    temperature: 0.8,
    /** Nucleus sampling: sample only from the tokens that make up 95% of the probability. */
    topP: 0.95,
  },
} as const;
