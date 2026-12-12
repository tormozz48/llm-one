import { TrainModel } from '../application/training/TrainModel.js';
import { config } from '../config.js';
import { Value } from '../domain/autograd/Value.js';
import { Random } from '../domain/dataset/Random.js';
import { TokenDataset } from '../domain/dataset/TokenDataset.js';
import { CountingBigramModel } from '../domain/model/CountingBigramModel.js';
import { LossEstimator } from '../domain/model/LossEstimator.js';
import { ScalarMlpModel, ScalarSgdTrainer } from '../domain/model/ScalarMlpModel.js';
import { CharTokenizer } from '../domain/tokenizer/CharTokenizer.js';
import { FileCorpusRepository } from '../infrastructure/corpus/FileCorpusRepository.js';
import { TensorBackend, tf } from '../infrastructure/tensor/TensorBackend.js';

// ---------------------------------------------------------------------------
// Part 1. One neuron: o = tanh(x1*w1 + x2*w2 + b). Gradients three ways.
// ---------------------------------------------------------------------------
const inputs = { x1: 2, x2: 0, w1: -3, w2: 1, b: 6.88 };
type Name = keyof typeof inputs;
const names = Object.keys(inputs) as Name[];

const neuron = (v: Record<Name, Value>) => v.x1.mul(v.w1).add(v.x2.mul(v.w2)).add(v.b).tanh();

// a) our autograd
const vars = Object.fromEntries(names.map((n) => [n, new Value(inputs[n])])) as Record<Name, Value>;
const out = neuron(vars);
out.backward();
console.log(`o = tanh(x1*w1 + x2*w2 + b) = ${out.data.toFixed(6)}\n`);

// b) numerical derivative: (f(x + h) - f(x - h)) / 2h
const f = (shift: Partial<Record<Name, number>>) =>
  neuron(
    Object.fromEntries(names.map((n) => [n, new Value(inputs[n] + (shift[n] ?? 0))])) as Record<
      Name,
      Value
    >,
  ).data;
const h = 1e-5;

// c) tfjs autograd on the same formula
await new TensorBackend().init();
const tfGrads = tf.grads((x1, x2, w1, w2, b) => x1.mul(w1).add(x2.mul(w2)).add(b).tanh())(
  names.map((n) => tf.scalar(inputs[n])),
);

console.log('param   our autograd   numerical      tfjs');
names.forEach((n, i) => {
  const numerical = (f({ [n]: h }) - f({ [n]: -h })) / (2 * h);
  const fromTf = tfGrads[i].dataSync()[0];
  console.log(
    `${n.padEnd(6)} ${vars[n].grad.toFixed(6).padStart(12)} ${numerical.toFixed(6).padStart(12)} ${fromTf.toFixed(6).padStart(10)}`,
  );
});

// ---------------------------------------------------------------------------
// Part 2. Train a small next-character MLP with our autograd + plain SGD.
// ---------------------------------------------------------------------------
const settings = config.autograd;
const tokenizer = new CharTokenizer(settings.alphabet);
const V = tokenizer.vocabSize;
const { text } = await new FileCorpusRepository(config.corpus.file).load();
const { train, val } = new TokenDataset(tokenizer.encode(text)).split(
  config.dataset.chunkSize,
  config.dataset.valEvery,
);
const estimator = new LossEstimator(settings.evalBatches, settings.batchSize, settings.blockSize);
const seed = config.dataset.seed;

console.log(`\nAlphabet: ${JSON.stringify(settings.alphabet.join(''))} + <unk>, V = ${V}`);
console.log(`Uniform guess: ln(V) = ${Math.log(V).toFixed(3)}`);
const counting = new CountingBigramModel(V, train);
console.log(
  `Counting bigram (ceiling): val loss ${estimator.estimate(counting, val, new Random(seed)).toFixed(3)}`,
);

const model = new ScalarMlpModel(V, settings.hiddenSize, new Random(seed));
console.log(
  `\n[${model.name}] ${V} -> ${settings.hiddenSize} (tanh) -> ${V}, ${model.parameterCount()} parameters`,
);
const started = performance.now();
await new TrainModel(
  model,
  new ScalarSgdTrainer(model, settings.learningRate),
  estimator,
  settings,
).execute({ train, val }, new Random(seed), (r) =>
  console.log(
    `step ${String(r.step).padStart(4)}: train ${r.trainLoss.toFixed(3)}, val ${r.valLoss.toFixed(3)}` +
      (r.msPerStep ? `  (${r.msPerStep.toFixed(1)} ms/step)` : ''),
  ),
);
console.log(`Trained in ${((performance.now() - started) / 1000).toFixed(1)} s`);
