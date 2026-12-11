import type { Random } from '../dataset/Random.js';
import { sum } from './functional.js';
import { Value } from './Value.js';

/** Anything with trainable parameters. */
export interface Module {
  parameters(): Value[];
}

export type Activation = 'tanh' | 'linear';

/** y = activation(w · x + b): one weighted sum of all inputs. */
export class Neuron implements Module {
  readonly weights: Value[];
  readonly bias = new Value(0);

  constructor(
    inputs: number,
    random: Random,
    private readonly activation: Activation,
  ) {
    // Uniform in [-1, 1] / sqrt(inputs): keeps the sum's scale independent of the input count.
    const scale = 1 / Math.sqrt(inputs);
    this.weights = Array.from({ length: inputs }, () => new Value((random.next() * 2 - 1) * scale));
  }

  forward(x: readonly Value[]): Value {
    const z = sum(this.weights.map((w, i) => w.mul(x[i]))).add(this.bias);
    return this.activation === 'tanh' ? z.tanh() : z;
  }

  parameters(): Value[] {
    return [...this.weights, this.bias];
  }
}

/** Several neurons reading the same inputs. */
export class Layer implements Module {
  readonly neurons: Neuron[];

  constructor(inputs: number, outputs: number, random: Random, activation: Activation) {
    this.neurons = Array.from({ length: outputs }, () => new Neuron(inputs, random, activation));
  }

  forward(x: readonly Value[]): Value[] {
    return this.neurons.map((n) => n.forward(x));
  }

  parameters(): Value[] {
    return this.neurons.flatMap((n) => n.parameters());
  }
}

/** Multi-layer perceptron: tanh hidden layers, linear output layer (logits). */
export class MLP implements Module {
  readonly layers: Layer[];

  constructor(sizes: readonly number[], random: Random) {
    this.layers = sizes
      .slice(1)
      .map(
        (out, i) => new Layer(sizes[i], out, random, i === sizes.length - 2 ? 'linear' : 'tanh'),
      );
  }

  forward(x: readonly Value[]): Value[] {
    return this.layers.reduce<Value[]>((h, layer) => layer.forward(h), [...x]);
  }

  parameters(): Value[] {
    return this.layers.flatMap((l) => l.parameters());
  }
}
