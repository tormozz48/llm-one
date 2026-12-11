import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { Random } from '../dataset/Random.js';
import { Layer, MLP, Neuron } from './nn.js';
import { Value } from './Value.js';

const inputs = (xs: number[]) => xs.map((x) => new Value(x));

describe('nn', () => {
  it('Neuron computes activation(w · x + b)', () => {
    const n = new Neuron(2, new Random(1), 'linear');
    n.weights[0].data = 2;
    n.weights[1].data = -1;
    n.bias.data = 0.5;
    assert.equal(n.forward(inputs([3, 4])).data, 2.5);
    const t = new Neuron(1, new Random(1), 'tanh');
    t.weights[0].data = 1;
    assert.equal(t.forward(inputs([0.5])).data, Math.tanh(0.5));
    assert.equal(n.parameters().length, 3);
  });

  it('initial weights are small and scale with 1/sqrt(inputs)', () => {
    const n = new Neuron(100, new Random(2), 'linear');
    assert.ok(n.weights.every((w) => Math.abs(w.data) <= 0.1));
  });

  it('Layer returns one output per neuron', () => {
    const layer = new Layer(3, 4, new Random(1), 'tanh');
    assert.equal(layer.forward(inputs([1, 2, 3])).length, 4);
    assert.equal(layer.parameters().length, 4 * (3 + 1));
  });

  it('MLP chains layers; the last one is linear', () => {
    const mlp = new MLP([3, 5, 2], new Random(1));
    assert.equal(mlp.forward(inputs([1, 2, 3])).length, 2);
    assert.equal(mlp.parameters().length, 5 * 4 + 2 * 6);
    for (const p of mlp.layers[1].parameters()) p.data = 10;
    // a tanh output could not exceed 1
    assert.ok(mlp.forward(inputs([1, 2, 3]))[0].data > 1);
  });

  it('gradients reach every parameter', () => {
    const mlp = new MLP([2, 3, 1], new Random(3));
    mlp.forward(inputs([0.5, -1]))[0].backward();
    assert.ok(mlp.layers[0].parameters().some((p) => p.grad !== 0));
    assert.ok(mlp.layers[1].parameters().every((p) => p.grad !== 0));
  });
});
