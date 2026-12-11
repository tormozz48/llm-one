import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { Value } from './Value.js';

const close = (a: number, b: number, eps = 1e-6) =>
  assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);

/** Checks d f(x)/dx from backward() against the central finite difference. */
function checkGradient(f: (x: Value) => Value, x: number): void {
  const v = new Value(x);
  f(v).backward();
  const h = 1e-6;
  const numerical = (f(new Value(x + h)).data - f(new Value(x - h)).data) / (2 * h);
  close(v.grad, numerical, 1e-4);
}

describe('Value', () => {
  it('computes forward values', () => {
    const a = new Value(2);
    const b = new Value(-3);
    close(a.mul(b).add(10).data, 4);
    close(a.div(4).data, 0.5);
    close(a.sub(b).data, 5);
    close(b.neg().data, 3);
    close(b.relu().data, 0);
  });

  it('matches numerical derivatives for every operation', () => {
    checkGradient((x) => x.add(3), 1.5);
    checkGradient((x) => x.mul(x), 1.5);
    checkGradient((x) => x.pow(3), 1.5);
    checkGradient((x) => x.exp(), 0.7);
    checkGradient((x) => x.log(), 0.7);
    checkGradient((x) => x.tanh(), 0.3);
    checkGradient((x) => x.relu(), 0.3);
    checkGradient((x) => x.relu(), -0.3);
    checkGradient((x) => x.neg(), 2);
    checkGradient((x) => new Value(5).sub(x), 2);
    checkGradient((x) => new Value(5).div(x), 2);
    checkGradient((x) => x.mul(2).add(1).tanh().exp().div(x.pow(2).add(1)), 0.4);
  });

  it('accumulates gradients when a value is used several times', () => {
    const a = new Value(3);
    const y = a.mul(a).add(a); // y = a^2 + a, dy/da = 2a + 1 = 7
    y.backward();
    close(a.grad, 7);
  });

  it('applies the chain rule through shared sub-expressions', () => {
    const x = new Value(2);
    const y = x.mul(3); // y = 3x
    const z = y.mul(y).add(y); // z = y^2 + y, dz/dx = (2y + 1) * 3 = 39
    z.backward();
    close(y.grad, 13);
    close(x.grad, 39);
  });

  it('handles very deep graphs without stack overflow', () => {
    const x = new Value(1);
    let y = x;
    for (let i = 0; i < 100_000; i++) y = y.add(1);
    y.backward();
    close(x.grad, 1);
  });

  it('records the operation for every node', () => {
    assert.equal(new Value(1).mul(2).op, '*');
    assert.equal(new Value(1).tanh().op, 'tanh');
  });
});
