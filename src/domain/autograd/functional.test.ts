import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { crossEntropy, sum } from './functional.js';
import { Value } from './Value.js';

describe('autograd functional', () => {
  it('sum adds values and passes grad 1 to each', () => {
    const xs = [1, 2, 3].map((x) => new Value(x));
    const s = sum(xs);
    s.backward();
    assert.equal(s.data, 6);
    assert.deepEqual(
      xs.map((x) => x.grad),
      [1, 1, 1],
    );
  });

  it('crossEntropy equals -log softmax[target]', () => {
    const logits = [2, 1, 0].map((x) => new Value(x));
    const z = [2, 1, 0].map(Math.exp);
    const expected = -Math.log(z[0] / (z[0] + z[1] + z[2]));
    assert.ok(Math.abs(crossEntropy(logits, 0).data - expected) < 1e-9);
  });

  it('crossEntropy gradient is softmax - oneHot(target)', () => {
    const logits = [2, 1, 0].map((x) => new Value(x));
    crossEntropy(logits, 1).backward();
    const z = [2, 1, 0].map(Math.exp);
    const total = z[0] + z[1] + z[2];
    const expected = z.map((x, i) => x / total - (i === 1 ? 1 : 0));
    logits.forEach((l, i) => assert.ok(Math.abs(l.grad - expected[i]) < 1e-9));
  });

  it('crossEntropy is stable for large logits', () => {
    const loss = crossEntropy([new Value(1000), new Value(1000)], 0);
    assert.ok(Math.abs(loss.data - Math.log(2)) < 1e-9);
  });
});
