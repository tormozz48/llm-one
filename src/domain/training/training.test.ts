import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { AdamW } from './AdamW.js';
import { clipByGlobalNorm, globalNorm } from './gradientClipping.js';
import { ConstantSchedule, WarmupCosineSchedule } from './LearningRateSchedule.js';
import { WeightAverage } from './WeightAverage.js';

const close = (a: number, b: number, eps = 1e-6) =>
  assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);

const adam = { beta1: 0.9, beta2: 0.999, epsilon: 1e-8, weightDecay: 0 };

describe('learning rate schedules', () => {
  it('constant', () => {
    assert.equal(new ConstantSchedule(0.1).at(), 0.1);
  });

  it('warmup rises linearly, then cosine falls from max to min', () => {
    const s = new WarmupCosineSchedule(1, 0.1, 10, 110);
    close(s.at(0), 0.1);
    close(s.at(4), 0.5);
    close(s.at(9), 1);
    close(s.at(10), 1);
    close(s.at(60), 0.55); // half way: (max + min) / 2
    close(s.at(110), 0.1);
    close(s.at(500), 0.1);
    for (let t = 10; t < 110; t++) assert.ok(s.at(t + 1) <= s.at(t));
    assert.throws(() => new WarmupCosineSchedule(1, 0, 10, 10), /warmupSteps/);
  });
});

describe('gradient clipping', () => {
  it('measures the norm of all gradients together', () => {
    close(globalNorm([Float32Array.of(3), Float32Array.of(0, 4)]), 5);
  });

  it('scales down to maxNorm keeping the direction, leaves small gradients alone', () => {
    const big = [Float32Array.of(3), Float32Array.of(0, 4)];
    assert.equal(clipByGlobalNorm(big, 1), 5);
    close(big[0][0], 0.6);
    close(big[1][1], 0.8);
    close(globalNorm(big), 1);
    const small = [Float32Array.of(0.3, 0.4)];
    clipByGlobalNorm(small, 1);
    close(small[0][1], 0.4);
  });
});

const grads = (t: number) => [Float32Array.of(Math.sin(t), Math.cos(t))];

describe('AdamW', () => {
  it('first step moves every parameter by ~lr against the gradient sign', () => {
    const w = [Float32Array.of(1, 1)];
    new AdamW(adam, [false], [2]).step(w, [Float32Array.of(0.5, -2000)], 0.1);
    close(w[0][0], 0.9, 1e-6);
    close(w[0][1], 1.1, 1e-6);
  });

  it('matches the formula over several steps', () => {
    const w = [Float32Array.of(2)];
    const opt = new AdamW(adam, [false], [1]);
    let [m, v, x] = [0, 0, 2];
    for (let t = 1; t <= 3; t++) {
      const g = x * 0.5;
      opt.step(w, [Float32Array.of(g)], 0.01);
      m = 0.9 * m + 0.1 * g;
      v = 0.999 * v + 0.001 * g * g;
      x -= (0.01 * (m / (1 - 0.9 ** t))) / (Math.sqrt(v / (1 - 0.999 ** t)) + 1e-8);
    }
    close(w[0][0], x, 1e-6);
    assert.equal(opt.stepCount, 3);
  });

  it('decoupled weight decay shrinks only masked parameters, even with zero gradient', () => {
    const w = [Float32Array.of(1), Float32Array.of(1)];
    new AdamW({ ...adam, weightDecay: 0.5 }, [true, false], [1, 1]).step(
      w,
      [Float32Array.of(0), Float32Array.of(0)],
      0.1,
    );
    close(w[0][0], 0.95);
    close(w[1][0], 1);
  });

  it('restored state continues exactly like the original', () => {
    const a = [Float32Array.of(0, 0)];
    const original = new AdamW(adam, [true], [2]);
    for (let t = 0; t < 5; t++) original.step(a, grads(t), 0.01);

    const b = [Float32Array.of(0, 0)];
    const first = new AdamW(adam, [true], [2]);
    for (let t = 0; t < 3; t++) first.step(b, grads(t), 0.01);
    const { step, m, v } = first.state;
    const resumed = new AdamW(adam, [true], [2], {
      step,
      m: m.map((x) => x.slice()),
      v: v.map((x) => x.slice()),
    });
    for (let t = 3; t < 5; t++) resumed.step(b, grads(t), 0.01);

    assert.deepEqual([...b[0]], [...a[0]]);
    assert.equal(resumed.stepCount, 5);
    assert.throws(() => new AdamW(adam, [true], [1, 2]), /differ/);
  });
});

describe('WeightAverage', () => {
  it('forgets the initial weights fast, then averages with the given decay', () => {
    const average = new WeightAverage([Float32Array.from([100])], 0.9);
    average.update([Float32Array.from([0])]); // effective decay 2/11
    assert.ok(Math.abs(average.weights[0][0] - 200 / 11) < 1e-4);
    for (let i = 0; i < 200; i++) average.update([Float32Array.from([1])]);
    assert.ok(Math.abs(average.weights[0][0] - 1) < 1e-4);
    average.update([Float32Array.from([11])]); // now the full decay 0.9
    assert.ok(Math.abs(average.weights[0][0] - 2) < 1e-4);
  });

  it('does not share memory with the weights it starts from', () => {
    const initial = Float32Array.from([1, 2]);
    const average = new WeightAverage([initial], 0.5);
    initial[0] = 5;
    assert.equal(average.weights[0][0], 1);
  });
});
