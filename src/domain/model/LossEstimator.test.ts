import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import type { Batch } from '../dataset/Batch.js';
import { Random } from '../dataset/Random.js';
import { TokenDataset } from '../dataset/TokenDataset.js';
import type { LanguageModel } from './LanguageModel.js';
import { LossEstimator } from './LossEstimator.js';

describe('LossEstimator', () => {
  it('averages the loss over the requested number of batches of the requested shape', () => {
    const seen: Batch[] = [];
    const losses = [1, 2, 3];
    const model: LanguageModel = {
      name: 'fake',
      vocabSize: 10,
      contextSize: 1,
      parameterCount: () => 0,
      nextTokenLogits: () => new Float32Array(10),
      loss: (batch) => {
        seen.push(batch);
        return losses[seen.length - 1];
      },
    };
    const data = new TokenDataset(Uint16Array.from({ length: 100 }, (_, i) => i % 10));
    const result = new LossEstimator(3, 2, 5).estimate(model, data, new Random(1));
    assert.equal(result, 2);
    assert.equal(seen.length, 3);
    assert.ok(seen.every((b) => b.batchSize === 2 && b.blockSize === 5));
  });

  it('estimateAsync awaits an asynchronous evaluator', async () => {
    let calls = 0;
    const evaluator = { loss: async () => ++calls };
    const data = new TokenDataset(Uint16Array.from({ length: 100 }, (_, i) => i % 10));
    const result = await new LossEstimator(4, 2, 5).estimateAsync(evaluator, data, new Random(1));
    assert.equal(result, 2.5);
    assert.equal(calls, 4);
  });
});
