import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { quantizeWeights } from '../../domain/quantization/QuantizedModel.js';
import { Quantizer } from '../../domain/quantization/Quantizer.js';
import { FileQuantizedModelRepository } from './FileQuantizedModelRepository.js';

describe('FileQuantizedModelRepository', () => {
  let dir: string;
  before(async () => {
    dir = await mkdtemp(path.join(tmpdir(), 'llm-one-quant-'));
  });
  after(() => rm(dir, { recursive: true }));

  it('saves and loads float and quantized tensors of odd sizes', async () => {
    const weights = [
      Float32Array.from({ length: 37 }, (_, i) => i / 10 - 1),
      Float32Array.from([1, 2, 3]),
    ];
    for (const bits of [8, 4] as const) {
      const repo = new FileQuantizedModelRepository(path.join(dir, `int${bits}`));
      const tensors = quantizeWeights(weights, new Quantizer(bits, 8), 10);
      await repo.save({ model: { kind: 'gpt' }, step: 5, valLoss: 3.5, tensors });
      const loaded = await repo.load();
      assert.deepEqual(loaded, { model: { kind: 'gpt' }, step: 5, valLoss: 3.5, tensors });
    }
    assert.equal(
      await new FileQuantizedModelRepository(path.join(dir, 'missing')).load(),
      undefined,
    );
  });
});
