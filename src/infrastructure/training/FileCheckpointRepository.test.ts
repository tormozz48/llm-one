import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { after, describe, it } from 'node:test';
import type { Checkpoint } from '../../domain/training/Checkpoint.js';
import { FileCheckpointRepository } from './FileCheckpointRepository.js';

describe('FileCheckpointRepository', async () => {
  const root = await mkdtemp(path.join(tmpdir(), 'llm-one-checkpoint-'));
  after(() => rm(root, { recursive: true, force: true }));

  const checkpoint: Checkpoint = {
    model: { kind: 'gpt', settings: { layers: 2 } },
    step: 500,
    valLoss: 1.5,
    weights: [Float32Array.of(1.5, -2), Float32Array.of(3)],
    optimizer: {
      step: 500,
      m: [Float32Array.of(0.1, 0.2), Float32Array.of(0.3)],
      v: [Float32Array.of(1, 2), Float32Array.of(4)],
    },
  };

  it('returns undefined when nothing was saved', async () => {
    assert.equal(await new FileCheckpointRepository(path.join(root, 'none')).load(), undefined);
  });

  it('round-trips weights, optimizer state and metadata, overwriting the previous save', async () => {
    const repo = new FileCheckpointRepository(path.join(root, 'nested', 'gpt'));
    await repo.save({ ...checkpoint, step: 1 });
    await repo.save(checkpoint);
    const loaded = await repo.load();
    assert.deepEqual(loaded?.model, checkpoint.model);
    assert.equal(loaded?.step, 500);
    assert.equal(loaded?.valLoss, 1.5);
    assert.deepEqual(loaded?.weights, checkpoint.weights);
    assert.deepEqual(loaded?.optimizer, checkpoint.optimizer);
  });

  it('rejects a truncated binary file', async () => {
    const dir = path.join(root, 'broken');
    const repo = new FileCheckpointRepository(dir);
    await repo.save(checkpoint);
    await writeFile(path.join(dir, 'weights.bin'), new Uint8Array(4));
    await assert.rejects(repo.load(), /wrong size/);
  });
});
