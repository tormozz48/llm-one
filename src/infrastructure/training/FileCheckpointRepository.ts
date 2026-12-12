import { mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import type { Checkpoint } from '../../domain/training/Checkpoint.js';
import type { CheckpointRepository } from '../../domain/training/ports.js';

interface CheckpointMeta {
  model: unknown;
  step: number;
  valLoss: number;
  optimizerStep: number;
  /** Length of every parameter tensor, in order; the .bin files are their concatenation. */
  sizes: number[];
}

/**
 * A checkpoint is a directory: `checkpoint.json` (metadata) plus float32 binaries
 * `weights.bin`, `adam-m.bin`, `adam-v.bin`. Written to a temporary directory and
 * renamed, so an interrupted save never leaves a half-written checkpoint.
 */
export class FileCheckpointRepository implements CheckpointRepository {
  constructor(private readonly dir: string) {}

  async save(checkpoint: Checkpoint): Promise<void> {
    const temporary = `${this.dir}.tmp`;
    await rm(temporary, { recursive: true, force: true });
    await mkdir(temporary, { recursive: true });
    const meta: CheckpointMeta = {
      model: checkpoint.model,
      step: checkpoint.step,
      valLoss: checkpoint.valLoss,
      optimizerStep: checkpoint.optimizer.step,
      sizes: checkpoint.weights.map((w) => w.length),
    };
    await writeFile(path.join(temporary, 'checkpoint.json'), JSON.stringify(meta, null, 2));
    await writeFile(path.join(temporary, 'weights.bin'), concat(checkpoint.weights));
    await writeFile(path.join(temporary, 'adam-m.bin'), concat(checkpoint.optimizer.m));
    await writeFile(path.join(temporary, 'adam-v.bin'), concat(checkpoint.optimizer.v));
    await rm(this.dir, { recursive: true, force: true });
    await mkdir(path.dirname(this.dir), { recursive: true });
    await rename(temporary, this.dir);
  }

  async load(): Promise<Checkpoint | undefined> {
    let json: string;
    try {
      json = await readFile(path.join(this.dir, 'checkpoint.json'), 'utf8');
    } catch {
      return undefined;
    }
    const meta = JSON.parse(json) as CheckpointMeta;
    const read = async (name: string) =>
      split(await readFile(path.join(this.dir, name)), meta.sizes);
    return {
      model: meta.model,
      step: meta.step,
      valLoss: meta.valLoss,
      weights: await read('weights.bin'),
      optimizer: {
        step: meta.optimizerStep,
        m: await read('adam-m.bin'),
        v: await read('adam-v.bin'),
      },
    };
  }
}

function concat(arrays: readonly Float32Array[]): Uint8Array {
  const all = new Float32Array(arrays.reduce((n, a) => n + a.length, 0));
  let offset = 0;
  for (const a of arrays) {
    all.set(a, offset);
    offset += a.length;
  }
  return new Uint8Array(all.buffer);
}

function split(bytes: Uint8Array, sizes: readonly number[]): Float32Array[] {
  const total = sizes.reduce((n, s) => n + s, 0);
  if (bytes.byteLength !== total * 4) throw new Error('checkpoint file has the wrong size');
  // Copy into a fresh, aligned buffer: Node's Buffer may start at an odd offset.
  const all = new Float32Array(total);
  new Uint8Array(all.buffer).set(bytes);
  let offset = 0;
  return sizes.map((n) => {
    const part = all.slice(offset, offset + n);
    offset += n;
    return part;
  });
}
