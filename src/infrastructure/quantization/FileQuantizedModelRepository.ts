import { mkdir, readFile, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import type { QuantizedModelRepository } from '../../domain/quantization/ports.js';
import type { QuantizedModel } from '../../domain/quantization/QuantizedModel.js';
import type { QuantBits, QuantizedTensor } from '../../domain/quantization/Quantizer.js';

type TensorMeta =
  | { kind: 'float'; length: number }
  | {
      kind: 'quantized';
      bits: QuantBits;
      length: number;
      groupSize: number;
      groups: number;
      bytes: number;
    };

interface ModelMeta {
  model: unknown;
  step: number;
  valLoss: number;
  /** In order; weights.bin holds, per tensor, its float32 values or its scales then its integers. */
  tensors: TensorMeta[];
}

/** A quantized model is a directory: `model.json` (metadata) and `weights.bin`. */
export class FileQuantizedModelRepository implements QuantizedModelRepository {
  constructor(private readonly dir: string) {}

  async save(quantized: QuantizedModel): Promise<void> {
    const parts: Uint8Array[] = [];
    const tensors = quantized.tensors.map((t): TensorMeta => {
      if (t instanceof Float32Array) {
        parts.push(new Uint8Array(t.buffer, t.byteOffset, t.byteLength));
        return { kind: 'float', length: t.length };
      }
      parts.push(new Uint8Array(t.scales.buffer, t.scales.byteOffset, t.scales.byteLength), t.data);
      const { bits, length, groupSize } = t;
      return {
        kind: 'quantized',
        bits,
        length,
        groupSize,
        groups: t.scales.length,
        bytes: t.data.byteLength,
      };
    });
    const meta: ModelMeta = {
      model: quantized.model,
      step: quantized.step,
      valLoss: quantized.valLoss,
      tensors,
    };
    await rm(this.dir, { recursive: true, force: true });
    await mkdir(this.dir, { recursive: true });
    await writeFile(path.join(this.dir, 'model.json'), JSON.stringify(meta, null, 2));
    await writeFile(path.join(this.dir, 'weights.bin'), Buffer.concat(parts));
  }

  async load(): Promise<QuantizedModel | undefined> {
    let json: string;
    try {
      json = await readFile(path.join(this.dir, 'model.json'), 'utf8');
    } catch {
      return undefined;
    }
    const meta = JSON.parse(json) as ModelMeta;
    const bytes = await readFile(path.join(this.dir, 'weights.bin'));
    let offset = 0;
    // A copy into a fresh buffer, so float32 views are always aligned (Buffer.slice would not copy).
    const take = (n: number) => new Uint8Array(bytes.subarray(offset, (offset += n)));
    const tensors = meta.tensors.map((t): Float32Array | QuantizedTensor => {
      if (t.kind === 'float') return new Float32Array(take(t.length * 4).buffer);
      const scales = new Float32Array(take(t.groups * 4).buffer);
      const data = new Uint8Array(take(t.bytes));
      return { bits: t.bits, length: t.length, groupSize: t.groupSize, scales, data };
    });
    if (offset !== bytes.byteLength) throw new Error('quantized weights file has the wrong size');
    return { model: meta.model, step: meta.step, valLoss: meta.valLoss, tensors };
  }
}
