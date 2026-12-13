import type { tf } from '../../tensor/TensorBackend.js';
import { LayerNorm } from './LayerNorm.js';
import type { Initializer, Module } from './Module.js';
import { RmsNorm } from './RmsNorm.js';

/** A per-position normalization layer. */
export interface Norm extends Module {
  apply<T extends tf.Tensor>(x: T): T;
}

export type NormKind = 'layer' | 'rms';

export function createNorm(kind: NormKind, size: number, init: Initializer): Norm {
  return kind === 'rms' ? new RmsNorm(size, init) : new LayerNorm(size, init);
}
