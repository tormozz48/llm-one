import type { AdamWState } from './AdamW.js';

/**
 * A snapshot of training: enough to generate text (`model`, `weights`) or to
 * continue training exactly where it stopped (`optimizer`, `step`).
 * `model` is an opaque, JSON-serializable description owned by infrastructure.
 */
export interface Checkpoint {
  model: unknown;
  step: number;
  valLoss: number;
  weights: Float32Array[];
  optimizer: AdamWState;
}
