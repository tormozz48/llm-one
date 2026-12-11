import { Value } from './Value.js';

export function sum(values: readonly Value[]): Value {
  return values.reduce((acc, v) => acc.add(v), new Value(0));
}

/**
 * Cross-entropy of `logits` for the correct class `target`:
 * -log softmax(logits)[target] = log(Σ exp(z_j)) - z_target.
 * The max is subtracted first for numerical stability (it cancels out).
 */
export function crossEntropy(logits: readonly Value[], target: number): Value {
  const max = Math.max(...logits.map((z) => z.data));
  const shifted = logits.map((z) => z.sub(max));
  return sum(shifted.map((z) => z.exp()))
    .log()
    .sub(shifted[target]);
}
