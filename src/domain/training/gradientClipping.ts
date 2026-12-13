/** L2 norm of all gradients together, as if they were one long vector. */
export function globalNorm(grads: readonly Float32Array[]): number {
  let sum = 0;
  // Index loops: `for...of` over a typed array is several times slower in V8.
  for (const g of grads) for (let i = 0; i < g.length; i++) sum += g[i] * g[i];
  return Math.sqrt(sum);
}

/**
 * Gradient clipping by global norm: if ‖g‖ > maxNorm, scales every gradient by
 * maxNorm / ‖g‖ (in place). The direction is kept, only the step length is capped,
 * so a rare huge gradient (an unusual batch) cannot wreck the weights.
 * @returns the norm before clipping
 */
export function clipByGlobalNorm(grads: Float32Array[], maxNorm: number): number {
  const norm = globalNorm(grads);
  if (norm > maxNorm) {
    const scale = maxNorm / norm;
    for (const g of grads) for (let i = 0; i < g.length; i++) g[i] *= scale;
  }
  return norm;
}
