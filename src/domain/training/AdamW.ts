export interface AdamWSettings {
  beta1: number;
  beta2: number;
  epsilon: number;
  /** Decoupled weight decay (AdamW); 0 gives plain Adam. */
  weightDecay: number;
}

/** Everything needed to continue optimization exactly where it stopped. */
export interface AdamWState {
  step: number;
  m: Float32Array[];
  v: Float32Array[];
}

/**
 * AdamW (Loshchilov & Hutter, 2019), the optimizer of practically every LLM.
 *
 * For every parameter it keeps two running averages:
 *   m = β1·m + (1 − β1)·g      direction (momentum)
 *   v = β2·v + (1 − β2)·g²     typical gradient size
 * and moves the parameter by lr · m̂ / (√v̂ + ε), where m̂, v̂ are corrected for
 * starting at zero. Dividing by √v gives every parameter its own step size.
 *
 * Weight decay pulls weights towards zero: w ← w − lr·λ·w. In AdamW it is applied
 * directly to the weights ("decoupled"), not added to the gradient as in Adam + L2,
 * where the division by √v would weaken it for exactly the parameters with large
 * gradients. Decay is applied only where `decay[i]` is true (matrices, not
 * biases or LayerNorm gains).
 */
export class AdamW {
  private readonly m: Float32Array[];
  private readonly v: Float32Array[];
  private t: number;

  constructor(
    readonly settings: AdamWSettings,
    private readonly decay: readonly boolean[],
    sizes: readonly number[],
    state?: AdamWState,
  ) {
    if (decay.length !== sizes.length) throw new Error('decay mask and sizes differ in length');
    this.m = state?.m ?? sizes.map((n) => new Float32Array(n));
    this.v = state?.v ?? sizes.map((n) => new Float32Array(n));
    this.t = state?.step ?? 0;
  }

  /** Number of updates made so far. */
  get stepCount(): number {
    return this.t;
  }

  get state(): AdamWState {
    return { step: this.t, m: this.m, v: this.v };
  }

  /** Updates `params` in place. */
  step(params: Float32Array[], grads: readonly Float32Array[], learningRate: number): void {
    const { beta1, beta2, epsilon, weightDecay } = this.settings;
    this.t++;
    const correction1 = 1 - beta1 ** this.t;
    const correction2 = 1 - beta2 ** this.t;
    params.forEach((w, p) => {
      const [g, m, v] = [grads[p], this.m[p], this.v[p]];
      const shrink = this.decay[p] ? 1 - learningRate * weightDecay : 1;
      for (let i = 0; i < w.length; i++) {
        m[i] = beta1 * m[i] + (1 - beta1) * g[i];
        v[i] = beta2 * v[i] + (1 - beta2) * g[i] * g[i];
        const update = m[i] / correction1 / (Math.sqrt(v[i] / correction2) + epsilon);
        w[i] = w[i] * shrink - learningRate * update;
      }
    });
  }
}
