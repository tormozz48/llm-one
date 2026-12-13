import type { Random } from '../dataset/Random.js';

export interface SamplingSettings {
  /** < 1 makes the model more confident and repetitive, > 1 more random. */
  temperature: number;
  /** Keep only the k most likely tokens; 0 means no limit. */
  topK: number;
  /**
   * Nucleus sampling: keep the most likely tokens until their probabilities add up to
   * `topP`, drop the long tail of unlikely ones. 1 (default) keeps everything.
   */
  topP?: number;
}

/** Picks the next token from the model's logits. */
export class Sampler {
  constructor(
    private readonly settings: SamplingSettings,
    private readonly random: Random,
  ) {}

  sample(logits: Float32Array): number {
    const probs = this.probabilities(logits);
    let r = this.random.next();
    for (let i = 0; i < probs.length; i++) {
      r -= probs[i];
      if (r < 0) return i;
    }
    return probs.length - 1;
  }

  /**
   * softmax(logits / temperature), with everything outside the top k and outside the
   * top-p nucleus set to 0.
   */
  probabilities(logits: Float32Array): Float32Array {
    const { temperature, topK } = this.settings;
    const scaled = logits.map((x) => x / temperature);
    if (topK > 0 && topK < scaled.length) {
      const threshold = scaled.toSorted((a, b) => b - a)[topK - 1];
      scaled.forEach((x, i) => {
        if (x < threshold) scaled[i] = -Infinity;
      });
    }
    // Subtracting the max does not change softmax but keeps exp() from overflowing.
    const max = Math.max(...scaled);
    const exps = scaled.map((x) => Math.exp(x - max));
    const sum = exps.reduce((s, x) => s + x, 0);
    const probs = exps.map((x) => x / sum);
    const topP = this.settings.topP ?? 1;
    return topP < 1 ? nucleus(probs, topP) : probs;
  }
}

/** Keeps the smallest set of most likely tokens whose probability reaches p; renormalizes. */
function nucleus(probs: Float32Array, p: number): Float32Array {
  const order = [...probs.keys()].toSorted((a, b) => probs[b] - probs[a]);
  const kept = new Float32Array(probs.length);
  let total = 0;
  for (const i of order) {
    kept[i] = probs[i];
    total += probs[i];
    if (total >= p) break;
  }
  return kept.map((x) => x / total);
}
