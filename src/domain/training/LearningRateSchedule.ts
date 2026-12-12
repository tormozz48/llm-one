/** Learning rate as a function of the optimizer step (0-based). */
export interface LearningRateSchedule {
  at(step: number): number;
}

export class ConstantSchedule implements LearningRateSchedule {
  constructor(private readonly rate: number) {}

  at(): number {
    return this.rate;
  }
}

/**
 * Linear warmup from 0 to `maxRate`, then cosine decay to `minRate` at `totalSteps`
 * (and `minRate` after it). The schedule of GPT-3, Llama and most modern LLMs.
 *
 * Warmup: at the start Adam's moment estimates are noisy and the weights random, so
 * big steps can throw the model into a bad region. Decay: near the end, smaller steps
 * let the weights settle into a minimum instead of jumping around it.
 */
export class WarmupCosineSchedule implements LearningRateSchedule {
  constructor(
    readonly maxRate: number,
    readonly minRate: number,
    readonly warmupSteps: number,
    readonly totalSteps: number,
  ) {
    if (warmupSteps >= totalSteps) throw new Error('warmupSteps must be < totalSteps');
  }

  at(step: number): number {
    if (step < this.warmupSteps) return (this.maxRate * (step + 1)) / this.warmupSteps;
    if (step >= this.totalSteps) return this.minRate;
    const progress = (step - this.warmupSteps) / (this.totalSteps - this.warmupSteps);
    const cosine = 0.5 * (1 + Math.cos(Math.PI * progress)); // 1 -> 0
    return this.minRate + (this.maxRate - this.minRate) * cosine;
  }
}
