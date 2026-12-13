/**
 * Exponential moving average of the weights (EMA, "Polyak averaging"):
 *
 *   average = decay · average + (1 − decay) · weights      after every optimizer step
 *
 * The last steps of training jitter around a minimum; their average sits closer to it.
 * The average is only read, never trained. At the start the effective decay is
 * min(decay, (1 + n) / (10 + n)) after n updates, so the random initial weights are
 * forgotten quickly (as in TensorFlow's ExponentialMovingAverage).
 */
export class WeightAverage {
  readonly weights: Float32Array[];
  private updates = 0;

  constructor(
    initial: readonly Float32Array[],
    readonly decay: number,
  ) {
    this.weights = initial.map((w) => w.slice());
  }

  update(current: readonly Float32Array[]): void {
    this.updates++;
    const d = Math.min(this.decay, (1 + this.updates) / (10 + this.updates));
    for (let p = 0; p < current.length; p++) {
      const average = this.weights[p];
      const w = current[p];
      for (let i = 0; i < w.length; i++) average[i] = d * average[i] + (1 - d) * w[i];
    }
  }
}
