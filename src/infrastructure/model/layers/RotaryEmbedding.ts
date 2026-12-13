import { tf } from '../../tensor/TensorBackend.js';

/**
 * Rotary position embedding (RoPE, Su et al. 2021; used by Llama, Mistral, Qwen).
 *
 * Instead of adding a position vector to the token, RoPE rotates q and k. The vector
 * is split into pairs of coordinates; pair i at position m is rotated by the angle
 * m·θ_i, with θ_i = base^(-2i/d): fast rotation for the first pairs, slow for the last.
 * A rotation by m·θ applied to q and by n·θ applied to k leaves in q·k only the
 * difference (m − n)·θ, so attention scores depend on the relative distance.
 *
 * "Rotate half" layout (GPT-NeoX, Hugging Face Llama): pair i is (x[i], x[i + d/2]).
 * No trainable parameters.
 */
export class RotaryEmbedding {
  private readonly cos: tf.Tensor2D;
  private readonly sin: tf.Tensor2D;

  constructor(
    readonly headSize: number,
    readonly maxLength: number,
    readonly base = 10_000,
  ) {
    if (headSize % 2 !== 0) throw new Error(`RoPE needs an even head size, got ${headSize}`);
    const half = headSize / 2;
    const angles = new Float32Array(maxLength * headSize);
    for (let m = 0; m < maxLength; m++) {
      for (let i = 0; i < half; i++) {
        const angle = m * base ** (-(2 * i) / headSize);
        angles[m * headSize + i] = angle;
        angles[m * headSize + i + half] = angle;
      }
    }
    // Constants, created once and kept for the model's lifetime.
    [this.cos, this.sin] = tf.tidy(() => {
      const a = tf.tensor2d(angles, [maxLength, headSize]);
      return [tf.keep(a.cos()), tf.keep(a.sin())];
    });
  }

  /**
   * x: [..., T, headSize] -> the same shape, row t rotated by (offset + t)·θ. `offset` is
   * the position of the first row: non-zero when new tokens follow cached ones.
   */
  apply<T extends tf.Tensor>(x: T, offset = 0): T {
    const T = x.shape.at(-2) ?? 0;
    if (offset + T > this.maxLength)
      throw new Error(`sequence ${offset + T} longer than RoPE table ${this.maxLength}`);
    const cos = this.cos.slice([offset, 0], [T, this.headSize]);
    const sin = this.sin.slice([offset, 0], [T, this.headSize]);
    const [x1, x2] = tf.split(x, 2, -1);
    const rotatedHalf = tf.concat([x2.neg(), x1], -1); // (x1, x2) -> (−x2, x1)
    return x.mul(cos).add(rotatedHalf.mul(sin)) as T;
  }
}
