import { tf } from '../tensor/TensorBackend.js';
import { TfjsLanguageModel } from './TfjsLanguageModel.js';

export interface AttentionModelSettings {
  vocabSize: number;
  /** Longest sequence the model handles; one learned position vector per slot. */
  contextSize: number;
  /** Size C of token and position vectors. */
  embedSize: number;
  /** Size of query, key and value vectors. */
  headSize: number;
  seed: number;
}

/**
 * Language model with one self-attention head:
 *
 *   x = tokenEmbedding(ids) + positionEmbedding      [B, T, C]
 *   q, k, v = x·Wq, x·Wk, x·Wv                        [B, T, H]
 *   weights = softmax(q·kᵀ / √H + causal mask)       [B, T, T]
 *   out = weights·v                                    [B, T, H]
 *   logits = out·Wout                                  [B, T, V]
 *
 * Every position mixes information from itself and all earlier positions,
 * so the next-token prediction can depend on the whole context.
 */
export class SingleHeadAttentionModel extends TfjsLanguageModel {
  readonly name = 'single-head self-attention';
  readonly contextSize: number;
  private readonly tokenEmbedding: tf.Variable;
  private readonly positionEmbedding: tf.Variable;
  private readonly query: tf.Variable;
  private readonly key: tf.Variable;
  private readonly value: tf.Variable;
  private readonly output: tf.Variable;
  private readonly headSize: number;

  constructor(settings: AttentionModelSettings) {
    super(settings.vocabSize);
    const { vocabSize: V, contextSize: T, embedSize: C, headSize: H } = settings;
    this.contextSize = T;
    this.headSize = H;
    let seed = settings.seed;
    // Small random values: std 0.02 for embeddings, 1/√fan_in for projections.
    const init = (shape: [number, number], std: number) =>
      tf.variable(tf.randomNormal(shape, 0, std, 'float32', seed++));
    this.tokenEmbedding = init([V, C], 0.02);
    this.positionEmbedding = init([T, C], 0.02);
    this.query = init([C, H], 1 / Math.sqrt(C));
    this.key = init([C, H], 1 / Math.sqrt(C));
    this.value = init([C, H], 1 / Math.sqrt(C));
    this.output = init([H, V], 1 / Math.sqrt(H));
  }

  get variables(): tf.Variable[] {
    return [
      this.tokenEmbedding,
      this.positionEmbedding,
      this.query,
      this.key,
      this.value,
      this.output,
    ];
  }

  forward(inputs: tf.Tensor2D): tf.Tensor3D {
    const [B, T] = inputs.shape;
    const { out } = this.attend(inputs);
    return tf
      .matMul(out.reshape([B * T, this.headSize]), this.output)
      .reshape([B, T, this.vocabSize]);
  }

  /** Attention weights [T, T] for one sequence: row t shows where position t looks. */
  attentionWeights(ids: ArrayLike<number>): number[][] {
    return tf.tidy(() => {
      const T = ids.length;
      const { weights } = this.attend(tf.tensor2d(Int32Array.from(ids), [1, T], 'int32'));
      return (weights.reshape([T, T]).arraySync() as number[][]).map((row) => [...row]);
    });
  }

  private attend(inputs: tf.Tensor2D): { weights: tf.Tensor3D; out: tf.Tensor3D } {
    const [B, T] = inputs.shape;
    if (T > this.contextSize)
      throw new Error(`sequence ${T} longer than context ${this.contextSize}`);
    const C = this.tokenEmbedding.shape[1]!;
    const H = this.headSize;

    const positions = this.positionEmbedding.slice([0, 0], [T, C]);
    const x = this.embed(inputs, this.tokenEmbedding)
      .add(positions)
      .reshape([B * T, C]);
    const q = tf.matMul(x, this.query).reshape([B, T, H]);
    const k = tf.matMul(x, this.key).reshape([B, T, H]);
    const v = tf.matMul(x, this.value).reshape([B, T, H]);

    // scores[b, i, j]: how much position i wants to read position j.
    const scores = tf.matMul(q, k, false, true).div(Math.sqrt(H));
    const weights = tf.softmax(scores.add(this.causalMask(T))) as tf.Tensor3D;
    return { weights, out: tf.matMul(weights, v) };
  }

  /** 0 on and below the diagonal, -1e9 above: position i must not see j > i (the future). */
  private causalMask(T: number): tf.Tensor2D {
    const lower = tf.linalg.bandPart(tf.ones([T, T]), -1, 0);
    return tf.sub(1, lower).mul(-1e9) as tf.Tensor2D;
  }
}
