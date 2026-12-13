import { tf } from '../../tensor/TensorBackend.js';
import { Linear } from './Linear.js';
import type { Initializer, Module } from './Module.js';
import type { RotaryEmbedding } from './RotaryEmbedding.js';

/** Keys and values of the tokens already read, [1, heads, length, headSize] each. */
export interface KvCache {
  keys: tf.Tensor4D;
  values: tf.Tensor4D;
}

/**
 * Several attention heads in parallel. The C-dimensional vector is split into
 * `heads` pieces of size C / heads; each head runs its own attention, results
 * are concatenated and mixed by an output projection.
 */
export class MultiHeadAttention implements Module {
  private readonly qkv: Linear;
  private readonly projection: Linear;
  private readonly headSize: number;

  constructor(
    readonly embedSize: number,
    readonly heads: number,
    init: Initializer,
    residualStd: number,
    /** When given, q and k are rotated by position (RoPE) before the scores. */
    private readonly rope?: RotaryEmbedding,
  ) {
    if (embedSize % heads !== 0) throw new Error(`embedSize ${embedSize} % heads ${heads} != 0`);
    this.headSize = embedSize / heads;
    // One matrix computes q, k and v at once: [C, 3C].
    this.qkv = new Linear(embedSize, 3 * embedSize, init);
    this.projection = new Linear(embedSize, embedSize, init, residualStd);
  }

  get variables(): tf.Variable[] {
    return [...this.qkv.variables, ...this.projection.variables];
  }

  apply(x: tf.Tensor3D): tf.Tensor3D {
    return this.attend(x).out;
  }

  /** Returns the attention weights [B, heads, T, T] too, for visualization. */
  attend(x: tf.Tensor3D): { out: tf.Tensor3D; weights: tf.Tensor4D } {
    const [B, T, C] = x.shape;
    let [q, k, v] = tf.split(this.qkv.apply(x), 3, -1).map((t) => this.splitHeads(t));
    if (this.rope) [q, k] = [this.rope.apply(q), this.rope.apply(k)];

    const scores = tf.matMul(q, k, false, true).div(Math.sqrt(this.headSize));
    const weights = tf.softmax(scores.add(MultiHeadAttention.causalMask(T))) as tf.Tensor4D;
    const heads = tf.matMul(weights, v); // [B, nh, T, hs]

    const merged = heads.transpose([0, 2, 1, 3]).reshape([B, T, C]) as tf.Tensor3D;
    return { out: this.projection.apply(merged), weights };
  }

  /**
   * Attention for new tokens x [1, n, C] that follow the cached ones. Only the new
   * tokens get q, k and v; their queries look at the cached keys plus their own.
   * Returns the output and the cache extended by the new keys and values.
   */
  attendCached(x: tf.Tensor3D, cache?: KvCache): { out: tf.Tensor3D; cache: KvCache } {
    const [B, n, C] = x.shape;
    const offset = cache?.keys.shape[2] ?? 0;
    let [q, k, v] = tf.split(this.qkv.apply(x), 3, -1).map((t) => this.splitHeads(t));
    if (this.rope) [q, k] = [this.rope.apply(q, offset), this.rope.apply(k, offset)];
    const keys = cache ? tf.concat([cache.keys, k], 2) : k;
    const values = cache ? tf.concat([cache.values, v], 2) : v;

    const scores = tf.matMul(q, keys, false, true).div(Math.sqrt(this.headSize));
    const weights = tf.softmax(scores.add(MultiHeadAttention.causalMask(n, offset)));
    const heads = tf.matMul(weights, values);
    const merged = heads.transpose([0, 2, 1, 3]).reshape([B, n, C]) as tf.Tensor3D;
    return { out: this.projection.apply(merged), cache: { keys, values } };
  }

  /** [B, T, C] -> [B, heads, T, headSize] */
  private splitHeads(t: tf.Tensor): tf.Tensor4D {
    const [B, T] = t.shape;
    return t.reshape([B, T, this.heads, this.headSize]).transpose([0, 2, 1, 3]) as tf.Tensor4D;
  }

  /**
   * [T, offset + T]: 0 where query i (at position offset + i) may look at key j,
   * that is j <= offset + i, and -1e9 above: no position sees the future.
   */
  static causalMask(T: number, offset = 0): tf.Tensor2D {
    const allowed = tf.linalg.bandPart(tf.ones([T, offset + T]), -1, offset);
    return tf.sub(1, allowed).mul(-1e9) as tf.Tensor2D;
  }
}
