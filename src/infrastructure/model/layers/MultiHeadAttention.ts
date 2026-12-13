import { tf } from '../../tensor/TensorBackend.js';
import { Linear } from './Linear.js';
import type { Initializer, Module } from './Module.js';
import type { RotaryEmbedding } from './RotaryEmbedding.js';

/** Keys and values of the tokens already read, [1, kvHeads, length, headSize] each. */
export interface KvCache {
  keys: tf.Tensor4D;
  values: tf.Tensor4D;
}

/**
 * Several attention heads in parallel. The C-dimensional vector is split into
 * `heads` pieces of size C / heads; each head runs its own attention, results
 * are concatenated and mixed by an output projection.
 *
 * Grouped-query attention (Llama 2 70B, Mistral): only `kvHeads` heads get their own
 * keys and values, and each group of heads / kvHeads query heads shares one of them.
 * kvHeads = heads is ordinary multi-head attention, kvHeads = 1 is multi-query
 * attention. The KV cache shrinks by heads / kvHeads.
 */
export class MultiHeadAttention implements Module {
  private readonly qkv: Linear;
  private readonly projection: Linear;
  private readonly headSize: number;
  readonly kvHeads: number;

  constructor(
    readonly embedSize: number,
    readonly heads: number,
    init: Initializer,
    residualStd: number,
    /** When given, q and k are rotated by position (RoPE) before the scores. */
    private readonly rope?: RotaryEmbedding,
    kvHeads = heads,
  ) {
    if (embedSize % heads !== 0) throw new Error(`embedSize ${embedSize} % heads ${heads} != 0`);
    if (heads % kvHeads !== 0) throw new Error(`heads ${heads} % kvHeads ${kvHeads} != 0`);
    this.headSize = embedSize / heads;
    this.kvHeads = kvHeads;
    // One matrix computes q [C], k and v [kvHeads · headSize each] at once.
    this.qkv = new Linear(embedSize, embedSize + 2 * kvHeads * this.headSize, init);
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
    let { q, k, v } = this.project(x);
    if (this.rope) [q, k] = [this.rope.apply(q), this.rope.apply(k)];

    const { heads, weights } = this.grouped(q, k, v, 0);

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
    let { q, k, v } = this.project(x);
    if (this.rope) [q, k] = [this.rope.apply(q, offset), this.rope.apply(k, offset)];
    const keys = cache ? tf.concat([cache.keys, k], 2) : k;
    const values = cache ? tf.concat([cache.values, v], 2) : v;

    const { heads } = this.grouped(q, keys, values, offset);
    const merged = heads.transpose([0, 2, 1, 3]).reshape([B, n, C]) as tf.Tensor3D;
    return { out: this.projection.apply(merged), cache: { keys, values } };
  }

  /** q [B, heads, T, hs]; k and v [B, kvHeads, T, hs]. */
  private project(x: tf.Tensor3D): { q: tf.Tensor4D; k: tf.Tensor4D; v: tf.Tensor4D } {
    const kvSize = this.kvHeads * this.headSize;
    const [q, k, v] = tf.split(this.qkv.apply(x), [this.embedSize, kvSize, kvSize], -1);
    return {
      q: this.splitHeads(q, this.heads),
      k: this.splitHeads(k, this.kvHeads),
      v: this.splitHeads(v, this.kvHeads),
    };
  }

  /**
   * Attention of queries q [B, heads, n, hs] (positions offset..offset+n-1) to keys and
   * values [B, kvHeads, L, hs]. The query heads of a group are stacked as extra rows,
   * [B, kvHeads, group · n, hs], so each group multiplies its one shared k/v head without
   * copying it. With kvHeads = heads the group is 1 and this is plain multi-head attention.
   */
  private grouped(
    q: tf.Tensor4D,
    k: tf.Tensor4D,
    v: tf.Tensor4D,
    offset: number,
  ): { heads: tf.Tensor4D; weights: tf.Tensor4D } {
    const [B, , n, hs] = q.shape;
    const L = k.shape[2];
    const group = this.heads / this.kvHeads;
    const stacked = q.reshape([B, this.kvHeads, group * n, hs]);
    const mask = MultiHeadAttention.causalMask(n, offset).tile([group, 1]);
    const scores = tf.matMul(stacked, k, false, true).div(Math.sqrt(this.headSize));
    const weights = tf.softmax(scores.add(mask)); // [B, kvHeads, group · n, L]
    return {
      heads: tf.matMul(weights, v).reshape([B, this.heads, n, hs]),
      weights: weights.reshape([B, this.heads, n, L]),
    };
  }

  /** [B, T, n · headSize] -> [B, n, T, headSize] */
  private splitHeads(t: tf.Tensor, n: number): tf.Tensor4D {
    const [B, T] = t.shape;
    return t.reshape([B, T, n, this.headSize]).transpose([0, 2, 1, 3]) as tf.Tensor4D;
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
