import type { tf } from '../../tensor/TensorBackend.js';
import { createFeedForward, type FeedForwardKind } from './FeedForward.js';
import type { Initializer, Module } from './Module.js';
import { type KvCache, MultiHeadAttention } from './MultiHeadAttention.js';
import { createNorm, type Norm, type NormKind } from './Norm.js';
import type { RotaryEmbedding } from './RotaryEmbedding.js';

export interface BlockOptions {
  /** Rotate q and k by position (RoPE). */
  rope?: RotaryEmbedding;
  /** 'layer' (GPT-2) or 'rms' (Llama). Default 'layer'. */
  norm?: NormKind;
  /** 'gelu' (GPT-2) or 'swiglu' (Llama). Default 'gelu'. */
  feedForward?: FeedForwardKind;
  /** Key/value heads for grouped-query attention. Default: one per head. */
  kvHeads?: number;
}

/**
 * One transformer block, pre-norm variant (GPT-2 and later):
 *
 *   x = x + attention(norm1(x))   communicate between positions
 *   x = x + feedForward(norm2(x)) compute within each position
 *
 * The residual "x + ..." gives every layer a direct path for the input and for
 * the gradient, so deep stacks still train.
 */
export class TransformerBlock implements Module {
  readonly attention: MultiHeadAttention;
  private readonly norm1: Norm;
  private readonly norm2: Norm;
  private readonly feedForward: Module & { apply(x: tf.Tensor3D): tf.Tensor3D };

  constructor(
    embedSize: number,
    heads: number,
    init: Initializer,
    residualStd: number,
    { rope, norm = 'layer', feedForward = 'gelu', kvHeads }: BlockOptions = {},
  ) {
    this.norm1 = createNorm(norm, embedSize, init);
    this.attention = new MultiHeadAttention(embedSize, heads, init, residualStd, rope, kvHeads);
    this.norm2 = createNorm(norm, embedSize, init);
    this.feedForward = createFeedForward(feedForward, embedSize, init, residualStd);
  }

  get variables(): tf.Variable[] {
    return [
      ...this.norm1.variables,
      ...this.attention.variables,
      ...this.norm2.variables,
      ...this.feedForward.variables,
    ];
  }

  apply(x: tf.Tensor3D): tf.Tensor3D {
    const h = x.add(this.attention.apply(this.norm1.apply(x))) as tf.Tensor3D;
    return h.add(this.feedForward.apply(this.norm2.apply(h))) as tf.Tensor3D;
  }

  /** Same as apply for new tokens after cached ones; returns the extended cache. */
  applyCached(x: tf.Tensor3D, cache?: KvCache): { out: tf.Tensor3D; cache: KvCache } {
    const attended = this.attention.attendCached(this.norm1.apply(x), cache);
    const h = x.add(attended.out) as tf.Tensor3D;
    const out = h.add(this.feedForward.apply(this.norm2.apply(h))) as tf.Tensor3D;
    return { out, cache: attended.cache };
  }

  /** Same as apply, also returning this block's attention weights. */
  applyWithWeights(x: tf.Tensor3D): { out: tf.Tensor3D; weights: tf.Tensor4D } {
    const { out, weights } = this.attention.attend(this.norm1.apply(x));
    const h = x.add(out) as tf.Tensor3D;
    return { out: h.add(this.feedForward.apply(this.norm2.apply(h))) as tf.Tensor3D, weights };
  }
}
