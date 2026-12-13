import type { CachingLanguageModel, InferenceSession } from '../../domain/model/LanguageModel.js';
import { tf } from '../tensor/TensorBackend.js';
import type { FeedForwardKind } from './layers/FeedForward.js';
import { Linear } from './layers/Linear.js';
import { Initializer } from './layers/Module.js';
import type { KvCache } from './layers/MultiHeadAttention.js';
import { createNorm, type Norm, type NormKind } from './layers/Norm.js';
import { RotaryEmbedding } from './layers/RotaryEmbedding.js';
import { TransformerBlock } from './layers/TransformerBlock.js';
import { TfjsLanguageModel } from './TfjsLanguageModel.js';

export interface GptSettings {
  vocabSize: number;
  contextSize: number;
  embedSize: number;
  heads: number;
  layers: number;
  seed: number;
  /**
   * How the model knows token order: 'learned' adds a trained vector per position
   * (GPT-2), 'rope' rotates q and k by position inside attention (Llama). Default 'learned'.
   */
  positional?: 'learned' | 'rope';
  /** 'layer' (GPT-2) or 'rms' (Llama). Default 'layer'. */
  norm?: NormKind;
  /** 'gelu' (GPT-2) or 'swiglu' (Llama). Default 'gelu'. */
  feedForward?: FeedForwardKind;
  /**
   * Weight tying: the output layer reuses the token embedding matrix (logits = x·Eᵀ)
   * instead of having its own V × C matrix. Default false.
   */
  tieEmbeddings?: boolean;
  /**
   * Grouped-query attention: heads that get own keys and values; each is shared by
   * heads / kvHeads query heads. Default: heads (ordinary multi-head attention).
   */
  kvHeads?: number;
}

/**
 * A small GPT (decoder-only transformer):
 *
 *   x = tokenEmbedding(ids) (+ positionEmbedding, unless RoPE is used)
 *   x = block_1(x) ... block_N(x)
 *   logits = head(norm(x))
 */
export class GptModel extends TfjsLanguageModel implements CachingLanguageModel {
  readonly name = 'GPT';
  readonly contextSize: number;
  readonly blocks: TransformerBlock[];
  private readonly tokenEmbedding: tf.Variable;
  private readonly positionEmbedding?: tf.Variable;
  private readonly finalNorm: Norm;
  /** Absent with weight tying: the token embedding is used instead. */
  private readonly head?: Linear;

  constructor(readonly settings: GptSettings) {
    super(settings.vocabSize);
    const { vocabSize: V, contextSize: T, embedSize: C, heads, layers } = settings;
    this.contextSize = T;
    const init = new Initializer(settings.seed);
    // GPT-2: residual projections start smaller, so the sum of N blocks keeps its scale.
    const residualStd = 0.02 / Math.sqrt(2 * layers);
    this.tokenEmbedding = init.normal([V, C], 0.02);
    const rope = settings.positional === 'rope' ? new RotaryEmbedding(C / heads, T) : undefined;
    if (!rope) this.positionEmbedding = init.normal([T, C], 0.02);
    this.blocks = Array.from(
      { length: layers },
      () =>
        new TransformerBlock(C, heads, init, residualStd, {
          rope,
          norm: settings.norm,
          feedForward: settings.feedForward,
          kvHeads: settings.kvHeads,
        }),
    );
    this.finalNorm = createNorm(settings.norm ?? 'layer', C, init);
    if (!settings.tieEmbeddings) this.head = new Linear(C, V, init);
  }

  get variables(): tf.Variable[] {
    return [
      this.tokenEmbedding,
      ...(this.positionEmbedding ? [this.positionEmbedding] : []),
      ...this.blocks.flatMap((b) => b.variables),
      ...this.finalNorm.variables,
      ...(this.head?.variables ?? []),
    ];
  }

  forward(inputs: tf.Tensor2D): tf.Tensor3D {
    const x = this.blocks.reduce((h, block) => block.apply(h), this.embedInputs(inputs));
    return this.logits(this.finalNorm.apply(x));
  }

  startSession(): InferenceSession {
    return new GptSession(this);
  }

  /**
   * Runs new tokens through the model after the cached ones (one cache per block).
   * Returns the logits after the last new token and the extended caches; the caller
   * owns the returned tensors.
   */
  forwardCached(
    ids: ArrayLike<number>,
    caches: readonly KvCache[] | undefined,
  ): { logits: Float32Array; caches: KvCache[] } {
    const offset = caches?.[0]?.keys.shape[2] ?? 0;
    const n = ids.length;
    // tidy frees every intermediate tensor; the returned ones (logits, keys, values) stay.
    const [logitsTensor, ...kv] = tf.tidy(() => {
      let x = this.embedInputs(tf.tensor2d(Int32Array.from(ids), [1, n], 'int32'), offset);
      const kept: tf.Tensor[] = [];
      this.blocks.forEach((block, i) => {
        const { out, cache } = block.applyCached(x, caches?.[i]);
        kept.push(cache.keys, cache.values);
        x = out;
      });
      // Only the last position is needed to pick the next token.
      const last = x.slice([0, n - 1, 0], [1, 1, this.settings.embedSize]) as tf.Tensor3D;
      return [this.logits(this.finalNorm.apply(last)), ...kept];
    });
    const logits = logitsTensor.dataSync() as Float32Array;
    logitsTensor.dispose();
    const next = this.blocks.map((_, i) => ({
      keys: kv[2 * i] as tf.Tensor4D,
      values: kv[2 * i + 1] as tf.Tensor4D,
    }));
    return { logits, caches: next };
  }

  /** Attention weights of every layer and head for one sequence: [layer][head][T][T]. */
  attentionMaps(ids: ArrayLike<number>): number[][][][] {
    return tf.tidy(() => {
      let x = this.embedInputs(tf.tensor2d(Int32Array.from(ids), [1, ids.length], 'int32'));
      const maps: number[][][][] = [];
      for (const block of this.blocks) {
        const { out, weights } = block.applyWithWeights(x);
        maps.push((weights.arraySync() as number[][][][])[0]);
        x = out;
      }
      return maps;
    });
  }

  /** [B, T, C] -> [B, T, V]: own head, or the transposed token embedding when tied. */
  private logits(x: tf.Tensor3D): tf.Tensor3D {
    if (this.head) return this.head.apply(x);
    const [B, T, C] = x.shape;
    const flat = x.reshape([B * T, C]) as tf.Tensor2D;
    return tf.matMul(flat, this.tokenEmbedding, false, true).reshape([B, T, this.vocabSize]);
  }

  private embedInputs(inputs: tf.Tensor2D, offset = 0): tf.Tensor3D {
    const [, T] = inputs.shape;
    if (offset + T > this.contextSize)
      throw new Error(`sequence ${offset + T} longer than context ${this.contextSize}`);
    const tokens = this.embed(inputs, this.tokenEmbedding);
    if (!this.positionEmbedding) return tokens; // RoPE: positions enter inside attention
    const positions = this.positionEmbedding.slice([offset, 0], [T, this.settings.embedSize]);
    return tokens.add(positions) as tf.Tensor3D;
  }
}

/** A generation session of a GptModel: holds the KV cache of every block. */
class GptSession implements InferenceSession {
  private caches?: KvCache[];

  constructor(private readonly model: GptModel) {}

  get length(): number {
    return this.caches?.[0]?.keys.shape[2] ?? 0;
  }

  feed(ids: ArrayLike<number>): Float32Array {
    const { logits, caches } = this.model.forwardCached(ids, this.caches);
    this.dispose();
    this.caches = caches;
    return logits;
  }

  dispose(): void {
    this.caches?.forEach((c) => tf.dispose([c.keys, c.values]));
    this.caches = undefined;
  }
}
