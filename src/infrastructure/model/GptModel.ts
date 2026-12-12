import { tf } from '../tensor/TensorBackend.js';
import { LayerNorm } from './layers/LayerNorm.js';
import { Linear } from './layers/Linear.js';
import { Initializer } from './layers/Module.js';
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
}

/**
 * A small GPT (decoder-only transformer):
 *
 *   x = tokenEmbedding(ids) (+ positionEmbedding, unless RoPE is used)
 *   x = block_1(x) ... block_N(x)
 *   logits = head(norm(x))
 */
export class GptModel extends TfjsLanguageModel {
  readonly name = 'GPT';
  readonly contextSize: number;
  readonly blocks: TransformerBlock[];
  private readonly tokenEmbedding: tf.Variable;
  private readonly positionEmbedding?: tf.Variable;
  private readonly finalNorm: LayerNorm;
  private readonly head: Linear;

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
      () => new TransformerBlock(C, heads, init, residualStd, rope),
    );
    this.finalNorm = new LayerNorm(C, init);
    this.head = new Linear(C, V, init);
  }

  get variables(): tf.Variable[] {
    return [
      this.tokenEmbedding,
      ...(this.positionEmbedding ? [this.positionEmbedding] : []),
      ...this.blocks.flatMap((b) => b.variables),
      ...this.finalNorm.variables,
      ...this.head.variables,
    ];
  }

  forward(inputs: tf.Tensor2D): tf.Tensor3D {
    const x = this.blocks.reduce((h, block) => block.apply(h), this.embedInputs(inputs));
    return this.head.apply(this.finalNorm.apply(x));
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

  private embedInputs(inputs: tf.Tensor2D): tf.Tensor3D {
    const [, T] = inputs.shape;
    if (T > this.contextSize)
      throw new Error(`sequence ${T} longer than context ${this.contextSize}`);
    const tokens = this.embed(inputs, this.tokenEmbedding);
    if (!this.positionEmbedding) return tokens; // RoPE: positions enter inside attention
    const positions = this.positionEmbedding.slice([0, 0], [T, this.settings.embedSize]);
    return tokens.add(positions) as tf.Tensor3D;
  }
}
