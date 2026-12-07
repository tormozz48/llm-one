import { tf } from '../tensor/TensorBackend.js';
import { TfjsLanguageModel } from './TfjsLanguageModel.js';

/**
 * The simplest neural language model: a V x V table of logits.
 * Row `a` holds the scores of every token that may follow token `a`.
 * It sees only the current token, so its context is 1.
 */
export class BigramModel extends TfjsLanguageModel {
  readonly name = 'bigram (gradient descent)';
  readonly contextSize = 1;
  private readonly table: tf.Variable;

  constructor(vocabSize: number) {
    super(vocabSize);
    // Zeros: every next token starts equally likely, loss = ln(V).
    this.table = tf.variable(tf.zeros([vocabSize, vocabSize]), true, 'bigram_table');
  }

  get variables(): tf.Variable[] {
    return [this.table];
  }

  forward(inputs: tf.Tensor2D): tf.Tensor3D {
    return this.embed(inputs, this.table);
  }
}
