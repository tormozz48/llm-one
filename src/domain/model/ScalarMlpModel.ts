import { crossEntropy, sum } from '../autograd/functional.js';
import { MLP } from '../autograd/nn.js';
import { Value } from '../autograd/Value.js';
import type { Batch } from '../dataset/Batch.js';
import type { Random } from '../dataset/Random.js';
import type { LanguageModel, ModelTrainer } from './LanguageModel.js';

/**
 * A bigram-style language model on our own scalar autograd:
 * one-hot(current token) -> MLP -> logits of the next token.
 * Slow (one JS object per number) but every step is visible.
 */
export class ScalarMlpModel implements LanguageModel {
  readonly name = 'scalar MLP (own autograd)';
  readonly contextSize = 1;
  readonly mlp: MLP;

  constructor(
    readonly vocabSize: number,
    hiddenSize: number,
    random: Random,
  ) {
    this.mlp = new MLP([vocabSize, hiddenSize, vocabSize], random);
  }

  parameterCount(): number {
    return this.mlp.parameters().length;
  }

  forward(token: number): Value[] {
    const oneHot = Array.from({ length: this.vocabSize }, (_, i) => new Value(i === token ? 1 : 0));
    return this.mlp.forward(oneHot);
  }

  /** Mean cross-entropy over all positions of the batch, as a graph node. */
  lossValue(batch: Batch): Value {
    const losses = Array.from(batch.inputs, (x, i) =>
      crossEntropy(this.forward(x), batch.targets[i]),
    );
    return sum(losses).div(losses.length);
  }

  loss(batch: Batch): number {
    return this.lossValue(batch).data;
  }

  nextTokenLogits(context: ArrayLike<number>): Float32Array {
    return Float32Array.from(this.forward(context[context.length - 1]), (z) => z.data);
  }
}

/** Plain stochastic gradient descent: p <- p - lr * dL/dp. */
export class ScalarSgdTrainer implements ModelTrainer {
  constructor(
    private readonly model: ScalarMlpModel,
    private readonly learningRate: number,
  ) {}

  step(batch: Batch): number {
    const params = this.model.mlp.parameters();
    for (const p of params) p.grad = 0; // grads accumulate (+=), so reset them every step
    const loss = this.model.lossValue(batch);
    loss.backward();
    for (const p of params) p.data -= this.learningRate * p.grad;
    return loss.data;
  }
}
