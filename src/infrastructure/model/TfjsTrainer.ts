import type { Batch } from '../../domain/dataset/Batch.js';
import type { ModelTrainer } from '../../domain/model/LanguageModel.js';
import { tf } from '../tensor/TensorBackend.js';
import type { TfjsLanguageModel } from './TfjsLanguageModel.js';

/**
 * One training step: forward pass -> loss -> gradients (autograd) -> optimizer update.
 * Adam adapts the step size per parameter; it is the default choice for transformers.
 */
export class TfjsTrainer implements ModelTrainer {
  private readonly optimizer: tf.Optimizer;

  constructor(
    private readonly model: TfjsLanguageModel,
    learningRate: number,
  ) {
    this.optimizer = tf.train.adam(learningRate);
  }

  step(batch: Batch): number {
    return tf.tidy(() => {
      const loss = this.optimizer.minimize(
        () => this.model.lossTensor(batch),
        true,
        this.model.variables,
      );
      return loss!.dataSync()[0];
    });
  }
}
