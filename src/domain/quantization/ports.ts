import type { QuantizedModel } from './QuantizedModel.js';

/** Where quantized models are stored. */
export interface QuantizedModelRepository {
  save(model: QuantizedModel): Promise<void>;
  /** The saved model, or undefined when there is none. */
  load(): Promise<QuantizedModel | undefined>;
}
