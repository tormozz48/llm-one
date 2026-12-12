import { GptModel, type GptSettings } from '../model/GptModel.js';
import {
  type AttentionModelSettings,
  SingleHeadAttentionModel,
} from '../model/SingleHeadAttentionModel.js';
import type { TfjsLanguageModel } from '../model/TfjsLanguageModel.js';

/**
 * A plain-data description of a model. Worker threads share no objects with the
 * main thread, so each one rebuilds its own copy of the model from this.
 */
export type ModelSpec =
  | { kind: 'gpt'; settings: GptSettings }
  | { kind: 'attention'; settings: AttentionModelSettings };

export function createModel(spec: ModelSpec): TfjsLanguageModel {
  switch (spec.kind) {
    case 'gpt':
      return new GptModel(spec.settings);
    case 'attention':
      return new SingleHeadAttentionModel(spec.settings);
  }
}
