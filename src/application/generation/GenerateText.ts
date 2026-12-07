import type { Sampler } from '../../domain/generation/Sampler.js';
import type { LanguageModel } from '../../domain/model/LanguageModel.js';
import type { Tokenizer } from '../../domain/tokenizer/Tokenizer.js';

/** Use case: continue a prompt one token at a time (autoregressive generation). */
export class GenerateText {
  constructor(
    private readonly model: LanguageModel,
    private readonly tokenizer: Tokenizer,
  ) {}

  execute(prompt: string, maxTokens: number, sampler: Sampler): string {
    const ids = [...this.tokenizer.encode(prompt)];
    for (let i = 0; i < maxTokens; i++) {
      const context = ids.slice(-this.model.contextSize);
      ids.push(sampler.sample(this.model.nextTokenLogits(context)));
    }
    return this.tokenizer.decode(ids);
  }
}
