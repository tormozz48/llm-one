import type { Sampler } from '../../domain/generation/Sampler.js';
import {
  type CachingLanguageModel,
  canCache,
  type LanguageModel,
} from '../../domain/model/LanguageModel.js';
import type { Tokenizer } from '../../domain/tokenizer/Tokenizer.js';

export interface GenerationOptions {
  /** Use the model's KV cache when it has one. Default true. */
  cache?: boolean;
}

/** Use case: continue a prompt one token at a time (autoregressive generation). */
export class GenerateText {
  constructor(
    private readonly model: LanguageModel,
    private readonly tokenizer: Tokenizer,
  ) {}

  execute(
    prompt: string,
    maxTokens: number,
    sampler: Sampler,
    { cache = true }: GenerationOptions = {},
  ): string {
    const ids = [...this.tokenizer.encode(prompt)];
    if (ids.length === 0) throw new Error('the prompt must contain at least one token');
    const generated =
      cache && canCache(this.model)
        ? this.withCache(this.model, ids, maxTokens, sampler)
        : this.withoutCache(ids, maxTokens, sampler);
    return this.tokenizer.decode(generated);
  }

  /** Every step runs the model over the whole (cropped) context again. */
  private withoutCache(ids: number[], maxTokens: number, sampler: Sampler): number[] {
    for (let i = 0; i < maxTokens; i++) {
      const context = ids.slice(-this.model.contextSize);
      ids.push(sampler.sample(this.model.nextTokenLogits(context)));
    }
    return ids;
  }

  /**
   * The prompt is read once ("prefill"), then each step feeds only the new token.
   * When the cache holds a full context, it is rebuilt from the last half of the text:
   * the model cannot look further back anyway, and positions must start from 0 again.
   */
  private withCache(
    model: CachingLanguageModel,
    ids: number[],
    maxTokens: number,
    sampler: Sampler,
  ): number[] {
    const T = model.contextSize;
    let session = model.startSession();
    try {
      let logits = session.feed(ids.slice(-T));
      for (let i = 0; i < maxTokens; i++) {
        const next = sampler.sample(logits);
        ids.push(next);
        if (i === maxTokens - 1) break;
        if (session.length < T) {
          logits = session.feed([next]);
        } else {
          session.dispose();
          session = model.startSession();
          logits = session.feed(ids.slice(-Math.ceil(T / 2)));
        }
      }
      return ids;
    } finally {
      session.dispose();
    }
  }
}
