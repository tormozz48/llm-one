import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { BpeTokenizer, type Merge } from '../../domain/tokenizer/BpeTokenizer.js';
import { CharTokenizer } from '../../domain/tokenizer/CharTokenizer.js';
import type { TokenizerRepository } from '../../domain/tokenizer/ports.js';
import type { Tokenizer } from '../../domain/tokenizer/Tokenizer.js';

type TokenizerFile =
  | { type: 'char'; chars: string[] }
  | { type: 'bpe'; chars: string[]; merges: Merge[] };

export class FileTokenizerRepository implements TokenizerRepository {
  constructor(readonly file: string) {}

  async save(tokenizer: Tokenizer): Promise<void> {
    let data: TokenizerFile;
    if (tokenizer instanceof BpeTokenizer) {
      data = { type: 'bpe', chars: [...tokenizer.base.chars], merges: [...tokenizer.merges] };
    } else if (tokenizer instanceof CharTokenizer) {
      data = { type: 'char', chars: [...tokenizer.chars] };
    } else {
      throw new Error('unsupported tokenizer');
    }
    await mkdir(path.dirname(this.file), { recursive: true });
    await writeFile(this.file, JSON.stringify(data));
  }

  async load(): Promise<Tokenizer> {
    const data = JSON.parse(await readFile(this.file, 'utf8')) as TokenizerFile;
    const chars = new CharTokenizer(data.chars);
    return data.type === 'bpe' ? new BpeTokenizer(chars, data.merges) : chars;
  }
}
