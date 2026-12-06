import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { CharTokenizer } from '../../domain/tokenizer/CharTokenizer.js';
import type { TokenizerRepository } from '../../domain/tokenizer/ports.js';

interface TokenizerFile {
  type: 'char';
  chars: string[];
}

export class FileTokenizerRepository implements TokenizerRepository {
  constructor(private readonly file: string) {}

  async save(tokenizer: CharTokenizer): Promise<void> {
    const data: TokenizerFile = { type: 'char', chars: [...tokenizer.chars] };
    await mkdir(path.dirname(this.file), { recursive: true });
    await writeFile(this.file, JSON.stringify(data));
  }

  async load(): Promise<CharTokenizer> {
    const data = JSON.parse(await readFile(this.file, 'utf8')) as TokenizerFile;
    return new CharTokenizer(data.chars);
  }
}
