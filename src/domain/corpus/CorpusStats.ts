/** Character-level statistics of a text. */
export class CorpusStats {
  private readonly frequencies: ReadonlyArray<readonly [string, number]>;

  constructor(text: string) {
    const counts = new Map<string, number>();
    for (const ch of text) counts.set(ch, (counts.get(ch) ?? 0) + 1);
    this.frequencies = [...counts].toSorted((a, b) => b[1] - a[1]);
  }

  get uniqueChars(): number {
    return this.frequencies.length;
  }

  mostFrequent(n: number): ReadonlyArray<readonly [string, number]> {
    return this.frequencies.slice(0, n);
  }

  rarest(n: number): ReadonlyArray<readonly [string, number]> {
    return this.frequencies.slice(-n);
  }
}
