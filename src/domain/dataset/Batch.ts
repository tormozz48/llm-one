/**
 * A training batch: `batchSize` rows of `blockSize` tokens, stored row by row.
 * targets[i] is the token that follows inputs[i] in the text, so every position
 * is one "predict the next token" example.
 */
export class Batch {
  constructor(
    readonly inputs: Int32Array,
    readonly targets: Int32Array,
    readonly batchSize: number,
    readonly blockSize: number,
  ) {}

  /**
   * Splits the rows into `parts` smaller batches of nearly equal size, in order
   * (for data-parallel training). Views share memory with this batch.
   */
  split(parts: number): Batch[] {
    if (parts < 1 || parts > this.batchSize) {
      throw new Error(`cannot split ${this.batchSize} rows into ${parts} parts`);
    }
    const batches: Batch[] = [];
    let from = 0;
    for (let p = 0; p < parts; p++) {
      const to = Math.round(((p + 1) * this.batchSize) / parts);
      const [start, end] = [from * this.blockSize, to * this.blockSize];
      batches.push(
        new Batch(
          this.inputs.subarray(start, end),
          this.targets.subarray(start, end),
          to - from,
          this.blockSize,
        ),
      );
      from = to;
    }
    return batches;
  }

  row(i: number): { inputs: Int32Array; targets: Int32Array } {
    const start = i * this.blockSize;
    const end = start + this.blockSize;
    return { inputs: this.inputs.subarray(start, end), targets: this.targets.subarray(start, end) };
  }
}
