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

  row(i: number): { inputs: Int32Array; targets: Int32Array } {
    const start = i * this.blockSize;
    const end = start + this.blockSize;
    return { inputs: this.inputs.subarray(start, end), targets: this.targets.subarray(start, end) };
  }
}
