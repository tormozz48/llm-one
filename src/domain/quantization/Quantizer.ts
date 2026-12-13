/** Bits per stored weight: 8 (int8, −127..127) or 4 (int4, −8..7). */
export type QuantBits = 8 | 4;

/**
 * A weight tensor stored as small integers: every group of `groupSize` consecutive
 * values has one float scale, and value ≈ integer × scale. int4 packs two values per
 * byte (low nibble first), each stored as integer + 8.
 */
export interface QuantizedTensor {
  bits: QuantBits;
  length: number;
  groupSize: number;
  scales: Float32Array;
  data: Uint8Array;
}

/**
 * Symmetric absmax quantization, as in llama.cpp's Q8_0 and Q4_0: in each group the
 * largest |value| maps to the largest integer, so scale = max|w| / 127 (or / 7) and
 * q = round(w / scale). Smaller groups follow the local range of the weights more
 * closely and lose less precision, at the cost of one scale per group.
 */
export class Quantizer {
  constructor(
    readonly bits: QuantBits,
    /** Values per scale; Infinity = one scale for the whole tensor. */
    readonly groupSize: number,
  ) {}

  get maxLevel(): number {
    return this.bits === 8 ? 127 : 7;
  }

  quantize(weights: Float32Array): QuantizedTensor {
    const length = weights.length;
    const groupSize = Math.min(this.groupSize, length);
    const groups = Math.ceil(length / groupSize);
    const scales = new Float32Array(groups);
    const levels = new Int8Array(length);
    const max = this.maxLevel;
    for (let g = 0; g < groups; g++) {
      const end = Math.min((g + 1) * groupSize, length);
      let absMax = 0;
      for (let i = g * groupSize; i < end; i++) absMax = Math.max(absMax, Math.abs(weights[i]));
      const scale = absMax / max || 1;
      scales[g] = scale;
      for (let i = g * groupSize; i < end; i++) {
        levels[i] = Math.max(-max, Math.min(max, Math.round(weights[i] / scale)));
      }
    }
    const data = this.bits === 8 ? new Uint8Array(levels.buffer) : packNibbles(levels);
    return { bits: this.bits, length, groupSize, scales, data };
  }

  static dequantize(q: QuantizedTensor): Float32Array {
    const out = new Float32Array(q.length);
    const signed =
      q.bits === 8 ? new Int8Array(q.data.buffer, q.data.byteOffset, q.length) : undefined;
    for (let i = 0; i < q.length; i++) {
      const level = signed ? signed[i] : ((q.data[i >> 1] >> ((i & 1) * 4)) & 15) - 8;
      out[i] = level * q.scales[Math.floor(i / q.groupSize)];
    }
    return out;
  }

  /** Stored size: integers plus float32 scales. */
  static bytes(q: QuantizedTensor): number {
    return q.data.byteLength + q.scales.byteLength;
  }
}

function packNibbles(levels: Int8Array): Uint8Array {
  const packed = new Uint8Array(Math.ceil(levels.length / 2));
  for (let i = 0; i < levels.length; i++) packed[i >> 1] |= (levels[i] + 8) << ((i & 1) * 4);
  return packed;
}
