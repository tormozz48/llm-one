import { type QuantizedTensor, Quantizer } from './Quantizer.js';

/** A trained model's weights after quantization: small vectors stay float32. */
export interface QuantizedModel {
  /** Model description, as in a checkpoint. */
  model: unknown;
  step: number;
  valLoss: number;
  tensors: (Float32Array | QuantizedTensor)[];
}

/**
 * Quantizes the matrices (tensors of at least `minLength` values) and keeps norm
 * gains and biases in float32: they are a tiny share of the size but sensitive.
 */
export function quantizeWeights(
  weights: readonly Float32Array[],
  quantizer: Quantizer,
  minLength = 1024,
): (Float32Array | QuantizedTensor)[] {
  return weights.map((w) => (w.length >= minLength ? quantizer.quantize(w) : w));
}

export function dequantizeWeights(
  tensors: readonly (Float32Array | QuantizedTensor)[],
): Float32Array[] {
  return tensors.map((t) => (t instanceof Float32Array ? t : Quantizer.dequantize(t)));
}

/** Bytes needed to store the tensors. */
export function storedBytes(tensors: readonly (Float32Array | QuantizedTensor)[]): number {
  return tensors.reduce(
    (n, t) => n + (t instanceof Float32Array ? t.byteLength : Quantizer.bytes(t)),
    0,
  );
}
