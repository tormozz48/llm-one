---
name: tfjs-wasm
description: Gotchas of @tensorflow/tfjs with the WASM backend in this project (imports, missing gradient kernels, memory). Use when writing or debugging tensor/model/training code.
---

# tfjs + WASM in llm-one

- Import tfjs only through `src/infrastructure/tensor/TensorBackend.ts` (`tf` export) and call
  `await new TensorBackend().init()` before creating any tensor. Creating tensors first falls
  back to the slow `cpu` backend (prints a "Hi, looks like you are running TensorFlow.js in
  Node.js" warning).
- Use the full `@tensorflow/tfjs` package, not `@tensorflow/tfjs-core`: core alone does not
  register gradients and chained ops, and its ESM files cannot be deep-imported under tsx.
- `@tensorflow/tfjs-node` is not used: unmaintained since Jan 2025, native install script is
  blocked by npm 12, vulnerable deps.
- WASM has no `UnsortedSegmentSum` kernel, so `tf.gather` has no gradient. Embedding lookup
  for trainable tables: `tf.matMul(tf.oneHot(ids, vocab).cast('float32'), table)`.
  `gather` is fine at inference time (no gradient needed).
  WebGPU has the gradient, so `TfjsLanguageModel.embed` uses `gather` there (step 13).
- `tf.customGrad` passes every input as float32: cast integer inputs back (`toInt()`), and
  multiply int32 tensors by `tf.scalar(n, 'int32')`, not a plain number (that upcasts).
- `tile` has no gradient for rank-5 tensors (on WebGPU the error reads `OffscreenCanvas is not
  defined`): stay at rank 4 or avoid tile (`MultiHeadAttention.grouped` stacks query heads).
- Profile GPU kernels with `await tf.profile(...)`: `kernels[].kernelTimeMs` and
  `inputShapes`. `npm run profile-training` splits a training step into its parts.
- `optimizer.minimize(f, true)` returns the loss tensor directly (not `{ value }`).
- Wrap per-step work in `tf.tidy` and dispose returned tensors; check `tf.memory().numTensors`
  stays flat across training steps.
- Reference speed on M1: 256x256 matMul ~1 ms (wasm) vs ~36 ms (cpu).
- An uncaught error prints the whole minified emscripten module; read the tail of the output
  (`2>&1 | tail -c 1500`).
- WASM in Node is single-threaded (`getThreadsCount()` = 1, threaded build unsupported).
  `BatchMatMul` dominates training time and its speed varies a lot with matrix shapes;
  profile with `await tf.profile(() => trainer.step(batch))` and aggregate `kernels` by name.
- Reference: GPT 2 blocks, C = 64, batch 32×64 ~0.6 s/step; 4 blocks, C = 128 ~3.8 s/step.
- Threaded WASM build fails in Node ("WASM backend not initialized"). For multi-core use
  `infrastructure/parallel/ParallelTrainer` (worker_threads, data parallel): ~3x on 4
  workers, more workers do not help on M1. Workers load `.ts` via inherited tsx execArgv.
- WebGPU: `new TensorBackend('webgpu')` (Dawn via the `webgpu` package). `dataSync()` is
  unsupported there, so only worker code (async `model.gradients`) runs on the GPU; the
  main thread stays on WASM. 1 GPU worker is fastest; more workers only queue.
