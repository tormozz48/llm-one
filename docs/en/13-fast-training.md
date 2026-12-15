# Step 13. Fast training: profiling and bottlenecks

> **Chronology.** This step was done before steps 11 and 12 (the site shows it before them).

## How it went

I was about to make the model bigger and train it longer, and suddenly realized I had no idea where the time was going right now. The usual advice is to measure first and speed up afterwards. So I built a profiler (a kind of stopwatch that times every part of a training step), fully convinced that copying weights between threads was to blame.

I was wrong. That copying took just 2%. What I found instead was a hidden time thief: checking the model's quality took 55 seconds, which added up to 6.5 minutes out of 20. I never saw it in the log, because the log showed time per step, not time per check. There was also a small thing: a plain loop over indices turned out to be several times faster than the prettier loop over elements. And the GPU was spending a third of its time on operations the size of the whole vocabulary.

After I fixed it all, the check took 0.7 seconds, a step got about 1.9 times faster, and training shrank from 19.6 to 13.7 minutes, with the loss unchanged. I also wondered whether rewriting everything in Rust would help, and it turned out it would barely matter. Now I could confidently go for more data and a bigger model.

For the model to write coherent text, it has to be made larger and trained on more data
(steps 14–17). Each of these changes multiplies training time, so first we need to
understand where the time goes now. The rule of optimization: **measure first, speed up
second**. Guesses about what is slow are often wrong, and this step showed that too.

## The profiler

`npm run profile-training` runs 30 training steps of the current model (2.5 M
parameters, batch 32 × 128) and shows where the step time went. For this,
`ParallelTrainer` now times each part of the step, and the worker reports its own time in
its reply. One more measurement shows the time of loss evaluation.

Inside the GPU part, `tf.profile` gives a per-kernel breakdown: the time of each
operation and the shapes of its inputs.

## What the profile showed

Before the optimizations:

```
total                                      338.5 ms  100%
in worker: forward + backward + read       274.8 ms   81%
messaging (copy weights and gradients)       5.9 ms    2%
main: average gradients                      7.6 ms    2%
main: clip                                  30.4 ms    9%
main: AdamW                                 17.5 ms    5%

Loss evaluation (5 batches × train and val, main thread): 55.3 s,
every 500 steps = 110.6 ms per step
```

Three findings:

1. **Loss evaluation is a hidden time sink.** It ran in the main thread on WASM (CPU)
   and took 55 seconds per check. That is 7 checks per training run, that is **6.5
   minutes out of 20**. We did not see it in the log because "ms per step" does not
   include it.
2. **Clipping takes 30 ms for 2.5 M numbers**, far too much for a single pass over an
   array. The cause: a `for (const x of g)` loop over a typed array in V8 is several
   times slower than a plain index loop.
3. **On the GPU a third of the time went to operations the size of the vocabulary.** The
   kernel profile showed that the heaviest operations work with the `[4096, 4000]` matrix
   (positions × vocabulary):
   - the embedding via `oneHot × matrix` (our workaround for the missing `gather`
     gradient on WASM, step 5) in the forward and backward passes: three multiplications
     by `[4096, 4000]`;
   - cross-entropy from tfjs: its automatic gradient is assembled from about ten
     elementwise operations, and each reads and writes 65 MB.

But the transfer of weights between threads, which we had suspected in the plan, turned
out to be insignificant: 2%.

## What was done

- **Loss evaluation in the GPU worker.** `ParallelTrainer` got a `loss(batch)` method:
  the worker receives the current weights and computes only the forward pass.
  `TrainModel` accepts an "evaluator" (`LossEvaluator`), which by default is the model
  itself. 55 s → 0.7 s.
- **Clipping with an index loop.** 30 ms → 8 ms.
- **Our own cross-entropy gradient** (`crossEntropy.ts`, via `tf.customGrad`). The
  formulas are known in closed form:

  ```
  loss       = mean( logSumExp(logits) − logits[target] )
  dL/dlogits = (softmax(logits) − oneHot(target)) / N
  ```

  Instead of ten passes over `[4096, 4000]` only a few remain. A test checks the value
  and the gradient against the library version.

- **Embedding via `gather` on the GPU.** The WebGPU backend has a `gather` gradient, so
  in the worker the embedding table is read by indices, without the `[4096, 4000]`
  matrix. On WASM the old approach remains.

GPU part of the step: 242 → 203 ms.

## Result

After the optimizations:

```
total                                      233.5 ms  100%
in worker: forward + backward + read       206.7 ms   89%
messaging (copy weights and gradients)       3.6 ms    2%
main: average gradients                      4.5 ms    2%
main: clip                                   7.7 ms    3%
main: AdamW                                 10.2 ms    4%

Loss evaluation (in the worker): 0.7 s, every 500 steps = 1.4 ms per step
```

|                                       | before   | after              |
| ------------------------------------- | -------- | ------------------ |
| step (profile)                        | 338 ms   | 234 ms             |
| loss evaluation, amortized per step   | 111 ms   | 1.4 ms             |
| total per step                        | ~450 ms  | ~235 ms (**1.9×**) |
| full `train-gpt` training, 3000 steps | 19.6 min | 13.7 min           |

The loss matched the previous run to the third decimal (1.270 per character): the math
did not change. The speedup in full training is smaller than in the profile because a
MacBook GPU does not run at a constant frequency, and the profile has no data loading or
generation at the end.

## What is bound by the GPU next, and will Rust help

Now 89% of the step is GPU computation. Let us estimate how well it uses the hardware. A
training step costs roughly `6 × parameters × tokens` operations plus attention: about 67
billion floating-point operations. In 0.207 s that is **~325 GFLOPS**. The M1 GPU is
capable of roughly 2.6 TFLOPS in float32, so we use **~12%**.

The reasons are in tfjs-webgpu:

- every action is a separate kernel: 1400 kernel launches per step, and intermediate
  tensors are written to memory and read back each time (no operation fusion);
- matrix multiplication in tfjs is noticeably slower than in optimized libraries (Metal
  Performance Shaders, MLX);
- there is no float16 and no flash attention.

What a move to Rust would give (an answer to the question from the discussion):

| part                         | share of step | what Rust would give                                                                                                        |
| ---------------------------- | ------------- | --------------------------------------------------------------------------------------------------------------------------- |
| CPU: average, clip, AdamW    | ~10% (22 ms)  | with SIMD and threads 3–10× faster, that is −15–20 ms, **~8%** of the step. Through napi-rs only this part can be moved out |
| GPU via WebGPU (wgpu)        | 89%           | almost nothing: the same kernels of the same quality                                                                        |
| GPU via Metal (candle, burn) | 89%           | probably **2–4×** thanks to MPS matrices and fused kernels                                                                  |

Conclusion: there is no point in rewriting the CPU part in Rust, it is already only 10%.
A real gain would come only from a different GPU engine with good kernels, and that is
not necessarily Rust: MLX or PyTorch with MPS would give the same. But that would mean
giving up "our own model in TypeScript", that is, the point of the project. For steps
14–17 the current speed is enough: a 20 M parameter model will take ~2 s per step, and
10 000 steps is 5–6 hours overnight. It is worth returning to the question of the engine
if that turns out to be too little.

## Code

```
src/cli/profile-training.ts                  profiler
src/infrastructure/parallel/ParallelTrainer.ts   timings in lastStep, loss() in the worker
src/infrastructure/parallel/gradient-worker.ts   time in the reply, 'loss' request
src/infrastructure/model/crossEntropy.ts      cross-entropy with its own gradient
src/infrastructure/model/TfjsLanguageModel.ts gather embedding on the GPU, lossAsync
src/domain/model/LossEstimator.ts             estimateAsync for an asynchronous evaluator
src/domain/training/gradientClipping.ts       index loop
```

## Running

```bash
npm run profile-training        # 30 steps, time breakdown, ~1 min
npm run profile-training -- 100 # more steps for accuracy
```
