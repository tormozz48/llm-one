import { TensorBackend, tf } from '../infrastructure/tensor/TensorBackend.js';

await new TensorBackend().init();
console.log('backend:', tf.getBackend());

// 1. Matrix multiply speed: the core operation of every neural network.
const n = 256;
const a = tf.randomNormal([n, n]);
tf.matMul(a, a).dataSync(); // warm-up
const runs = 20;
const start = performance.now();
for (let i = 0; i < runs; i++) tf.matMul(a, a).dataSync();
const ms = (performance.now() - start) / runs;
const gflops = (2 * n ** 3) / (ms / 1000) / 1e9;
console.log(`matMul ${n}x${n}: ${ms.toFixed(2)} ms (${gflops.toFixed(1)} GFLOP/s)`);

// 2. Autograd: for f(x) = sum(x^2) the gradient is 2x.
const x = tf.tensor1d([1, 2, 3]);
const grad = tf.grad((t: tf.Tensor) => t.square().sum())(x);
console.log('x       =', Array.from(x.dataSync()));
console.log('df/dx   =', Array.from(grad.dataSync()), '(expected [2, 4, 6])');
