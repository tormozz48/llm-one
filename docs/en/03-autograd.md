# Step 3. Our own autograd on scalars

## How it went

Until now, a library had been working out for me which way and how much to turn each parameter so the model would make fewer mistakes. I did not like using that as a magic box, so I decided to build the mechanism myself. It turned out to be about 150 lines.

The idea is surprisingly simple. A derivative is just sensitivity: nudge a knob a little and see how much the error moves. Testing every knob one by one would take forever, but if you record the chain of calculations and walk it backwards, you get every answer in a single pass. Each operation only has to know its own tiny piece.

I checked the result three ways: with my code, by brute-force nudging, and with the library. The numbers matched to the sixth decimal, and that was the moment the magic turned into something I understood. Then I built a tiny network on top of it with 412 parameters, shrank the alphabet to eleven letters, and in about two hundred steps it reached the bigram ceiling.

It was slow, though: 35 milliseconds a step for 412 parameters, while the library handled 25,921 parameters in 45 milliseconds. It works on whole tables of numbers at once, and I was working on single numbers. So I went back to the library, but without the feeling of a black box.

## Why

In step 2 tfjs computed the gradients for us: we wrote only the forward pass (logits and loss), and
`optimizer.minimize` produced `∂loss/∂W` for all 25,921 parameters. This mechanism
is called **automatic differentiation** (autograd, reverse mode) and underlies
the training of any neural network, from a bigram to GPT-4. Here we write it ourselves in about
150 lines so that it stops being a black box.

## The derivative as "sensitivity"

`∂L/∂w` answers the question: if we increase `w` slightly, how much does the loss change?

- `∂L/∂w > 0`: increasing `w` increases the loss, so `w` should be decreased.
- `∂L/∂w < 0`: the opposite.

Hence gradient descent: `w ← w − lr · ∂L/∂w`.

The derivative can also be computed numerically, `(L(w + h) − L(w − h)) / 2h`, but that takes two
model runs **per parameter**. For a million parameters that is a million runs
per step. Autograd computes all the derivatives in **one** backward pass.

## Computation graph and the chain rule

Each operation creates a new `Value` node and remembers what it was computed from. For a neuron
`o = tanh(x1·w1 + x2·w2 + b)`:

```mermaid
flowchart LR
    x1((x1)) --> m1["(*)"]
    w1((w1)) --> m1
    x2((x2)) --> m2["(*)"]
    w2((w2)) --> m2
    m1 --> a1["(+)"]
    m2 --> a1
    a1 --> a2["(+)"]
    b((b)) --> a2
    a2 -->|n| t["tanh"] --> o((o))
```

**The chain rule**: if `o` depends on `n`, and `n` on `w`, then
`∂o/∂w = ∂o/∂n · ∂n/∂w`. So the gradient can be passed from the output to the inputs one
node at a time. Each operation only needs to know its own **local** derivative:

| operation    | local derivatives                                    |
| ------------ | ---------------------------------------------------- |
| `c = a + b`  | `∂c/∂a = 1`, `∂c/∂b = 1` (the gradient is copied)    |
| `c = a · b`  | `∂c/∂a = b`, `∂c/∂b = a` (the gradient is "swapped") |
| `c = aⁿ`     | `n · aⁿ⁻¹`                                           |
| `c = eᵃ`     | `eᵃ` (that is, `c` itself)                           |
| `c = ln a`   | `1 / a`                                              |
| `c = tanh a` | `1 − tanh²(a)`                                       |
| `c = relu a` | `1` if `a > 0`, otherwise `0`                        |

Subtraction and division are built from these: `a − b = a + (−1)·b`, `a / b = a · b⁻¹`.

In the code each node has a `backwardStep`, which takes `out.grad` (the already known
`∂L/∂out`) and **adds** its contribution to the `grad` of the inputs:

```ts
mul(other) {
  const out = new Value(this.data * other.data, [this, other]);
  out.backwardStep = () => {
    this.grad  += other.data * out.grad;
    other.grad += this.data  * out.grad;
  };
  return out;
}
```

### Why `+=` and not `=`

A node can be used several times: in `y = a·a + a` the variable `a` appears three times, and
`∂y/∂a = 2a + 1` is the sum over three paths. So gradients **accumulate**, and before
each training step they must be zeroed (`p.grad = 0`). In PyTorch this is `optimizer.zero_grad()`.

### Traversal order

`backward()` sets `grad = 1` at the output (`∂L/∂L = 1`) and calls the nodes' `backwardStep` in
**reverse topological order**. This way a node's gradient is fully collected from everything that
uses it before it passes it further. We do the topological sort with an
iterative DFS: the graph of a real model contains hundreds of thousands of nodes, and recursion would crash
with a stack overflow (a test on a graph of depth 100,000 checks this).

## Verification: three ways give the same result

`npm run autograd-demo`, part 1:

```
o = tanh(x1*w1 + x2*w2 + b) = 0.706419

param   our autograd   numerical      tfjs
x1        -1.502915    -1.502915  -1.502915
x2         0.500972     0.500972   0.500972
w1         1.001943     1.001943   1.001943
w2         0.000000     0.000000   0.000000
b          0.500972     0.500972   0.500972
```

Our autograd, the numerical derivative, and tfjs agree to the sixth decimal place. `∂o/∂w2 = 0`
because `x2 = 0`: a weight multiplied by zero does not affect the output.

## Cross-entropy and its elegant gradient

The loss from step 2 on our `Value` (`crossEntropy` in `functional.ts`):

```
L = −log softmax(z)[y] = log Σ exp(z_j) − z_y
```

Its gradient with respect to the logits turns out to be very simple (verified by a test):

```
∂L/∂z_i = softmax(z)_i − [i = y]
```

That is, "what the model predicted" minus "what was correct". If the model gave the
correct token a probability of 0.9, its logit is pushed up with force 0.1, and all the
others are pushed down in proportion to their probabilities. This is the signal that any
language model learns from.

## Neurons, layers, MLP

We build a neural network from `Value` (`nn.ts`):

- **Neuron**: `tanh(w · x + b)`, a weighted sum of inputs and a nonlinearity.
- **Layer**: several neurons on the same inputs.
- **MLP** (multilayer perceptron): layers in sequence; hidden ones use `tanh`, the last one is
  linear and outputs the logits.

Weights start random in `[−1, 1] / √n_inputs`. Without randomness all neurons in a layer
would receive the same gradient and stay identical. Dividing by `√n` keeps the sum
on the order of one regardless of the number of inputs; otherwise `tanh` saturates immediately and the gradients
vanish.

**Nonlinearity** is mandatory: a composition of linear layers is again linear, and without `tanh`
two layers would be no more powerful than one.

## Training on our autograd

`ScalarMlpModel` implements the same `LanguageModel` interface as the bigrams from step 2, and
`ScalarSgdTrainer` the same `ModelTrainer`. So the `TrainModel` training loop and
`LossEstimator` are used **without changes**: they do not care what the
gradients are computed with.

The model: `one-hot(current character) → 16 tanh neurons → logits`. The optimizer is the simplest,
SGD without Adam, so the full step is visible:

```ts
for (const p of params) p.grad = 0; // zero out the accumulated gradients
const loss = model.lossValue(batch); // forward: build the graph
loss.backward(); // backward: gradients of all parameters
for (const p of params) p.data -= lr * p.grad; // descent step
```

Scalar autograd is slow (a separate JS object and closure for every number), so
the alphabet is cut down to the 11 most frequent characters plus `<unk>`, V = 12:

```
Alphabet: " авеилнорст" + <unk>, V = 12
Uniform guess: ln(V) = 2.485
Counting bigram (ceiling): val loss 1.948

[scalar MLP (own autograd)] 12 -> 16 (tanh) -> 12, 412 parameters
step    0: train 2.485, val 2.487
step  200: train 1.999, val 1.953  (39.4 ms/step)
step  400: train 1.967, val 1.942  (34.4 ms/step)
step  600: train 1.966, val 1.975  (33.6 ms/step)
```

It starts at ln 12, and within ~200 steps the model reaches the bigram ceiling (1.948), as in step 2.

## Why we go back to tfjs

A step takes ~35 ms for 64 positions and 412 parameters. The tfjs bigram processed
2048 positions and 25,921 parameters in ~45 ms, which is about a thousand times more work
per unit of time. The difference is that tfjs works not with scalars but with **tensors**:
a single `matMul` operation replaces thousands of our `mul` and `add` nodes, and it is computed by
optimized WASM code with SIMD. The backward math is the same, only the rules
are written for whole matrices (for example, for `C = A·B`: `∂L/∂A = ∂L/∂C · Bᵀ`).

## Code

```
src/domain/autograd/Value.ts       scalar with a graph: operations, local derivatives, backward
src/domain/autograd/functional.ts  sum, crossEntropy
src/domain/autograd/nn.ts          Neuron, Layer, MLP
src/domain/model/ScalarMlpModel.ts LanguageModel on our autograd + SGD trainer
src/cli/autograd-demo.ts           gradient comparison and training
```

The tests check each operation against the numerical derivative, gradient accumulation,
a graph of depth 100,000, the `softmax − onehot` formula, and agreement with tfjs.

## Running

```bash
npm run autograd-demo   # ~30 seconds
```
