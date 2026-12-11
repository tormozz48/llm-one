/**
 * A scalar that remembers how it was computed, so gradients can flow back
 * through the computation (reverse-mode automatic differentiation).
 *
 * Every operation creates a new Value and records:
 *  - its inputs (`children`),
 *  - a `backwardStep` that, knowing d(loss)/d(this), adds each input's share
 *    to that input's `grad` (the chain rule).
 */
export class Value {
  /** d(loss)/d(this), filled by backward(). */
  grad = 0;
  private backwardStep: () => void = () => {};

  constructor(
    public data: number,
    private readonly children: readonly Value[] = [],
    readonly op = '',
  ) {}

  static of(x: number | Value): Value {
    return x instanceof Value ? x : new Value(x);
  }

  add(other: number | Value): Value {
    const o = Value.of(other);
    const out = new Value(this.data + o.data, [this, o], '+');
    // d(a + b)/da = 1, d(a + b)/db = 1
    out.backwardStep = () => {
      this.grad += out.grad;
      o.grad += out.grad;
    };
    return out;
  }

  mul(other: number | Value): Value {
    const o = Value.of(other);
    const out = new Value(this.data * o.data, [this, o], '*');
    // d(a * b)/da = b, d(a * b)/db = a
    out.backwardStep = () => {
      this.grad += o.data * out.grad;
      o.grad += this.data * out.grad;
    };
    return out;
  }

  pow(exponent: number): Value {
    const out = new Value(this.data ** exponent, [this], `^${exponent}`);
    // d(a^n)/da = n * a^(n-1)
    out.backwardStep = () => {
      this.grad += exponent * this.data ** (exponent - 1) * out.grad;
    };
    return out;
  }

  exp(): Value {
    const out = new Value(Math.exp(this.data), [this], 'exp');
    // d(e^a)/da = e^a
    out.backwardStep = () => {
      this.grad += out.data * out.grad;
    };
    return out;
  }

  log(): Value {
    const out = new Value(Math.log(this.data), [this], 'log');
    // d(ln a)/da = 1 / a
    out.backwardStep = () => {
      this.grad += out.grad / this.data;
    };
    return out;
  }

  tanh(): Value {
    const t = Math.tanh(this.data);
    const out = new Value(t, [this], 'tanh');
    // d(tanh a)/da = 1 - tanh(a)^2
    out.backwardStep = () => {
      this.grad += (1 - t * t) * out.grad;
    };
    return out;
  }

  relu(): Value {
    const out = new Value(Math.max(0, this.data), [this], 'relu');
    out.backwardStep = () => {
      this.grad += (this.data > 0 ? 1 : 0) * out.grad;
    };
    return out;
  }

  neg(): Value {
    return this.mul(-1);
  }

  sub(other: number | Value): Value {
    return this.add(Value.of(other).neg());
  }

  div(other: number | Value): Value {
    return this.mul(Value.of(other).pow(-1));
  }

  /**
   * Computes d(this)/d(v) for every v this value depends on.
   * Nodes are visited in reverse topological order: a node's grad is complete
   * (all its consumers have contributed) before it passes the grad further back.
   */
  backward(): void {
    const order: Value[] = [];
    const visited = new Set<Value>();
    // Iterative DFS: graphs of a real model are too deep for recursion.
    const stack: [Value, boolean][] = [[this, false]];
    while (stack.length > 0) {
      const [node, childrenDone] = stack.pop()!;
      if (childrenDone) {
        order.push(node);
        continue;
      }
      if (visited.has(node)) continue;
      visited.add(node);
      stack.push([node, true]);
      for (const child of node.children) if (!visited.has(child)) stack.push([child, false]);
    }

    this.grad = 1;
    for (let i = order.length - 1; i >= 0; i--) order[i].backwardStep();
  }
}
