# FeedForward 0.1.0

**Copyright © 2026 Jacob Dougherty. All rights reserved.**

This code is public for researchers and testers. For licensing and permissions,
contact [drop0ne@outlook.com](mailto:drop0ne@outlook.com). I’m open to fair,
good-faith proposals. [Read the full notice](LICENSE).

FeedForward composes dense layers with linear, tanh and ReLU activations. It
computes both a batch of outputs and gradients for the inputs, weights and
biases. Use any of the three implementations independently. They need only
their own language standard library and CPU.

## Model

Each row of `x` is one example. For a layer mapping width `m` to width `n`,
supply a weight matrix of shape `[m, n]` and a bias vector of length `n`.
The next layer takes the previous layer's output as its input.

```text
z[r, j] = bias[j] + sum_i x[r, i] * weights[i, j]
y[r, j] = activation(z[r, j])
```

The upstream gradient `dy` has the same shape as the network output.
Backward recomputes the forward pass and returns `dx`, plus weight and bias
gradients in the original layer order. Parameter gradients sum over the batch.
Scale `dy` by the reciprocal batch size for a mean loss. ReLU has derivative
zero at zero. Tanh uses the derivative `1 − y²`.

## Python 3.9+

Add the `python` directory to the module search path. Each layer is a tuple of
weights, bias and one of `"linear"`, `"relu"` or `"tanh"`. Supply lists or tuples
of finite floats or integers. Outputs are tuples, with matrices stored as
tuples of rows.

```python
from feedforward import forward, backward

layers = [
    ([[2, -1]], [0, 1], "relu"),
    ([[1], [3]], [-1], "linear"),
]
x = [[2], [-1]]
y = forward(x, layers)
dx, grads = backward(x, layers, [[1], [1]])
dw, db = grads[0]
assert y == ((3.0,), (5.0,))
assert dx == ((2.0,), (-3.0,))
assert dw == ((2.0, -3.0),) and db == (1.0, 3.0)
```

Wrong value types, including booleans, raise `TypeError`. Invalid dimensions,
nonfinite input floats and invalid layers raise `ValueError`. Conversion of
an integer outside the floating point range or nonfinite arithmetic raises
`OverflowError`.

## C11

Compile from the project root with
`cc -std=c11 -Ic example.c c/feedforward.c -lm`. This example computes the
same two inputs as the Python example.

```c
#include "feedforward.h"
#include <stdio.h>

int main(void) {
    double xv[] = {2,-1}, w0[] = {2,-1}, b0[] = {0,1}, w1[] = {1,3}, b1[] = {-1};
    double yv[2], dv[] = {1,1}, dxv[2], dw0[2], db0[2], dw1[2], db1[1];
    ff_matrix x = {2,1,2,xv}, y = {2,1,2,yv}, dy = {2,1,2,dv}, dx = {2,1,2,dxv};
    ff_layer layers[] = {
        {{1,2,2,w0}, {1,2,2,b0}, FF_RELU},
        {{2,1,2,w1}, {1,1,1,b1}, FF_LINEAR}
    };
    ff_grad grads[] = {
        {{1,2,2,dw0}, {1,2,2,db0}},
        {{2,1,2,dw1}, {1,1,1,db1}}
    };
    if (ff_forward(x, layers, 2, y) != FF_OK) return 1;
    if (ff_backward(x, layers, 2, dy, dx, grads, 2) != FF_OK) return 2;
    printf("outputs %g %g, input gradients %g %g\n", yv[0], yv[1], dxv[0], dxv[1]);
    return 0;
}
```

`ff_matrix` fields are rows, columns, count and a contiguous row-major buffer.
Represent biases as single-row matrices. The count must equal rows times
columns. Provide one gradient descriptor per layer and distinct writable
output buffers that overlap neither one another nor input storage. Actual
array lengths and pointer validity remain the caller's responsibility. The
library reads inputs without modifying them and commits outputs only on
success. Status codes are `FF_OK`, `FF_INVALID` for invalid data, shapes or
network limits, `FF_RANGE` for nonfinite arithmetic and `FF_ALLOC` for scratch
allocation failure. Supported activations are `FF_RELU`, `FF_LINEAR` and `FF_TANH`.

## C++17

Use `c++ -std=c++17 -Icpp example.cpp` for the header-only implementation.
`Matrix` holds rows, columns and a flat row-major vector. Each bias is a
one-dimensional vector. Use `Activation::tanh` for a tanh layer.

```cpp
#include "feedforward.hpp"
#include <iostream>

int main() {
    using namespace feedforward;
    Matrix x{2,1,{2,-1}}, dy{2,1,{1,1}};
    std::vector<Layer> layers{
        {{1,2,{2,-1}}, {0,1}, Activation::relu},
        {{2,1,{1,3}}, {-1}, Activation::linear}
    };
    auto y = forward(x, layers);
    auto [dx, grads] = backward(x, layers, dy);
    std::cout << y.data[0] << ' ' << y.data[1] << ' '
              << dx.data[0] << ' ' << dx.data[1] << '\n';
}
```

Invalid data, shapes and limits raise `std::invalid_argument`. Nonfinite
arithmetic raises `std::overflow_error`. Allocation failures propagate.

## Bounds and checks

- Use 1 to 16 layers and positive dimensions. Each input, weight, bias,
  activation or gradient matrix can hold up to 65,536 elements.
- The sum of `batch × input width × output width` across layers is capped at
  4,194,304 for the forward pass. Backward performs that pass and two more
  products of the same size per layer.
- Use IEEE 754 double precision with ordinary nontrapping semantics and at
  least 32-bit native size counters. Avoid fast-math compiler options.
  Affine sums use ordinary accumulation in input order. Very large values can
  overflow and large opposing terms can lose precision.
- The caller supplies parameters, loss gradients and any updates. Layers form
  a sequential network with no persistent training state.

Run `make check` for C11, C++17 and Python tests or `make test` to repeat the
native checks under AddressSanitizer and UndefinedBehaviorSanitizer with leak
detection disabled. This test configuration targets Linux with GCC, G++,
GNU Make and Python 3.9+. No network access is needed.

The suite compares 512 deterministic networks across the three languages.
Each native implementation is compared with 12,800 Python outputs and
gradients at absolute and relative tolerance 2e-12. Each language also checks
736 input and parameter derivatives using central differences with step 1e-6
and absolute tolerance 2e-8. Tests include a 256-wide identity layer on
64 rows, maximum depth, the ReLU kink, invalid dimensions, oversized work
and arithmetic overflow. Run `make clean` to remove the build directory.
