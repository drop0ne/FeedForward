"""Bounded feed-forward networks. Layers are (weights, bias, activation)."""
import math

MAX_DEPTH = 16
MAX_ELEMENTS = 65536
MAX_PRODUCTS = 4194304


def _length(x):
    if not isinstance(x, (list, tuple)):
        raise TypeError("Expected a list or tuple")
    return len(x)


def _number(value):
    if type(value) not in (int, float):
        raise TypeError("Expected an integer or float")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Expected a finite value")
    return value


def _matrix(x):
    rows = _length(x)
    if not 0 < rows <= MAX_ELEMENTS:
        raise ValueError("Invalid row count")
    cols = _length(x[0])
    if not cols or rows * cols > MAX_ELEMENTS or any(_length(r) != cols for r in x):
        raise ValueError("Invalid matrix shape")
    return tuple(tuple(map(_number, r)) for r in x)


def _prepare(x, layers):
    if not 0 < _length(layers) <= MAX_DEPTH:
        raise ValueError("Invalid network depth")
    x = _matrix(x)
    width = len(x[0])
    budget = MAX_PRODUCTS
    net = []
    for layer in layers:
        if _length(layer) != 3:
            raise ValueError("Expected weights, bias and activation")
        w, b, act = layer
        if type(act) is not str or act not in ("linear", "relu", "tanh"):
            raise ValueError("Unknown activation")
        w = _matrix(w)
        n = len(w[0])
        if len(w) != width or _length(b) != n or len(x) * n > MAX_ELEMENTS:
            raise ValueError("Incompatible dimensions")
        budget -= len(x) * width * n
        if budget < 0:
            raise ValueError("Product budget exceeded")
        net.append((w, tuple(map(_number, b)), act))
        width = n
    return x, net


def _checked(x):
    if not math.isfinite(x):
        raise OverflowError("Nonfinite computation")
    return x


def _apply(x, w, b, act):
    out = []
    for row in x:
        z = list(b)
        for xi, wi in zip(row, w):
            for j, wij in enumerate(wi):
                z[j] += xi * wij
        for j, value in enumerate(z):
            _checked(value)
            if act == "relu":
                z[j] = max(0.0, value)
            elif act == "tanh":
                z[j] = math.tanh(value)
        out.append(tuple(z))
    return tuple(out)


def forward(x, layers):
    """Map a batch of rows through consecutive affine and activation steps."""
    y, net = _prepare(x, layers)
    for layer in net:
        y = _apply(y, *layer)
    return y


def _freeze(rows):
    return tuple(tuple(map(_checked, row)) for row in rows)


def backward(x, layers, dy):
    """Return dx and per-layer (dweights, dbias) in forward order, summed over rows."""
    x, net = _prepare(x, layers)
    g = _matrix(dy)
    if len(g) != len(x) or len(g[0]) != len(net[-1][1]):
        raise ValueError("Invalid upstream gradient shape")
    cache = [x]
    for layer in net:
        cache.append(_apply(cache[-1], *layer))
    grads = []
    for w, b, act in reversed(net):
        output = cache.pop()
        dw = [[0.0] * len(b) for _ in w]
        db = [0.0] * len(b)
        dx = [[0.0] * len(w) for _ in x]
        for prev, y, grad, dr in zip(cache[-1], output, g, dx):
            for j, dz in enumerate(grad):
                if act == "tanh":
                    dz *= 1.0 - y[j] * y[j]
                elif act == "relu" and y[j] <= 0:
                    dz = 0.0
                db[j] += dz
                for i, wi in enumerate(w):
                    dw[i][j] += prev[i] * dz
                    dr[i] += wi[j] * dz
        g = _freeze(dx)
        grads.append((_freeze(dw), tuple(map(_checked, db))))
    return g, tuple(reversed(grads))
