"""Compare forward and reverse results with two standalone native executables."""
import math
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from feedforward import forward, backward


def require(condition, context):
    if not condition:
        raise AssertionError(context)


def fixture(p, s):
    x = [p[:3], p[3:6]]
    layers = [
        ([p[6:8], p[8:10], p[10:12]], p[12:14], "tanh"),
        ([p[14:16], p[16:18]], p[18:20], "tanh" if s < 32 else "relu"),
        ([p[20:21], p[21:22]], p[22:23], "linear"),
    ]
    return x, layers


def flat(matrix):
    return [v for row in matrix for v in row]


def fixtures():
    dy = [[0.5], [-0.75]]
    for s in range(512):
        p = [((s*s*11 + 13*(s+5)*(i+1) + 17*i + 3*i*i + 37) % 1009 - 504) / 640.0
             for i in range(23)]
        x, net = fixture(p, s)
        y = forward(x, net)
        dx, grads = backward(x, net, dy)
        g = flat(dx)
        for dw, db in grads:
            g.extend(flat(dw))
            g.extend(db)
        require(len(g) == 23, "gradient size")
        if s < 32:
            def loss():
                f = forward(*fixture(p, s))
                return sum(a[0]*b[0] for a, b in zip(f, dy))

            for j, v in enumerate(p):
                h = 1e-6
                p[j] = v+h
                hi = loss()
                p[j] = v-h
                lo = loss()
                p[j] = v
                require(abs((hi-lo)/(2*h) - g[j]) < 2e-8, ("gradient", s, j))
        yield flat(y) + g


def reject(fun, *args, error=ValueError):
    try:
        fun(*args)
    except error:
        return
    raise AssertionError("Missing rejection: " + fun.__name__)


def edge_cases():
    x = [[1]]
    unit = [([[1]], [1], "linear")]
    reject(forward, x, [])
    reject(forward, x, unit * 17)
    reject(forward, x, [([[1]], [1], "sigmoid")])
    reject(forward, x, [([[1]], [], "tanh")])
    reject(forward, x, [([[1]], [1])])
    reject(forward, x, [([[1]], [math.inf], "relu")])
    reject(forward, x, [([[True]], [1], "relu")], error=TypeError)
    reject(forward, [[None]], unit, error=TypeError)
    for bad in ([], [[]], [[1], [1, 2]], [[math.nan]], [[1, 2]], [[1]*65537]):
        reject(forward, bad, unit)
        reject(backward, x, unit, bad)
    reject(forward, [[1]]*257, [([[1]*256], [0]*256, "linear")])
    saturated = [([[1]], [1e9], "tanh")]
    require(forward(x, saturated) == ((1.,),), "saturation")
    require(backward(x, saturated, x)[0] == ((0.,),), "saturated gradient")
    big = [[sys.float_info.max]]
    reject(forward, big, [([[2]], [0], "tanh")], error=OverflowError)
    reject(backward, big, [([[0]], [0], "linear")], big, error=OverflowError)
    require(forward(x, unit*16) == ((17.,),), "maximum depth")
    rectifier = [([[1]], [-1], "relu")]
    rows = [[-1], [1], [3]]
    require(forward(rows, rectifier) == ((0.,), (0.,), (2.,)), "relu output")
    dx, grads = backward(rows, rectifier, [[1], [2], [3]])
    require(dx == ((0.,), (0.,), (3.,)), "relu gradient at zero")
    require(grads[0] == (((9.,),), (3.,)), "relu weights and bias")
    # Several outputs from a shared input, with a nonuniform upstream gradient.
    two = [([[2, 3]], [1, -2], "linear")]
    require(forward([[4]], two) == ((9., 10.),), "two outputs")
    dx, grads = backward([[4]], two, [[5, -1]])
    require(dx == ((7.,),) and grads[0] == (((20., -4.),), (5., -1.)), "two gradients")


def limits():
    x = ((1.,)*256,)*64
    w = [[float(i == j) for j in range(256)] for i in range(256)]
    layer = [(w, [0.]*256, "linear")]
    reject(forward, x, layer*2)
    require(forward(x, layer) == x, "maximum product budget")
    dx, grads = backward(x, layer, x)
    require(dx == x, "identity gradient")
    require(grads[0] == (((64.,)*256,)*256, (64.,)*256), "batch sums")


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Run make test or pass paths to the C and C++ test programs")
    edge_cases()
    limits()
    expected = list(fixtures())
    for path in sys.argv[1:]:
        lines = subprocess.check_output([path], text=True, timeout=120).splitlines()
        require(len(lines) == len(expected), "fixture count")
        for i, (line, values) in enumerate(zip(lines, expected)):
            actual = [float(v) for v in line.split()]
            require(len(actual) == len(values), ("result size", i))
            for j, (a, b) in enumerate(zip(actual, values)):
                require(math.isclose(a, b, rel_tol=2e-12, abs_tol=2e-12), (path, i, j, a, b))
        print(path, "PASS: 12,800 values agree with Python")
    print("C11, C++17, Python PASS: 512 networks, 736 central differences and a "
          "4,194,304-product identity layer per language, plus error paths")


if __name__ == "__main__":
    main()
