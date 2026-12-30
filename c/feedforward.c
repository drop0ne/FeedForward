#include "feedforward.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(SIZE_MAX >= 0xffffffffu, "32-bit or wider size_t required");

static int valid(ff_matrix m, size_t rows, size_t cols, int read_input) {
    if (!m.data || !rows || !cols || rows > FF_MAX_ELEMENTS / cols ||
        m.rows != rows || m.cols != cols || m.count != rows * cols) return 0;
    if (read_input)
        for (size_t i = 0; i < m.count; ++i)
            if (!isfinite(m.data[i])) return 0;
    return 1;
}

static double activate(double z, ff_activation act) {
    if (act == FF_TANH) return tanh(z);
    if (act == FF_RELU && z <= 0) return 0;
    return z;
}

static double slope(double y, ff_activation act) {
    if (act == FF_TANH) return 1.0 - y * y;
    if (act == FF_RELU && y <= 0) return 0;
    return 1;
}

static ff_status run(ff_matrix x, const ff_layer *layers, size_t depth, ff_matrix end,
                     ff_matrix dx, ff_grad *grads) {
    const int back = grads != NULL;
    if (!layers || !depth || depth > FF_MAX_DEPTH || !valid(x, x.rows, x.cols, 1) ||
        (back && !valid(dx, x.rows, x.cols, 0))) return FF_INVALID;
    const size_t batch = x.rows;
    size_t width = x.cols, budget = FF_MAX_PRODUCTS, space = back ? x.count : 0;
    for (size_t l = 0; l < depth; ++l) {
        const ff_layer a = layers[l];
        const size_t n = a.weights.cols;
        if (!n || batch > FF_MAX_ELEMENTS / n ||
            !valid(a.weights, width, n, 1) || !valid(a.bias, 1, n, 1) ||
            a.weights.count > budget / batch ||
            (a.activation != FF_TANH && a.activation != FF_LINEAR && a.activation != FF_RELU))
            return FF_INVALID;
        if (back && (!valid(grads[l].weights, width, n, 0) ||
                     !valid(grads[l].bias, 1, n, 0))) return FF_INVALID;
        budget -= batch * a.weights.count;
        space += batch * n;
        if (back) space += batch * n + a.weights.count + n;
        width = n;
    }
    if (!valid(end, batch, width, back)) return FF_INVALID;
    if (space > SIZE_MAX / sizeof(double)) return FF_ALLOC;

    /* One scratch allocation. Stage all results until the last range check. */
    double *work = calloc(space, sizeof(double));
    if (!work) return FF_ALLOC;
    double *y[FF_MAX_DEPTH + 1], *g[FF_MAX_DEPTH + 1];
    double *dw[FF_MAX_DEPTH], *db[FF_MAX_DEPTH];
    double *cursor = work;
    y[0] = x.data;
    if (back) { g[0] = cursor; cursor += x.count; }
    for (size_t l = 0; l < depth; ++l) {
        const ff_layer a = layers[l];
        const size_t m = a.weights.rows, n = a.weights.cols;
        y[l+1] = cursor; cursor += batch * n;
        if (back) {
            g[l+1] = cursor; cursor += batch * n;
            dw[l] = cursor; cursor += m * n;
            db[l] = cursor; cursor += n;
        }
        for (size_t r = 0; r < batch; ++r) {
            for (size_t j = 0; j < n; ++j) {
                double z = a.bias.data[j];
                for (size_t i = 0; i < m; ++i)
                    z += y[l][r*m+i] * a.weights.data[i*n+j];
                if (!isfinite(z)) goto range_error;
                y[l+1][r*n+j] = activate(z, a.activation);
            }
        }
    }
    if (!back) {
        memcpy(end.data, y[depth], end.count * sizeof(double));
        free(work);
        return FF_OK;
    }

    memcpy(g[depth], end.data, end.count * sizeof(double));
    for (size_t l = depth; l-- > 0;) {
        const ff_layer a = layers[l];
        const size_t m = a.weights.rows, n = a.weights.cols;
        for (size_t r = 0; r < batch; ++r) {
            for (size_t j = 0; j < n; ++j) {
                double dz = g[l+1][r*n+j] * slope(y[l+1][r*n+j], a.activation);
                db[l][j] += dz;
                for (size_t i = 0; i < m; ++i) {
                    dw[l][i*n+j] += y[l][r*m+i] * dz;
                    g[l][r*m+i] += a.weights.data[i*n+j] * dz;
                }
            }
        }
    }
    for (size_t i = 0; i < space; ++i)
        if (!isfinite(work[i])) goto range_error;
    memcpy(dx.data, g[0], x.count * sizeof(double));
    for (size_t l = 0; l < depth; ++l) {
        memcpy(grads[l].weights.data, dw[l], layers[l].weights.count * sizeof(double));
        memcpy(grads[l].bias.data, db[l], layers[l].bias.count * sizeof(double));
    }
    free(work);
    return FF_OK;

range_error:
    free(work);
    return FF_RANGE;
}

ff_status ff_forward(ff_matrix x, const ff_layer *layers, size_t depth, ff_matrix y) {
    return run(x, layers, depth, y, (ff_matrix){0}, NULL);
}

ff_status ff_backward(ff_matrix x, const ff_layer *layers, size_t depth, ff_matrix dy,
                      ff_matrix dx, ff_grad *grads, size_t grad_count) {
    if (!grads || grad_count != depth) return FF_INVALID;
    return run(x, layers, depth, dy, dx, grads);
}
