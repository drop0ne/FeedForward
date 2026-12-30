#ifndef FEEDFORWARD_H
#define FEEDFORWARD_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

#define FF_MAX_DEPTH 16u
#define FF_MAX_ELEMENTS 65536u
#define FF_MAX_PRODUCTS 4194304u

typedef enum { FF_OK, FF_INVALID, FF_RANGE, FF_ALLOC } ff_status;
typedef enum { FF_LINEAR, FF_TANH, FF_RELU } ff_activation;

/* Row-major storage. Count must equal rows * cols. Bias is a 1 x output matrix. */
typedef struct { size_t rows, cols, count; double *data; } ff_matrix;
typedef struct { ff_matrix weights, bias; ff_activation activation; } ff_layer;
typedef struct { ff_matrix weights, bias; } ff_grad;

/* Use separate output buffers. On failure, no output data is changed.
   Input x is [batch, input]. Each weights matrix is [input, output]. */
ff_status ff_forward(ff_matrix x, const ff_layer *layers, size_t depth, ff_matrix y);
/* Gradients are summed over the batch, in forward layer order. */
ff_status ff_backward(ff_matrix x, const ff_layer *layers, size_t depth, ff_matrix dy,
                      ff_matrix dx, ff_grad *grads, size_t grad_count);

#ifdef __cplusplus
}
#endif
#endif
