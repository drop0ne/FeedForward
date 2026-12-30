#include "feedforward.h"
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(cond) do { if (!(cond)) { \
    fprintf(stderr, "C failure line %d: %s\n", __LINE__, #cond); exit(1); \
} } while (0)

static ff_matrix mat(size_t r, size_t c, double *p) {
    return (ff_matrix){r,c,r*c,p};
}

static void fixtures(void) {
    double p[23], g[23], out[2], dy[] = {0.5,-0.75};
    ff_matrix x = mat(2,3,p), y = mat(2,1,out);
    ff_layer net[] = {
        {mat(3,2,p+6),  mat(1,2,p+12), FF_TANH},
        {mat(2,2,p+14), mat(1,2,p+18), FF_TANH},
        {mat(2,1,p+20), mat(1,1,p+22), FF_LINEAR}
    };
    ff_grad grads[] = {
        {mat(3,2,g+6),  mat(1,2,g+12)},
        {mat(2,2,g+14), mat(1,2,g+18)},
        {mat(2,1,g+20), mat(1,1,g+22)}
    };
    for (int s = 0; s < 512; ++s) {
        for (int i = 0; i < 23; ++i)
            p[i] = ((s*s*11 + 13*(s+5)*(i+1) + 17*i + 3*i*i + 37) % 1009 - 504) / 640.0;
        if (s == 32) net[1].activation = FF_RELU;
        CHECK(ff_forward(x, net, 3, y) == FF_OK);
        CHECK(ff_backward(x, net, 3, mat(2,1,dy), mat(2,3,g), grads, 3) == FF_OK);
        printf("%.17g %.17g", out[0], out[1]);
        for (int i = 0; i < 23; ++i) printf(" %.17g", g[i]);
        putchar('\n');
        if (s >= 32) continue;
        for (int i = 0; i < 23; ++i) {
            double v = p[i], h = 1e-6;
            p[i] = v + h;
            CHECK(ff_forward(x, net, 3, y) == FF_OK);
            double hi = out[0]*dy[0] + out[1]*dy[1];
            p[i] = v - h;
            CHECK(ff_forward(x, net, 3, y) == FF_OK);
            double lo = out[0]*dy[0] + out[1]*dy[1];
            p[i] = v;
            CHECK(fabs((hi-lo)/(2*h) - g[i]) < 2e-8);
        }
    }
}

static void limits(void) {
    static double w[65536], b[256], x[16384], out[16384];
    static double dw[65536], db[256], dx[16384];
    for (size_t i = 0; i < 256; ++i) w[257*i] = 1;
    for (size_t i = 0; i < 16384; ++i) x[i] = 1;
    ff_matrix in = mat(64,256,x), y = mat(64,256,out);
    ff_layer net[] = {{mat(256,256,w),mat(1,256,b),FF_LINEAR},
                      {mat(256,256,w),mat(1,256,b),FF_LINEAR}};
    ff_grad grad = {mat(256,256,dw),mat(1,256,db)};
    CHECK(ff_forward(in, net, 1, y) == FF_OK);
    CHECK(ff_backward(in, net, 1, y, mat(64,256,dx), &grad, 1) == FF_OK);
    for (size_t i = 0; i < 16384; ++i) CHECK(out[i] == 1 && dx[i] == 1);
    for (size_t i = 0; i < 65536; ++i) CHECK(dw[i] == 64);
    for (size_t i = 0; i < 256; ++i) CHECK(db[i] == 64);
    CHECK(ff_forward(in, net, 2, y) == FF_INVALID);
    ff_layer expand = {mat(1,256,w),mat(1,256,b),FF_LINEAR};
    CHECK(ff_forward(mat(257,1,x), &expand, 1, y) == FF_INVALID);
}

static void edge_cases(void) {
    double v = 1, w = 1, b = 0, result = -2, dx = -3, dw = -4, db = -5;
    ff_matrix x = mat(1,1,&v), y = mat(1,1,&result), grad = mat(1,1,&dx);
    ff_layer a[16];
    for (int i = 0; i < 16; ++i)
        a[i] = (ff_layer){mat(1,1,&w),mat(1,1,&b),FF_LINEAR};
    ff_grad g = {mat(1,1,&dw),mat(1,1,&db)};
    CHECK(ff_forward(x, NULL, 1, y) == FF_INVALID);
    CHECK(ff_forward(x, a, 0, y) == FF_INVALID);
    CHECK(ff_forward(x, a, 17, y) == FF_INVALID);
    CHECK(ff_forward(mat(1,1,NULL), a, 1, y) == FF_INVALID);
    CHECK(ff_forward((ff_matrix){SIZE_MAX,2,1,&v}, a, 1, y) == FF_INVALID);
    CHECK(ff_forward((ff_matrix){1,1,0,&v}, a, 1, y) == FF_INVALID);
    CHECK(ff_forward(x, a, 1, mat(1,2,&result)) == FF_INVALID);
    a[0].activation = (ff_activation)99;
    CHECK(ff_forward(x, a, 1, y) == FF_INVALID);
    a[0].activation = FF_LINEAR;
    CHECK(ff_backward(x, a, 1, x, grad, &g, 0) == FF_INVALID);
    g.weights.count = 0;
    CHECK(ff_backward(x, a, 1, x, grad, &g, 1) == FF_INVALID);
    g.weights.count = 1;
    w = NAN;
    CHECK(ff_forward(x, a, 1, y) == FF_INVALID);
    w = 2;
    v = DBL_MAX;
    CHECK(ff_forward(x, a, 1, y) == FF_RANGE && result == -2);
    w = 0;
    CHECK(ff_backward(x, a, 1, x, grad, &g, 1) == FF_RANGE);
    CHECK(dx == -3 && dw == -4 && db == -5);
    v = w = 1;
    a[0].activation = FF_TANH;
    b = 1e9;
    CHECK(ff_forward(x, a, 1, y) == FF_OK && result == 1);
    CHECK(ff_backward(x, a, 1, x, grad, &g, 1) == FF_OK);
    CHECK(dx == 0 && dw == 0 && db == 0);
    a[0].activation = FF_LINEAR;
    b = 1;
    CHECK(ff_forward(x, a, 16, y) == FF_OK && result == 17);
    a[0].activation = FF_RELU;
    b = -1;
    CHECK(ff_forward(x, a, 1, y) == FF_OK && result == 0);
    CHECK(ff_backward(x, a, 1, x, grad, &g, 1) == FF_OK);
    CHECK(dx == 0 && dw == 0 && db == 0);
}

int main(void) {
    edge_cases();
    limits();
    fixtures();
    return 0;
}
