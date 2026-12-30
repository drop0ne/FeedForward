#ifndef FEEDFORWARD_HPP
#define FEEDFORWARD_HPP
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace feedforward {
static_assert(sizeof(std::size_t) >= 4, "32-bit or wider size_t required");
inline constexpr std::size_t max_depth = 16, max_elements = 65536, max_products = 4194304;
enum class Activation { linear, tanh, relu };
struct Matrix {
    std::size_t rows, cols;
    std::vector<double> data;
};
struct Layer {
    Matrix weights;
    std::vector<double> bias;
    Activation activation;
};
struct Gradient {
    Matrix weights;
    std::vector<double> bias;
};
struct Backward {
    Matrix dx;
    std::vector<Gradient> grads;
};

namespace detail {
using std::size_t;
inline void require(bool valid) {
    if (!valid) throw std::invalid_argument("Invalid shape, value or network limit");
}
inline bool finite_values(const std::vector<double>& v) {
    for (double val : v) if (!std::isfinite(val)) return false;
    return true;
}
inline void check(const Matrix& x) {
    require(x.rows && x.cols && x.rows <= max_elements / x.cols &&
            x.data.size() == x.rows * x.cols && finite_values(x.data));
}
inline void validate(const Matrix& x, const std::vector<Layer>& layers, const Matrix* dy) {
    check(x);
    require(!layers.empty() && layers.size() <= max_depth);
    size_t width = x.cols, budget = max_products;
    for (const auto& a : layers) {
        const auto& w = a.weights;
        check(w);
        require(w.rows == width && w.cols == a.bias.size() && finite_values(a.bias) &&
                x.rows <= max_elements / w.cols && w.data.size() <= budget / x.rows);
        require(a.activation == Activation::linear || a.activation == Activation::relu ||
                a.activation == Activation::tanh);
        budget -= x.rows * w.data.size();
        width = w.cols;
    }
    if (dy) {
        check(*dy);
        require(dy->rows == x.rows && dy->cols == width);
    }
}
inline Matrix zeros(size_t r, size_t c) { return {r,c,std::vector<double>(r*c)}; }

inline Matrix apply(const Matrix& x, const Layer& a) {
    const size_t m = x.cols, n = a.weights.cols;
    Matrix y = zeros(x.rows, n);
    for (size_t r = 0; r < x.rows; ++r) {
        for (size_t j = 0; j < n; ++j) {
            double z = a.bias[j];
            for (size_t i = 0; i < m; ++i) z += x.data[r*m+i] * a.weights.data[i*n+j];
            if (!std::isfinite(z)) throw std::overflow_error("Nonfinite affine result");
            if (a.activation == Activation::tanh) z = std::tanh(z);
            if (a.activation == Activation::relu && z <= 0) z = 0;
            y.data[r*n+j] = z;
        }
    }
    return y;
}
} // namespace detail

inline Matrix forward(const Matrix& x, const std::vector<Layer>& layers) {
    detail::validate(x, layers, nullptr);
    Matrix y = x;
    for (const auto& a : layers) y = detail::apply(y, a);
    return y;
}

inline Backward backward(const Matrix& x, const std::vector<Layer>& layers, const Matrix& dy) {
    using std::size_t;
    detail::validate(x, layers, &dy);
    std::vector<Matrix> cache{x};
    for (const auto& a : layers) cache.push_back(detail::apply(cache.back(), a));
    Backward out{dy, std::vector<Gradient>(layers.size())};
    for (size_t l = layers.size(); l-- > 0;) {
        const auto& a = layers[l];
        const auto& w = a.weights;
        const auto& prev = cache[l].data;
        const auto& y = cache[l+1].data;
        const size_t m = w.rows, n = w.cols;
        auto& grad = out.grads[l];
        grad.weights = detail::zeros(m, n);
        grad.bias.resize(n);
        Matrix dx = detail::zeros(x.rows, m);
        for (size_t r = 0; r < x.rows; ++r) {
            for (size_t j = 0; j < n; ++j) {
                const size_t k = r*n+j;
                double dz = out.dx.data[k];
                if (a.activation == Activation::tanh) dz *= 1 - y[k]*y[k];
                if (a.activation == Activation::relu && y[k] <= 0) dz = 0;
                grad.bias[j] += dz;
                for (size_t i = 0; i < m; ++i) {
                    grad.weights.data[i*n+j] += prev[r*m+i] * dz;
                    dx.data[r*m+i] += w.data[i*n+j] * dz;
                }
            }
        }
        if (!detail::finite_values(dx.data) || !detail::finite_values(grad.bias) ||
            !detail::finite_values(grad.weights.data))
            throw std::overflow_error("Nonfinite gradient");
        out.dx = std::move(dx);
    }
    return out;
}
} // namespace feedforward
#endif
