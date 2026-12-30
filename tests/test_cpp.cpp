#include "feedforward.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>

using namespace feedforward;
using std::size_t;
using std::vector;

#define CHECK(cond) do { if (!(cond)) throw std::runtime_error(#cond); } while (0)
template<class Error = std::invalid_argument, class F>
void reject(F f) {
    try { f(); } catch (const Error&) { return; }
    throw std::runtime_error("Expected an error");
}

static void fixtures() {
    const Matrix dy{2,1,{0.5,-0.75}};
    std::cout << std::setprecision(17);
    for (int s = 0; s < 512; ++s) {
        int i = 0;
        auto take = [&i,s](size_t count) {
            vector<double> values(count);
            for (auto& v : values) {
                v = ((s*s*11 + 13*(s+5)*(i+1) + 17*i + 3*i*i + 37) % 1009 - 504) / 640.0;
                ++i;
            }
            return values;
        };
        Matrix x{2,3,take(6)};
        vector<Layer> net{
            {{3,2,take(6)},take(2),Activation::tanh},
            {{2,2,take(4)},take(2),s < 32 ? Activation::tanh : Activation::relu},
            {{2,1,take(2)},take(1),Activation::linear}
        };
        auto y = forward(x, net);
        auto out = backward(x, net, dy);
        std::cout << y.data[0] << ' ' << y.data[1];
        auto compare = [&](vector<double>& params, const vector<double>& grads) {
            CHECK(params.size() == grads.size());
            for (size_t j = 0; j < params.size(); ++j) {
                std::cout << ' ' << grads[j];
                if (s >= 32) continue;
                auto loss = [&]() {
                    auto f = forward(x, net);
                    return f.data[0]*dy.data[0] + f.data[1]*dy.data[1];
                };
                const double v = params[j], h = 1e-6;
                params[j] = v+h;
                double hi = loss();
                params[j] = v-h;
                double lo = loss();
                params[j] = v;
                CHECK(std::abs((hi-lo)/(2*h) - grads[j]) < 2e-8);
            }
        };
        compare(x.data, out.dx.data);
        for (size_t l = 0; l < net.size(); ++l) {
            compare(net[l].weights.data, out.grads.at(l).weights.data);
            compare(net[l].bias, out.grads.at(l).bias);
        }
        std::cout << '\n';
    }
}

static void limits() {
    Matrix x{64,256,vector<double>(16384,1)};
    Layer identity{{256,256,vector<double>(65536)},vector<double>(256),Activation::linear};
    for (size_t i = 0; i < 256; ++i) identity.weights.data[i*257] = 1;
    auto out = backward(x,{identity},x);
    CHECK(forward(x,{identity}).data == x.data && out.dx.data == x.data);
    CHECK(out.grads.at(0).weights.data == vector<double>(65536,64));
    CHECK(out.grads.at(0).bias == vector<double>(256,64));
    reject([&] { forward(x,{identity,identity}); });
    Layer expand{{1,256,vector<double>(256)},vector<double>(256),Activation::linear};
    reject([&] { forward({257,1,vector<double>(257)},{expand}); });
}

static void edge_cases() {
    Matrix x{1,1,{1}};
    Layer a{{1,1,{1}},{1},Activation::linear};
    reject([&] { forward(x,{}); });
    reject([&] { forward(x,vector<Layer>(17,a)); });
    reject([&] { forward({std::numeric_limits<size_t>::max(),2,{1}},{a}); });
    reject([&] { forward({1,1,{}},{a}); });
    reject([&] { backward(x,{a},{1,2,{1,2}}); });
    reject([&] { forward({1,2,{1,2}},{a}); });
    reject([&] { forward(x,{{a.weights,{},Activation::tanh}}); });
    reject([&] { forward(x,{{a.weights,{1},static_cast<Activation>(99)}}); });
    reject([&] { forward({1,1,{NAN}},{a}); });
    Matrix big{1,1,{std::numeric_limits<double>::max()}};
    reject<std::overflow_error>([&] { forward(big,{{{1,1,{2}},{0},Activation::tanh}}); });
    reject<std::overflow_error>([&] { backward(big,{{{1,1,{0}},{0},Activation::linear}},big); });
    CHECK(forward(x,vector<Layer>(16,a)).data.at(0) == 17);
    a.activation = Activation::tanh;
    a.bias[0] = 1e9;
    CHECK(forward(x,{a}).data.at(0) == 1);
    CHECK(backward(x,{a},x).dx.data.at(0) == 0);
    a.activation = Activation::relu;
    a.bias[0] = -1;
    CHECK(forward(x,{a}).data.at(0) == 0);
    auto out = backward(x,{a},x);
    CHECK(out.dx.data.at(0) == 0 && out.grads.at(0).weights.data.at(0) == 0 &&
          out.grads.at(0).bias.at(0) == 0);
}

int main() {
    edge_cases();
    limits();
    fixtures();
}
