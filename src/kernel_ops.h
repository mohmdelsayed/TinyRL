#pragma once
/**
 * @file kernel_ops.h
 * @brief TinyGrad-inspired kernel operation definitions.
 * 
 * ARCHITECTURE:
 * ┌──────────────────────────────────────────────────────────────────────────┐
 * │ kernel_ops.h (THIS FILE) - Pure operation definitions                    │
 * │   • Functors for each primitive operation                                │
 * │   • Zero dependencies, zero implementations                              │
 * │   • Single source of truth for operation semantics                       │
 * ├──────────────────────────────────────────────────────────────────────────┤
 * │ simd.h - Generic implementations + platform dispatch                     │
 * │ neon_kernels.h - ARM64 NEON specializations                              │
 * │ esp32_dsp.h - ESP32-S3 optimized implementations                         │
 * └──────────────────────────────────────────────────────────────────────────┘
 * 
 * DESIGN: Operations are pure functors. Kernels apply them.
 * This mirrors TinyGrad's separation of ops from their scheduling/execution.
 */

#include <cmath>
#include <limits>
#include "dtype.h"

namespace ag {
namespace kops {

// =============================================================================
// BINARY OPS - Two-input elementwise operations
// =============================================================================

struct Add { 
    static constexpr const char* name = "add";
    template<typename T> static T forward(T a, T b) { return a + b; }
    template<typename T> static T grad_a(T, T, T) { return T(1); }
    template<typename T> static T grad_b(T, T, T) { return T(1); }
};

struct Sub { 
    static constexpr const char* name = "sub";
    template<typename T> static T forward(T a, T b) { return a - b; }
    template<typename T> static T grad_a(T, T, T) { return T(1); }
    template<typename T> static T grad_b(T, T, T) { return T(-1); }
};

struct Mul { 
    static constexpr const char* name = "mul";
    template<typename T> static T forward(T a, T b) { return a * b; }
    template<typename T> static T grad_a(T, T b, T) { return b; }
    template<typename T> static T grad_b(T a, T, T) { return a; }
};

struct Div { 
    static constexpr const char* name = "div";
    template<typename T> static T forward(T a, T b) { return a / b; }
    template<typename T> static T grad_a(T, T b, T) { return T(1) / b; }
    template<typename T> static T grad_b(T, T b, T y) { return -y / b; }
};

struct Max { 
    static constexpr const char* name = "max";
    template<typename T> static T forward(T a, T b) { return a > b ? a : b; }
};

struct Min { 
    static constexpr const char* name = "min";
    template<typename T> static T forward(T a, T b) { return a < b ? a : b; }
};

// =============================================================================
// UNARY OPS - Pure single-input operations  
// =============================================================================

struct Neg {
    static constexpr const char* name = "neg";
    template<typename T> static T forward(T x) { return -x; }
    template<typename T> static T backward(T, T) { return T(-1); }
};

struct Abs {
    static constexpr const char* name = "abs";
    template<typename T> static T forward(T x) { return x < 0 ? -x : x; }
    template<typename T> static T backward(T x, T) { return x > 0 ? T(1) : T(-1); }
};

struct Square {
    static constexpr const char* name = "square";
    template<typename T> static T forward(T x) { return x * x; }
    template<typename T> static T backward(T x, T) { return T(2) * x; }
};

struct Sqrt {
    static constexpr const char* name = "sqrt";
    template<typename T> static T forward(T x) { return std::sqrt(x); }
    template<typename T> static T backward(T, T y) { return T(0.5) / y; }
};

struct Exp {
    static constexpr const char* name = "exp";
    template<typename T> static T forward(T x) { return std::exp(x); }
    template<typename T> static T backward(T, T y) { return y; }  // dy/dx = exp(x) = y
};

struct Log {
    static constexpr const char* name = "log";
    template<typename T> static T forward(T x) { return std::log(x); }
    template<typename T> static T backward(T x, T) { return T(1) / x; }
};

struct Pow {
    static constexpr const char* name = "pow";
    template<typename T> static T forward(T x, T e) { return std::pow(x, e); }
    template<typename T> static T backward(T x, T e) { return e * std::pow(x, e - T(1)); }
};

// =============================================================================
// ACTIVATIONS - Forward + Backward in one place
// =============================================================================

struct Relu {
    static constexpr const char* name = "relu";
    template<typename T> static T forward(T x) { return x > 0 ? x : 0; }
    template<typename T> static T backward(T x, T) { return x > 0 ? T(1) : T(0); }
};

struct LeakyRelu {
    static constexpr const char* name = "leaky_relu";
    template<typename T> static T forward(T x, T slope) { return x > 0 ? x : slope * x; }
    template<typename T> static T backward(T x, T, T slope) { return x > 0 ? T(1) : slope; }
};

struct Sigmoid {
    static constexpr const char* name = "sigmoid";
    template<typename T> static T forward(T x) { 
        return x >= 0 ? T(1) / (1 + std::exp(-x)) : std::exp(x) / (1 + std::exp(x));
    }
    template<typename T> static T backward(T, T y) { return y * (T(1) - y); }
};

struct Tanh {
    static constexpr const char* name = "tanh";
    template<typename T> static T forward(T x) { return std::tanh(x); }
    template<typename T> static T backward(T, T y) { return T(1) - y * y; }
};

struct Softplus {
    static constexpr const char* name = "softplus";
    template<typename T> static T forward(T x, T beta = T(1), T thresh = T(20)) {
        T bx = beta * x;
        return bx > thresh ? x : (bx < -thresh ? T(0) : std::log(1 + std::exp(bx)) / beta);
    }
    template<typename T> static T backward(T x, T, T beta = T(1), T thresh = T(20)) {
        T bx = beta * x;
        return bx > thresh ? T(1) : (bx < -thresh ? T(0) : T(1) / (1 + std::exp(-bx)));
    }
};

// =============================================================================
// REDUCTION OPS - Single values from arrays
// =============================================================================

struct Sum {
    static constexpr const char* name = "sum";
    template<typename T> static T identity() { return T(0); }
    template<typename T> static T combine(T a, T b) { return a + b; }
};

struct MaxReduce {
    static constexpr const char* name = "max_reduce";
    template<typename T> static T identity() { return -std::numeric_limits<T>::infinity(); }
    template<typename T> static T combine(T a, T b) { return a > b ? a : b; }
};

struct MinReduce {
    static constexpr const char* name = "min_reduce";
    template<typename T> static T identity() { return std::numeric_limits<T>::infinity(); }
    template<typename T> static T combine(T a, T b) { return a < b ? a : b; }
};

// =============================================================================
// COMPOUND OPS - For gradient accumulation patterns
// =============================================================================

struct FMA {  // Fused multiply-add: dst += a * s
    static constexpr const char* name = "fma";
    template<typename T> static T forward(T dst, T a, T s) { return dst + a * s; }
};

struct AccMul {  // dst += a * b
    static constexpr const char* name = "acc_mul";
    template<typename T> static T forward(T dst, T a, T b) { return dst + a * b; }
};

struct AccDiv {  // dst += a / b
    static constexpr const char* name = "acc_div";
    template<typename T> static T forward(T dst, T a, T b) { return dst + a / b; }
};

} // namespace kops
} // namespace ag
