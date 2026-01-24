#pragma once
/**
 * @file simd.h
 * @brief TinyGrad-inspired SIMD kernel primitives.
 * 
 * ARCHITECTURE (inspired by TinyGrad):
 * ┌──────────────────────────────────────────────────────────────────────────┐
 * │ kernel_ops.h - Pure operation definitions (functors)                     │
 * ├──────────────────────────────────────────────────────────────────────────┤
 * │ simd.h (THIS FILE) - Kernel implementations                              │
 * │   • Platform-agnostic generic templates                                  │
 * │   • Dispatch layer for platform specializations                          │
 * │   • High-level composite operations (matmul, conv, pool)                 │
 * ├──────────────────────────────────────────────────────────────────────────┤
 * │ neon_kernels.h - ARM64 NEON optimizations (included conditionally)       │
 * │ esp32_dsp.h - ESP32-S3 DSP optimizations (included conditionally)        │
 * └──────────────────────────────────────────────────────────────────────────┘
 * 
 * DESIGN PRINCIPLES:
 * 1. Single source of truth - operations defined in kernel_ops.h
 * 2. Zero-cost abstraction - templates compile to optimal code
 * 3. Platform dispatch via template specialization (not #ifdef in hot paths)
 * 4. Separation of concerns - kernels don't know about tensors/autograd
 */

#include <cstddef>
#include <cmath>
#include <algorithm>
#include <limits>
#include <cstring>
#include "dtype.h"
#include "kernel_ops.h"

// =============================================================================
// COMPILER HINTS
// =============================================================================

#if defined(__GNUC__) || defined(__clang__)
  #define AG_INLINE      __attribute__((always_inline)) inline
  #define AG_RESTRICT    __restrict__
  #define AG_LIKELY(x)   __builtin_expect(!!(x), 1)
  #define AG_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
  #define AG_INLINE      inline
  #define AG_RESTRICT
  #define AG_LIKELY(x)   (x)
  #define AG_UNLIKELY(x) (x)
#endif

// =============================================================================
// PLATFORM DETECTION
// =============================================================================

// ESP32-S3 Detection (checked first - most constrained platform)
#if defined(CONFIG_IDF_TARGET_ESP32S3) || defined(ARDUINO_ESP32S3_DEV) || \
    defined(ARDUINO_FREENOVE_ESP32_S3_WROOM) || defined(ESP32S3)
  #define AG_PLATFORM_ESP32 1
  #define AG_PLATFORM_NAME "ESP32-S3"
#endif

// ARM64 NEON Detection (desktop/mobile ARM, not ESP32)
#if !defined(AG_PLATFORM_ESP32) && defined(__aarch64__) && (defined(__APPLE__) || defined(__linux__))
  #define AG_PLATFORM_NEON 1
  #define AG_PLATFORM_NAME "ARM64-NEON"
  #include <arm_neon.h>
#endif

// Fallback to scalar
#if !defined(AG_PLATFORM_NAME)
  #define AG_PLATFORM_SCALAR 1
  #define AG_PLATFORM_NAME "Scalar"
#endif

namespace ag {
namespace simd {

// =============================================================================
// GENERIC KERNEL TEMPLATES
// =============================================================================
// These are the "fallback" implementations using 8-way unrolling for ILP.
// Platform specializations can override these via template specialization.

namespace generic {

/// Apply unary operation: out[i] = op(a[i])
template<typename T, typename Op>
AG_INLINE void unary(const T* AG_RESTRICT a, T* AG_RESTRICT out, size_t n, Op op) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        out[i]   = op(a[i]);   out[i+1] = op(a[i+1]);
        out[i+2] = op(a[i+2]); out[i+3] = op(a[i+3]);
        out[i+4] = op(a[i+4]); out[i+5] = op(a[i+5]);
        out[i+6] = op(a[i+6]); out[i+7] = op(a[i+7]);
    }
    for (; i < n; ++i) out[i] = op(a[i]);
}

/// Apply binary operation: out[i] = op(a[i], b[i])
template<typename T, typename Op>
AG_INLINE void binary(const T* AG_RESTRICT a, const T* AG_RESTRICT b, T* AG_RESTRICT out, size_t n, Op op) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        out[i]   = op(a[i],   b[i]);   out[i+1] = op(a[i+1], b[i+1]);
        out[i+2] = op(a[i+2], b[i+2]); out[i+3] = op(a[i+3], b[i+3]);
        out[i+4] = op(a[i+4], b[i+4]); out[i+5] = op(a[i+5], b[i+5]);
        out[i+6] = op(a[i+6], b[i+6]); out[i+7] = op(a[i+7], b[i+7]);
    }
    for (; i < n; ++i) out[i] = op(a[i], b[i]);
}

/// Accumulating binary: out[i] += op(a[i], b[i])
template<typename T, typename Op>
AG_INLINE void binary_acc(const T* AG_RESTRICT a, const T* AG_RESTRICT b, T* AG_RESTRICT out, size_t n, Op op) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        out[i]   += op(a[i],   b[i]);   out[i+1] += op(a[i+1], b[i+1]);
        out[i+2] += op(a[i+2], b[i+2]); out[i+3] += op(a[i+3], b[i+3]);
        out[i+4] += op(a[i+4], b[i+4]); out[i+5] += op(a[i+5], b[i+5]);
        out[i+6] += op(a[i+6], b[i+6]); out[i+7] += op(a[i+7], b[i+7]);
    }
    for (; i < n; ++i) out[i] += op(a[i], b[i]);
}

/// Reduction with 8-way parallel accumulation
template<typename T, typename Op>
AG_INLINE T reduce(const T* a, size_t n, T init, Op op) {
    T s0 = init, s1 = init, s2 = init, s3 = init;
    T s4 = init, s5 = init, s6 = init, s7 = init;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 = op(s0, a[i]);   s1 = op(s1, a[i+1]);
        s2 = op(s2, a[i+2]); s3 = op(s3, a[i+3]);
        s4 = op(s4, a[i+4]); s5 = op(s5, a[i+5]);
        s6 = op(s6, a[i+6]); s7 = op(s7, a[i+7]);
    }
    T result = op(op(op(s0, s1), op(s2, s3)), op(op(s4, s5), op(s6, s7)));
    for (; i < n; ++i) result = op(result, a[i]);
    return result;
}

} // namespace generic

// =============================================================================
// ELEMENTWISE OPERATIONS - Using kernel_ops definitions
// =============================================================================

template<typename T> AG_INLINE void add(const T* a, const T* b, T* out, size_t n) { 
    generic::binary(a, b, out, n, [](T x, T y) { return kops::Add::forward(x, y); }); 
}

template<typename T> AG_INLINE void sub(const T* a, const T* b, T* out, size_t n) { 
    generic::binary(a, b, out, n, [](T x, T y) { return kops::Sub::forward(x, y); }); 
}

template<typename T> AG_INLINE void mul(const T* a, const T* b, T* out, size_t n) { 
    generic::binary(a, b, out, n, [](T x, T y) { return kops::Mul::forward(x, y); }); 
}

template<typename T> AG_INLINE void div(const T* a, const T* b, T* out, size_t n) { 
    generic::binary(a, b, out, n, [](T x, T y) { return kops::Div::forward(x, y); }); 
}

template<typename T> AG_INLINE void mul_scalar(const T* a, T s, T* out, size_t n) { 
    generic::unary(a, out, n, [s](T x) { return x * s; }); 
}

template<typename T> AG_INLINE void scalar_div(T s, const T* a, T* out, size_t n) { 
    generic::unary(a, out, n, [s](T x) { return s / x; }); 
}

// =============================================================================
// UNARY MATH OPERATIONS
// =============================================================================

template<typename T> AG_INLINE void exp_forward(const T* a, T* out, size_t n) { 
    generic::unary(a, out, n, [](T x) { return kops::Exp::forward(x); }); 
}

template<typename T> AG_INLINE void log_forward(const T* a, T* out, size_t n) { 
    generic::unary(a, out, n, [](T x) { return kops::Log::forward(x); }); 
}

template<typename T> AG_INLINE void sqrt_forward(const T* a, T* out, size_t n) { 
    generic::unary(a, out, n, [](T x) { return kops::Sqrt::forward(x); }); 
}

template<typename T> AG_INLINE void square(const T* a, T* out, size_t n) { 
    generic::unary(a, out, n, [](T x) { return kops::Square::forward(x); }); 
}

template<typename T> AG_INLINE void abs(const T* a, T* out, size_t n) { 
    generic::unary(a, out, n, [](T x) { return kops::Abs::forward(x); }); 
}

template<typename T> AG_INLINE void pow(const T* a, T e, T* out, size_t n) {
    generic::unary(a, out, n, [e](T x) { return kops::Pow::forward(x, e); });
}

// =============================================================================
// ACCUMULATION OPERATIONS - Critical for gradient computation
// =============================================================================

template<typename T> AG_INLINE void acc_add(const T* AG_RESTRICT src, T* AG_RESTRICT dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] += src[i];
}

template<typename T> AG_INLINE void acc_sub(const T* AG_RESTRICT src, T* AG_RESTRICT dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] -= src[i];
}

template<typename T> AG_INLINE void acc_neg(const T* src, T* dst, size_t n) { 
    acc_sub(src, dst, n); 
}

/// Accumulate negated values: dst += -src (avoids allocation)
template<typename T> AG_INLINE void acc_add_neg(const T* AG_RESTRICT src, T* AG_RESTRICT dst, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        dst[i]   -= src[i];   dst[i+1] -= src[i+1];
        dst[i+2] -= src[i+2]; dst[i+3] -= src[i+3];
        dst[i+4] -= src[i+4]; dst[i+5] -= src[i+5];
        dst[i+6] -= src[i+6]; dst[i+7] -= src[i+7];
    }
    for (; i < n; ++i) dst[i] -= src[i];
}

template<typename T> AG_INLINE void acc_add_scalar(T s, T* AG_RESTRICT dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] += s;
}

template<typename T> AG_INLINE void acc_mul(const T* AG_RESTRICT a, const T* AG_RESTRICT b, T* AG_RESTRICT dst, size_t n) {
    generic::binary_acc(a, b, dst, n, [](T x, T y) { return x * y; });
}

template<typename T> AG_INLINE void acc_div(const T* AG_RESTRICT a, const T* AG_RESTRICT b, T* AG_RESTRICT dst, size_t n) {
    generic::binary_acc(a, b, dst, n, [](T x, T y) { return x / y; });
}

template<typename T> AG_INLINE void fma_scalar(const T* AG_RESTRICT a, T s, T* AG_RESTRICT out, size_t n) {
    for (size_t i = 0; i < n; ++i) out[i] += a[i] * s;
}

// Backward-specific accumulations
template<typename T> 
AG_INLINE void div_backward_b_acc(const T* grad, const T* y, const T* b, T* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] -= grad[i] * y[i] / b[i];
}

template<typename T> 
AG_INLINE void scalar_div_backward_acc(T s, const T* grad, const T* x, T* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] += -s * grad[i] / (x[i] * x[i]);
}

// =============================================================================
// REDUCTIONS
// =============================================================================

template<typename T> AG_INLINE T sum(const T* a, size_t n) {
    return generic::reduce(a, n, T(0), [](T x, T y) { return x + y; });
}

template<typename T> AG_INLINE T dot(const T* a, const T* b, size_t n) {
    T s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i]*b[i]; s1 += a[i+1]*b[i+1]; 
        s2 += a[i+2]*b[i+2]; s3 += a[i+3]*b[i+3];
    }
    T s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

template<typename T> AG_INLINE T max_elem(const T* a, size_t n) {
    if (AG_UNLIKELY(n == 0)) return T(0);
    T m = a[0];
    for (size_t i = 1; i < n; ++i) if (a[i] > m) m = a[i];
    return m;
}

template<typename T> AG_INLINE T sum_abs(const T* a, size_t n) {
    T s = 0;
    for (size_t i = 0; i < n; ++i) s += (a[i] < 0 ? -a[i] : a[i]);
    return s;
}

// =============================================================================
// ACTIVATIONS - Forward
// =============================================================================

template<typename T> AG_INLINE void relu(const T* a, T* out, size_t n) {
    generic::unary(a, out, n, [](T x) { return kops::Relu::forward(x); });
}

template<typename T> AG_INLINE void leaky_relu(const T* a, T slope, T* out, size_t n) {
    generic::unary(a, out, n, [slope](T x) { return kops::LeakyRelu::forward(x, slope); });
}

template<typename T> AG_INLINE void tanh(const T* a, T* out, size_t n) {
    generic::unary(a, out, n, [](T x) { return kops::Tanh::forward(x); });
}

template<typename T> AG_INLINE void sigmoid(const T* a, T* out, size_t n) {
    generic::unary(a, out, n, [](T x) { return kops::Sigmoid::forward(x); });
}

template<typename T> AG_INLINE void softmax(const T* a, T* out, size_t n) {
    if (AG_UNLIKELY(n == 0)) return;
    T max_val = max_elem(a, n);
    T sum_exp = 0;
    for (size_t i = 0; i < n; ++i) { 
        out[i] = std::exp(a[i] - max_val); 
        sum_exp += out[i]; 
    }
    T inv = 1 / sum_exp;
    mul_scalar(out, inv, out, n);
}

template<typename T> AG_INLINE void softplus(const T* a, T beta, T thresh, T* out, size_t n) {
    generic::unary(a, out, n, [beta, thresh](T x) { 
        return kops::Softplus::forward(x, beta, thresh); 
    });
}

// =============================================================================
// ACTIVATIONS - Backward (accumulating)
// =============================================================================

template<typename T> AG_INLINE void relu_backward_acc(const T* x, const T* grad, T* out, size_t n) {
    generic::binary_acc(x, grad, out, n, [](T v, T g) { return v > 0 ? g : T(0); });
}

template<typename T> AG_INLINE void leaky_relu_backward_acc(const T* x, const T* grad, T slope, T* out, size_t n) {
    for (size_t i = 0; i < n; ++i) 
        out[i] += kops::LeakyRelu::backward(x[i], T(0), slope) * grad[i];
}

template<typename T> AG_INLINE void tanh_backward_acc(const T* y, const T* grad, T* out, size_t n) {
    generic::binary_acc(y, grad, out, n, [](T v, T g) { return kops::Tanh::backward(T(0), v) * g; });
}

template<typename T> AG_INLINE void sigmoid_backward_acc(const T* y, const T* grad, T* out, size_t n) {
    generic::binary_acc(y, grad, out, n, [](T v, T g) { return kops::Sigmoid::backward(T(0), v) * g; });
}

template<typename T> AG_INLINE void softmax_backward_acc(const T* y, const T* grad, T* out, size_t n) {
    if (AG_UNLIKELY(n == 0)) return;
    T sum_yg = dot(y, grad, n);
    for (size_t i = 0; i < n; ++i) out[i] += y[i] * (grad[i] - sum_yg);
}

template<typename T> 
AG_INLINE void softplus_backward_acc(const T* x, const T* grad, T beta, T thresh, T* out, size_t n) {
    for (size_t i = 0; i < n; ++i)
        out[i] += kops::Softplus::backward(x[i], T(0), beta, thresh) * grad[i];
}

// =============================================================================
// BACKWARD KERNELS - Math operations
// =============================================================================

template<typename T> AG_INLINE void exp_backward_acc(const T* y, const T* grad, T* gx, size_t n) {
    acc_mul(y, grad, gx, n);  // d/dx exp(x) = exp(x) = y
}

template<typename T> AG_INLINE void log_backward_acc(const T* x, const T* grad, T* gx, size_t n) {
    acc_div(grad, x, gx, n);  // d/dx log(x) = 1/x
}

template<typename T> AG_INLINE void pow_backward_acc(const T* x, T e, const T* grad, T* gx, size_t n) {
    generic::binary_acc(grad, x, gx, n, [e](T g, T v) { return g * e * std::pow(v, e - T(1)); });
}

// =============================================================================
// LAYERNORM - Normalizes over entire input (no gamma/beta)
// =============================================================================

template<typename T>
AG_INLINE void layernorm_forward(const T* x, T* out, size_t n, T eps) {
    if (AG_UNLIKELY(n == 0)) return;
    
    // Pass 1: compute mean
    T mean = sum(x, n) / n;
    
    // Pass 2: compute variance
    T var = 0;
    for (size_t i = 0; i < n; ++i) { 
        T d = x[i] - mean; 
        var += d * d; 
    }
    T inv_std = 1 / std::sqrt(var / n + eps);
    
    // Pass 3: normalize
    for (size_t i = 0; i < n; ++i) 
        out[i] = (x[i] - mean) * inv_std;
}

template<typename T>
AG_INLINE void layernorm_backward(const T* x, const T* grad_y, T* grad_x, size_t n, T eps) {
    if (AG_UNLIKELY(n == 0)) return;
    
    // Compute statistics
    T mean = sum(x, n) / n;
    T var = 0;
    for (size_t i = 0; i < n; ++i) { 
        T d = x[i] - mean; 
        var += d * d; 
    }
    T inv_std = 1 / std::sqrt(var / n + eps);
    
    // Compute sums for backward
    T sum_dy = 0, sum_dy_xh = 0;
    for (size_t i = 0; i < n; ++i) {
        T x_hat = (x[i] - mean) * inv_std;
        sum_dy += grad_y[i];
        sum_dy_xh += grad_y[i] * x_hat;
    }
    
    // Compute grad_x
    T inv_n = T(1) / n;
    for (size_t i = 0; i < n; ++i) {
        T x_hat = (x[i] - mean) * inv_std;
        grad_x[i] += inv_std * (grad_y[i] - sum_dy * inv_n - x_hat * sum_dy_xh * inv_n);
    }
}

// =============================================================================
// ELIGIBILITY TRACE (RL-specific)
// =============================================================================

template<typename T>
AG_INLINE T trace_update_l1(T* trace, const T* grad, T decay, size_t n) {
    T s = 0;
    for (size_t i = 0; i < n; ++i) {
        T v = decay * trace[i] + grad[i];
        trace[i] = v;
        s += (v < 0 ? -v : v);
    }
    return s;
}

}} // namespace ag::simd

// =============================================================================
// PLATFORM-SPECIFIC SPECIALIZATIONS
// Include AFTER generic templates so they can override
// =============================================================================

#if defined(AG_PLATFORM_NEON)
  #include "neon_kernels.h"
#endif

#if defined(AG_PLATFORM_ESP32)
  #include "esp32_dsp.h"
#endif

// =============================================================================
// HIGH-LEVEL COMPOSITE OPERATIONS
// Platform-agnostic interface, platform-optimized implementation
// =============================================================================

namespace ag { namespace simd {

/// Matrix multiplication: C = A @ B  (M×K @ K×N = M×N)
AG_INLINE void matmul(const Float* A, const Float* B, Float* C, int M, int K, int N) {
#if defined(AG_PLATFORM_NEON)
    matmul_neon(A, B, C, M, K, N);
#elif defined(AG_PLATFORM_ESP32)
    matmul_esp32(A, B, C, M, K, N);
#else
    std::memset(C, 0, M * N * sizeof(Float));
    constexpr int BLOCK = 64;
    for (int i = 0; i < M; i += BLOCK) {
        for (int k = 0; k < K; k += BLOCK) {
            for (int j = 0; j < N; j += BLOCK) {
                int imax = std::min(i + BLOCK, M);
                int kmax = std::min(k + BLOCK, K);
                int jmax = std::min(j + BLOCK, N);
                for (int ii = i; ii < imax; ++ii) {
                    for (int kk = k; kk < kmax; ++kk) {
                        fma_scalar(B + kk * N + j, A[ii * K + kk], C + ii * N + j, jmax - j);
                    }
                }
            }
        }
    }
#endif
}

/// im2col transformation for convolution (optimized)
AG_INLINE void im2col(const Float* im, int C, int H, int W, int kH, int kW, 
                       int stride, int pad, int oH, int oW, Float* col) {
    const int out_spatial = oH * oW;
    
    // Fast path for no padding (most common case in Atari CNNs)
    if (pad == 0) {
        for (int c_im = 0; c_im < C; ++c_im) {
            const Float* im_c = im + c_im * H * W;
            for (int h_off = 0; h_off < kH; ++h_off) {
                for (int w_off = 0; w_off < kW; ++w_off) {
                    Float* col_r = col + (c_im * kH * kW + h_off * kW + w_off) * out_spatial;
                    for (int oh = 0; oh < oH; ++oh) {
                        int ih = oh * stride + h_off;
                        const Float* im_row = im_c + ih * W;
                        Float* col_out = col_r + oh * oW;
                        // Stride-1 case: can copy contiguous data
                        if (stride == 1) {
                            std::memcpy(col_out, im_row + w_off, oW * sizeof(Float));
                        } else {
                            for (int ow = 0; ow < oW; ++ow) {
                                col_out[ow] = im_row[ow * stride + w_off];
                            }
                        }
                    }
                }
            }
        }
    } else {
        // General case with padding
        for (int c = 0; c < C * kH * kW; ++c) {
            int w_off = c % kW, h_off = (c / kW) % kH, c_im = c / (kH * kW);
            const Float* im_c = im + c_im * H * W;
            Float* col_r = col + c * out_spatial;
            for (int oh = 0; oh < oH; ++oh) {
                int ih = oh * stride - pad + h_off;
                Float* col_out = col_r + oh * oW;
                if (ih < 0 || ih >= H) {
                    // Entire row is padding - zero it
                    std::memset(col_out, 0, oW * sizeof(Float));
                } else {
                    const Float* im_row = im_c + ih * W;
                    for (int ow = 0; ow < oW; ++ow) {
                        int iw = ow * stride - pad + w_off;
                        col_out[ow] = (iw >= 0 && iw < W) ? im_row[iw] : 0;
                    }
                }
            }
        }
    }
}

/// col2im transformation (accumulates into output) - optimized
AG_INLINE void col2im(const Float* col, int C, int H, int W, int kH, int kW,
                       int stride, int pad, int oH, int oW, Float* im) {
    std::memset(im, 0, C * H * W * sizeof(Float));
    const int out_spatial = oH * oW;
    
    // Fast path for no padding
    if (pad == 0) {
        for (int c_im = 0; c_im < C; ++c_im) {
            Float* im_c = im + c_im * H * W;
            for (int h_off = 0; h_off < kH; ++h_off) {
                for (int w_off = 0; w_off < kW; ++w_off) {
                    const Float* col_r = col + (c_im * kH * kW + h_off * kW + w_off) * out_spatial;
                    for (int oh = 0; oh < oH; ++oh) {
                        int ih = oh * stride + h_off;
                        Float* im_row = im_c + ih * W;
                        const Float* col_in = col_r + oh * oW;
                        // Stride-1 with w_off=0: use vectorized accumulation
                        if (stride == 1 && w_off == 0) {
                            acc_add(col_in, im_row, oW);
                        } else if (stride == 1) {
                            // Stride-1 with offset
                            Float* dst = im_row + w_off;
                            for (int ow = 0; ow < oW; ++ow) {
                                dst[ow] += col_in[ow];
                            }
                        } else {
                            for (int ow = 0; ow < oW; ++ow) {
                                im_row[ow * stride + w_off] += col_in[ow];
                            }
                        }
                    }
                }
            }
        }
    } else {
        // General case with padding
        for (int c = 0; c < C * kH * kW; ++c) {
            int w_off = c % kW, h_off = (c / kW) % kH, c_im = c / (kH * kW);
            Float* im_c = im + c_im * H * W;
            const Float* col_r = col + c * out_spatial;
            for (int oh = 0; oh < oH; ++oh) {
                int ih = oh * stride - pad + h_off;
                if (ih < 0 || ih >= H) continue;
                Float* im_row = im_c + ih * W;
                const Float* col_in = col_r + oh * oW;
                for (int ow = 0; ow < oW; ++ow) {
                    int iw = ow * stride - pad + w_off;
                    if (iw >= 0 && iw < W) im_row[iw] += col_in[ow];
                }
            }
        }
    }
}

/// Convolution forward using im2col + matmul
/// kernel: (OC, C*kH*kW), col: (C*kH*kW, oH*oW), output: (OC, oH*oW)
AG_INLINE void conv2d_forward(const Float* input, const Float* kernel, Float* output, Float* col,
                               int C, int H, int W, int OC, int kH, int kW, 
                               int stride, int pad, int oH, int oW) {
#if defined(AG_PLATFORM_NEON)
    conv2d_forward_neon(input, kernel, output, col, C, H, W, OC, kH, kW, stride, pad, oH, oW);
#elif defined(AG_PLATFORM_ESP32)
    conv2d_forward_esp32(input, kernel, output, col, C, H, W, OC, kH, kW, stride, pad, oH, oW);
#else
    int col_size = C * kH * kW, out_spatial = oH * oW;
    im2col(input, C, H, W, kH, kW, stride, pad, oH, oW, col);
    // output = kernel @ col  -> (OC, C*kH*kW) @ (C*kH*kW, oH*oW) = (OC, oH*oW)
    matmul(kernel, col, output, OC, col_size, out_spatial);
#endif
}

/// Convolution backward pass (optimized)
/// Computes: d_input, d_kernel from d_output
AG_INLINE void conv2d_backward(const Float* input, const Float* kernel, const Float* grad_out,
                                Float* grad_input, Float* grad_kernel, Float* col,
                                int C, int H, int W, int OC, int kH, int kW,
                                int stride, int pad, int oH, int oW) {
#if defined(AG_PLATFORM_NEON)
    conv2d_backward_neon(input, kernel, grad_out, grad_input, grad_kernel, col,
                         C, H, W, OC, kH, kW, stride, pad, oH, oW);
#elif defined(AG_PLATFORM_ESP32)
    conv2d_backward_esp32(input, kernel, grad_out, grad_input, grad_kernel, col,
                          C, H, W, OC, kH, kW, stride, pad, oH, oW);
#else
    int col_size = C * kH * kW, out_spatial = oH * oW;
    
    // Recompute col from input (needed for weight gradient)
    im2col(input, C, H, W, kH, kW, stride, pad, oH, oW, col);
    
    // grad_kernel += grad_out @ col^T  -> (OC, oH*oW) @ (oH*oW, C*kH*kW) = (OC, C*kH*kW)
    // Use vectorized dot product for each element
    for (int oc = 0; oc < OC; ++oc) {
        const Float* go = grad_out + oc * out_spatial;
        Float* gk = grad_kernel + oc * col_size;
        for (int k = 0; k < col_size; ++k) {
            // dot() is NEON-optimized
            gk[k] += dot(go, col + k * out_spatial, out_spatial);
        }
    }
    
    // grad_col = kernel^T @ grad_out -> (C*kH*kW, OC) @ (OC, oH*oW) = (C*kH*kW, oH*oW)
    std::memset(col, 0, col_size * out_spatial * sizeof(Float));
    for (int k = 0; k < col_size; ++k) {
        Float* col_row = col + k * out_spatial;
        for (int oc = 0; oc < OC; ++oc) {
            fma_scalar(grad_out + oc * out_spatial, kernel[oc * col_size + k],
                       col_row, out_spatial);
        }
    }
    
    // grad_input = col2im(grad_col)
    col2im(col, C, H, W, kH, kW, stride, pad, oH, oW, grad_input);
#endif
}

/// Max pooling (single channel)
AG_INLINE void maxpool2d_channel(const Float* in, Float* out, int H, int W, int pH, int pW,
                                  int sH, int sW, int oH, int oW) {
#if defined(AG_PLATFORM_ESP32)
    maxpool2d_channel_esp32(in, out, H, W, pH, pW, sH, sW, oH, oW);
#else
    for (int oh = 0; oh < oH; ++oh) {
        for (int ow = 0; ow < oW; ++ow) {
            Float m = std::numeric_limits<Float>::lowest();
            for (int ph = 0; ph < pH; ++ph) {
                for (int pw = 0; pw < pW; ++pw) {
                    int ih = oh * sH + ph, iw = ow * sW + pw;
                    if (ih < H && iw < W) m = std::max(m, in[ih * W + iw]);
                }
            }
            out[oh * oW + ow] = m;
        }
    }
#endif
}

/// Average pooling (single channel)
AG_INLINE void avgpool2d_channel(const Float* in, Float* out, int H, int W, int pH, int pW,
                                  int sH, int sW, int oH, int oW) {
#if defined(AG_PLATFORM_ESP32)
    avgpool2d_channel_esp32(in, out, H, W, pH, pW, sH, sW, oH, oW);
#else
    Float inv = Float(1) / (pH * pW);
    for (int oh = 0; oh < oH; ++oh) {
        for (int ow = 0; ow < oW; ++ow) {
            Float s = 0;
            for (int ph = 0; ph < pH; ++ph) {
                for (int pw = 0; pw < pW; ++pw) {
                    int ih = oh * sH + ph, iw = ow * sW + pw;
                    if (ih < H && iw < W) s += in[ih * W + iw];
                }
            }
            out[oh * oW + ow] = s * inv;
        }
    }
#endif
}

}} // namespace ag::simd
