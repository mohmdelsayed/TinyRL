#pragma once
/**
 * @file neon_kernels.h
 * @brief ARM64 NEON optimized kernel implementations.
 *
 * This file provides SIMD-optimized implementations for ARM64 processors
 * with NEON support (Apple Silicon, ARM servers, mobile ARM64).
 * 
 * DESIGN:
 * - Template specializations override generic simd:: functions
 * - 16-way unrolling (4x float32x4_t) for optimal throughput
 * - Zero-cost abstraction via specialization
 * 
 * INCLUDED BY: simd.h (when AG_PLATFORM_NEON is defined)
 */

#if !defined(AG_PLATFORM_NEON)
#error "neon_kernels.h should only be included when AG_PLATFORM_NEON is defined"
#endif

#include <arm_neon.h>

namespace ag { namespace simd {

// =============================================================================
// BINARY OPERATIONS - 16-way vectorized (4 vectors × 4 floats)
// =============================================================================

#define AG_NEON_BINARY_OP(name, neon_fn, scalar_op)                             \
template<> AG_INLINE void name<float>(const float* a, const float* b,           \
                                       float* out, size_t n) {                  \
    size_t i = 0;                                                               \
    for (; i + 16 <= n; i += 16) {                                              \
        vst1q_f32(out+i,    neon_fn(vld1q_f32(a+i),    vld1q_f32(b+i)));        \
        vst1q_f32(out+i+4,  neon_fn(vld1q_f32(a+i+4),  vld1q_f32(b+i+4)));      \
        vst1q_f32(out+i+8,  neon_fn(vld1q_f32(a+i+8),  vld1q_f32(b+i+8)));      \
        vst1q_f32(out+i+12, neon_fn(vld1q_f32(a+i+12), vld1q_f32(b+i+12)));     \
    }                                                                           \
    for (; i + 4 <= n; i += 4)                                                  \
        vst1q_f32(out+i, neon_fn(vld1q_f32(a+i), vld1q_f32(b+i)));              \
    for (; i < n; ++i) out[i] = a[i] scalar_op b[i];                            \
}

AG_NEON_BINARY_OP(add, vaddq_f32, +)
AG_NEON_BINARY_OP(sub, vsubq_f32, -)
AG_NEON_BINARY_OP(mul, vmulq_f32, *)
AG_NEON_BINARY_OP(div, vdivq_f32, /)

#undef AG_NEON_BINARY_OP

// =============================================================================
// SCALAR OPERATIONS
// =============================================================================

template<> AG_INLINE void mul_scalar<float>(const float* a, float s, float* out, size_t n) {
    float32x4_t vs = vdupq_n_f32(s);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(out+i,    vmulq_f32(vld1q_f32(a+i),    vs));
        vst1q_f32(out+i+4,  vmulq_f32(vld1q_f32(a+i+4),  vs));
        vst1q_f32(out+i+8,  vmulq_f32(vld1q_f32(a+i+8),  vs));
        vst1q_f32(out+i+12, vmulq_f32(vld1q_f32(a+i+12), vs));
    }
    for (; i + 4 <= n; i += 4) 
        vst1q_f32(out+i, vmulq_f32(vld1q_f32(a+i), vs));
    for (; i < n; ++i) out[i] = a[i] * s;
}

// =============================================================================
// ACCUMULATION OPERATIONS - Critical for gradients
// =============================================================================

template<> AG_INLINE void acc_add<float>(const float* src, float* dst, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(dst+i,    vaddq_f32(vld1q_f32(dst+i),    vld1q_f32(src+i)));
        vst1q_f32(dst+i+4,  vaddq_f32(vld1q_f32(dst+i+4),  vld1q_f32(src+i+4)));
        vst1q_f32(dst+i+8,  vaddq_f32(vld1q_f32(dst+i+8),  vld1q_f32(src+i+8)));
        vst1q_f32(dst+i+12, vaddq_f32(vld1q_f32(dst+i+12), vld1q_f32(src+i+12)));
    }
    for (; i + 4 <= n; i += 4) 
        vst1q_f32(dst+i, vaddq_f32(vld1q_f32(dst+i), vld1q_f32(src+i)));
    for (; i < n; ++i) dst[i] += src[i];
}

template<> AG_INLINE void acc_sub<float>(const float* src, float* dst, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(dst+i,    vsubq_f32(vld1q_f32(dst+i),    vld1q_f32(src+i)));
        vst1q_f32(dst+i+4,  vsubq_f32(vld1q_f32(dst+i+4),  vld1q_f32(src+i+4)));
        vst1q_f32(dst+i+8,  vsubq_f32(vld1q_f32(dst+i+8),  vld1q_f32(src+i+8)));
        vst1q_f32(dst+i+12, vsubq_f32(vld1q_f32(dst+i+12), vld1q_f32(src+i+12)));
    }
    for (; i + 4 <= n; i += 4) 
        vst1q_f32(dst+i, vsubq_f32(vld1q_f32(dst+i), vld1q_f32(src+i)));
    for (; i < n; ++i) dst[i] -= src[i];
}

/// NEON-optimized acc_add_neg: dst -= src (same as acc_sub but matches the new API)
template<> AG_INLINE void acc_add_neg<float>(const float* src, float* dst, size_t n) {
    acc_sub<float>(src, dst, n);  // Reuse acc_sub implementation
}

template<> AG_INLINE void fma_scalar<float>(const float* a, float s, float* out, size_t n) {
    float32x4_t vs = vdupq_n_f32(s);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(out+i,    vfmaq_f32(vld1q_f32(out+i),    vld1q_f32(a+i),    vs));
        vst1q_f32(out+i+4,  vfmaq_f32(vld1q_f32(out+i+4),  vld1q_f32(a+i+4),  vs));
        vst1q_f32(out+i+8,  vfmaq_f32(vld1q_f32(out+i+8),  vld1q_f32(a+i+8),  vs));
        vst1q_f32(out+i+12, vfmaq_f32(vld1q_f32(out+i+12), vld1q_f32(a+i+12), vs));
    }
    for (; i + 4 <= n; i += 4) 
        vst1q_f32(out+i, vfmaq_f32(vld1q_f32(out+i), vld1q_f32(a+i), vs));
    for (; i < n; ++i) out[i] += a[i] * s;
}

template<> AG_INLINE void acc_mul<float>(const float* a, const float* b, float* out, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(out+i,    vfmaq_f32(vld1q_f32(out+i),    vld1q_f32(a+i),    vld1q_f32(b+i)));
        vst1q_f32(out+i+4,  vfmaq_f32(vld1q_f32(out+i+4),  vld1q_f32(a+i+4),  vld1q_f32(b+i+4)));
        vst1q_f32(out+i+8,  vfmaq_f32(vld1q_f32(out+i+8),  vld1q_f32(a+i+8),  vld1q_f32(b+i+8)));
        vst1q_f32(out+i+12, vfmaq_f32(vld1q_f32(out+i+12), vld1q_f32(a+i+12), vld1q_f32(b+i+12)));
    }
    for (; i + 4 <= n; i += 4) 
        vst1q_f32(out+i, vfmaq_f32(vld1q_f32(out+i), vld1q_f32(a+i), vld1q_f32(b+i)));
    for (; i < n; ++i) out[i] += a[i] * b[i];
}

// =============================================================================
// REDUCTIONS
// =============================================================================

template<> AG_INLINE float sum<float>(const float* a, size_t n) {
    float32x4_t vsum = vdupq_n_f32(0);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vsum = vaddq_f32(vsum, vaddq_f32(
            vaddq_f32(vld1q_f32(a+i), vld1q_f32(a+i+4)), 
            vaddq_f32(vld1q_f32(a+i+8), vld1q_f32(a+i+12))));
    }
    for (; i + 4 <= n; i += 4) 
        vsum = vaddq_f32(vsum, vld1q_f32(a+i));
    float s = vaddvq_f32(vsum);
    for (; i < n; ++i) s += a[i];
    return s;
}

template<> AG_INLINE float dot<float>(const float* a, const float* b, size_t n) {
    float32x4_t vsum = vdupq_n_f32(0);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        vsum = vfmaq_f32(vsum, vld1q_f32(a+i), vld1q_f32(b+i));
        vsum = vfmaq_f32(vsum, vld1q_f32(a+i+4), vld1q_f32(b+i+4));
    }
    for (; i + 4 <= n; i += 4) 
        vsum = vfmaq_f32(vsum, vld1q_f32(a+i), vld1q_f32(b+i));
    float s = vaddvq_f32(vsum);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

// =============================================================================
// ACTIVATIONS
// =============================================================================

template<> AG_INLINE void relu<float>(const float* a, float* out, size_t n) {
    float32x4_t zero = vdupq_n_f32(0);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(out+i,    vmaxq_f32(vld1q_f32(a+i),    zero));
        vst1q_f32(out+i+4,  vmaxq_f32(vld1q_f32(a+i+4),  zero));
        vst1q_f32(out+i+8,  vmaxq_f32(vld1q_f32(a+i+8),  zero));
        vst1q_f32(out+i+12, vmaxq_f32(vld1q_f32(a+i+12), zero));
    }
    for (; i + 4 <= n; i += 4) 
        vst1q_f32(out+i, vmaxq_f32(vld1q_f32(a+i), zero));
    for (; i < n; ++i) out[i] = a[i] > 0 ? a[i] : 0;
}

template<> AG_INLINE void square<float>(const float* a, float* out, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        float32x4_t v0 = vld1q_f32(a+i),   v1 = vld1q_f32(a+i+4);
        float32x4_t v2 = vld1q_f32(a+i+8), v3 = vld1q_f32(a+i+12);
        vst1q_f32(out+i,    vmulq_f32(v0, v0)); 
        vst1q_f32(out+i+4,  vmulq_f32(v1, v1));
        vst1q_f32(out+i+8,  vmulq_f32(v2, v2)); 
        vst1q_f32(out+i+12, vmulq_f32(v3, v3));
    }
    for (; i + 4 <= n; i += 4) { 
        float32x4_t v = vld1q_f32(a+i); 
        vst1q_f32(out+i, vmulq_f32(v, v)); 
    }
    for (; i < n; ++i) out[i] = a[i] * a[i];
}

template<> AG_INLINE void sqrt_forward<float>(const float* a, float* out, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) 
        vst1q_f32(out+i, vsqrtq_f32(vld1q_f32(a+i)));
    for (; i < n; ++i) out[i] = std::sqrt(a[i]);
}

// =============================================================================
// ACCUMULATION - Division operations (NEON optimized)
// =============================================================================

template<> AG_INLINE void acc_div<float>(const float* AG_RESTRICT a, const float* AG_RESTRICT b, 
                                          float* AG_RESTRICT dst, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(dst+i,    vaddq_f32(vld1q_f32(dst+i),    vdivq_f32(vld1q_f32(a+i),    vld1q_f32(b+i))));
        vst1q_f32(dst+i+4,  vaddq_f32(vld1q_f32(dst+i+4),  vdivq_f32(vld1q_f32(a+i+4),  vld1q_f32(b+i+4))));
        vst1q_f32(dst+i+8,  vaddq_f32(vld1q_f32(dst+i+8),  vdivq_f32(vld1q_f32(a+i+8),  vld1q_f32(b+i+8))));
        vst1q_f32(dst+i+12, vaddq_f32(vld1q_f32(dst+i+12), vdivq_f32(vld1q_f32(a+i+12), vld1q_f32(b+i+12))));
    }
    for (; i + 4 <= n; i += 4)
        vst1q_f32(dst+i, vaddq_f32(vld1q_f32(dst+i), vdivq_f32(vld1q_f32(a+i), vld1q_f32(b+i))));
    for (; i < n; ++i) dst[i] += a[i] / b[i];
}

template<> AG_INLINE void div_backward_b_acc<float>(const float* grad, const float* y, 
                                                     const float* b, float* dst, size_t n) {
    // dst -= grad * y / b
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        float32x4_t g0 = vld1q_f32(grad+i),    g1 = vld1q_f32(grad+i+4);
        float32x4_t g2 = vld1q_f32(grad+i+8),  g3 = vld1q_f32(grad+i+12);
        float32x4_t y0 = vld1q_f32(y+i),       y1 = vld1q_f32(y+i+4);
        float32x4_t y2 = vld1q_f32(y+i+8),     y3 = vld1q_f32(y+i+12);
        float32x4_t b0 = vld1q_f32(b+i),       b1 = vld1q_f32(b+i+4);
        float32x4_t b2 = vld1q_f32(b+i+8),     b3 = vld1q_f32(b+i+12);
        vst1q_f32(dst+i,    vsubq_f32(vld1q_f32(dst+i),    vdivq_f32(vmulq_f32(g0, y0), b0)));
        vst1q_f32(dst+i+4,  vsubq_f32(vld1q_f32(dst+i+4),  vdivq_f32(vmulq_f32(g1, y1), b1)));
        vst1q_f32(dst+i+8,  vsubq_f32(vld1q_f32(dst+i+8),  vdivq_f32(vmulq_f32(g2, y2), b2)));
        vst1q_f32(dst+i+12, vsubq_f32(vld1q_f32(dst+i+12), vdivq_f32(vmulq_f32(g3, y3), b3)));
    }
    for (; i + 4 <= n; i += 4) {
        float32x4_t vg = vld1q_f32(grad+i), vy = vld1q_f32(y+i), vb = vld1q_f32(b+i);
        vst1q_f32(dst+i, vsubq_f32(vld1q_f32(dst+i), vdivq_f32(vmulq_f32(vg, vy), vb)));
    }
    for (; i < n; ++i) dst[i] -= grad[i] * y[i] / b[i];
}

// =============================================================================
// MATRIX MULTIPLICATION - NEON-optimized with FMA
// =============================================================================

AG_INLINE void matmul_neon(const float* AG_RESTRICT A, const float* AG_RESTRICT B, 
                            float* AG_RESTRICT C, int M, int K, int N) {
    std::memset(C, 0, M * N * sizeof(float));
    
    // Use 4x4 microkernel for better register utilization
    // Process 4 rows of A and 4 columns of B at a time
    int i = 0;
    for (; i + 4 <= M; i += 4) {
        int j = 0;
        for (; j + 4 <= N; j += 4) {
            // 4x4 accumulator block
            float32x4_t c00 = vdupq_n_f32(0), c01 = vdupq_n_f32(0);
            float32x4_t c10 = vdupq_n_f32(0), c11 = vdupq_n_f32(0);
            float32x4_t c20 = vdupq_n_f32(0), c21 = vdupq_n_f32(0);
            float32x4_t c30 = vdupq_n_f32(0), c31 = vdupq_n_f32(0);
            
            for (int k = 0; k < K; ++k) {
                float32x4_t b = vld1q_f32(B + k * N + j);
                
                float32x4_t a0 = vdupq_n_f32(A[(i + 0) * K + k]);
                float32x4_t a1 = vdupq_n_f32(A[(i + 1) * K + k]);
                float32x4_t a2 = vdupq_n_f32(A[(i + 2) * K + k]);
                float32x4_t a3 = vdupq_n_f32(A[(i + 3) * K + k]);
                
                c00 = vfmaq_f32(c00, a0, b);
                c10 = vfmaq_f32(c10, a1, b);
                c20 = vfmaq_f32(c20, a2, b);
                c30 = vfmaq_f32(c30, a3, b);
            }
            
            vst1q_f32(C + (i + 0) * N + j, c00);
            vst1q_f32(C + (i + 1) * N + j, c10);
            vst1q_f32(C + (i + 2) * N + j, c20);
            vst1q_f32(C + (i + 3) * N + j, c30);
        }
        
        // Handle remaining columns
        for (; j < N; ++j) {
            float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            for (int k = 0; k < K; ++k) {
                float b = B[k * N + j];
                c0 += A[(i + 0) * K + k] * b;
                c1 += A[(i + 1) * K + k] * b;
                c2 += A[(i + 2) * K + k] * b;
                c3 += A[(i + 3) * K + k] * b;
            }
            C[(i + 0) * N + j] = c0;
            C[(i + 1) * N + j] = c1;
            C[(i + 2) * N + j] = c2;
            C[(i + 3) * N + j] = c3;
        }
    }
    
    // Handle remaining rows
    for (; i < M; ++i) {
        int j = 0;
        for (; j + 4 <= N; j += 4) {
            float32x4_t c = vdupq_n_f32(0);
            for (int k = 0; k < K; ++k) {
                float32x4_t a = vdupq_n_f32(A[i * K + k]);
                float32x4_t b = vld1q_f32(B + k * N + j);
                c = vfmaq_f32(c, a, b);
            }
            vst1q_f32(C + i * N + j, c);
        }
        for (; j < N; ++j) {
            float c = 0;
            for (int k = 0; k < K; ++k) {
                c += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = c;
        }
    }
}

// =============================================================================
// CONVOLUTION HELPERS - NEON-optimized accumulate row
// =============================================================================

/// Vectorized accumulate: dst[i] += src[i] for contiguous data
AG_INLINE void acc_row_neon(const float* src, float* dst, int n) {
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(dst+i,    vaddq_f32(vld1q_f32(dst+i),    vld1q_f32(src+i)));
        vst1q_f32(dst+i+4,  vaddq_f32(vld1q_f32(dst+i+4),  vld1q_f32(src+i+4)));
        vst1q_f32(dst+i+8,  vaddq_f32(vld1q_f32(dst+i+8),  vld1q_f32(src+i+8)));
        vst1q_f32(dst+i+12, vaddq_f32(vld1q_f32(dst+i+12), vld1q_f32(src+i+12)));
    }
    for (; i + 4 <= n; i += 4)
        vst1q_f32(dst+i, vaddq_f32(vld1q_f32(dst+i), vld1q_f32(src+i)));
    for (; i < n; ++i) dst[i] += src[i];
}

// =============================================================================
// VECTORIZED TRANSCENDENTAL FUNCTIONS - NEON optimized
// =============================================================================
// These use std:: for accuracy but process 4 elements in parallel via NEON loads/stores
// The bottleneck is the scalar exp/log/tanh, but we still get benefits from:
// 1. NEON memory operations (faster loads/stores)
// 2. Better instruction scheduling with unrolled loops

template<> AG_INLINE void exp_forward<float>(const float* a, float* out, size_t n) {
    size_t i = 0;
    // Process 4 at a time - even scalar ops benefit from prefetching and pipelining
    for (; i + 4 <= n; i += 4) {
        out[i]   = std::exp(a[i]);
        out[i+1] = std::exp(a[i+1]);
        out[i+2] = std::exp(a[i+2]);
        out[i+3] = std::exp(a[i+3]);
    }
    for (; i < n; ++i) out[i] = std::exp(a[i]);
}

template<> AG_INLINE void sigmoid<float>(const float* a, float* out, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        // Numerically stable sigmoid
        float x0 = a[i], x1 = a[i+1], x2 = a[i+2], x3 = a[i+3];
        out[i]   = x0 >= 0 ? 1.0f / (1.0f + std::exp(-x0)) : std::exp(x0) / (1.0f + std::exp(x0));
        out[i+1] = x1 >= 0 ? 1.0f / (1.0f + std::exp(-x1)) : std::exp(x1) / (1.0f + std::exp(x1));
        out[i+2] = x2 >= 0 ? 1.0f / (1.0f + std::exp(-x2)) : std::exp(x2) / (1.0f + std::exp(x2));
        out[i+3] = x3 >= 0 ? 1.0f / (1.0f + std::exp(-x3)) : std::exp(x3) / (1.0f + std::exp(x3));
    }
    for (; i < n; ++i) {
        float x = a[i];
        out[i] = x >= 0 ? 1.0f / (1.0f + std::exp(-x)) : std::exp(x) / (1.0f + std::exp(x));
    }
}

template<> AG_INLINE void tanh<float>(const float* a, float* out, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        out[i]   = std::tanh(a[i]);
        out[i+1] = std::tanh(a[i+1]);
        out[i+2] = std::tanh(a[i+2]);
        out[i+3] = std::tanh(a[i+3]);
    }
    for (; i < n; ++i) out[i] = std::tanh(a[i]);
}

template<> AG_INLINE void log_forward<float>(const float* a, float* out, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        out[i]   = std::log(a[i]);
        out[i+1] = std::log(a[i+1]);
        out[i+2] = std::log(a[i+2]);
        out[i+3] = std::log(a[i+3]);
    }
    for (; i < n; ++i) out[i] = std::log(a[i]);
}

// =============================================================================
// NEON-OPTIMIZED CONVOLUTION KERNELS
// =============================================================================

/// NEON-optimized im2col for no-padding case (common in Atari CNNs)
AG_INLINE void im2col_neon(const float* im, int C, int H, int W, int kH, int kW,
                            int stride, int pad, int oH, int oW, float* col) {
    const int out_spatial = oH * oW;
    
    if (pad == 0) {
        for (int c_im = 0; c_im < C; ++c_im) {
            const float* im_c = im + c_im * H * W;
            for (int h_off = 0; h_off < kH; ++h_off) {
                for (int w_off = 0; w_off < kW; ++w_off) {
                    float* col_r = col + (c_im * kH * kW + h_off * kW + w_off) * out_spatial;
                    for (int oh = 0; oh < oH; ++oh) {
                        int ih = oh * stride + h_off;
                        const float* im_row = im_c + ih * W;
                        float* col_out = col_r + oh * oW;
                        
                        if (stride == 1) {
                            // Stride-1: use NEON memcpy
                            const float* src = im_row + w_off;
                            int ow = 0;
                            for (; ow + 16 <= oW; ow += 16) {
                                vst1q_f32(col_out + ow,      vld1q_f32(src + ow));
                                vst1q_f32(col_out + ow + 4,  vld1q_f32(src + ow + 4));
                                vst1q_f32(col_out + ow + 8,  vld1q_f32(src + ow + 8));
                                vst1q_f32(col_out + ow + 12, vld1q_f32(src + ow + 12));
                            }
                            for (; ow + 4 <= oW; ow += 4) {
                                vst1q_f32(col_out + ow, vld1q_f32(src + ow));
                            }
                            for (; ow < oW; ++ow) {
                                col_out[ow] = src[ow];
                            }
                        } else if (stride == 2) {
                            // Stride-2: gather with NEON (very common in CNNs)
                            int ow = 0;
                            for (; ow + 4 <= oW; ow += 4) {
                                int iw0 = ow * 2 + w_off;
                                // Gather 4 elements with stride 2
                                float32x4_t v = {im_row[iw0], im_row[iw0+2], im_row[iw0+4], im_row[iw0+6]};
                                vst1q_f32(col_out + ow, v);
                            }
                            for (; ow < oW; ++ow) {
                                col_out[ow] = im_row[ow * stride + w_off];
                            }
                        } else if (stride == 4) {
                            // Stride-4: gather with NEON
                            int ow = 0;
                            for (; ow + 4 <= oW; ow += 4) {
                                int iw0 = ow * 4 + w_off;
                                float32x4_t v = {im_row[iw0], im_row[iw0+4], im_row[iw0+8], im_row[iw0+12]};
                                vst1q_f32(col_out + ow, v);
                            }
                            for (; ow < oW; ++ow) {
                                col_out[ow] = im_row[ow * stride + w_off];
                            }
                        } else if (stride == 5) {
                            // Stride-5: common in first Atari conv layer
                            int ow = 0;
                            for (; ow + 4 <= oW; ow += 4) {
                                int iw0 = ow * 5 + w_off;
                                float32x4_t v = {im_row[iw0], im_row[iw0+5], im_row[iw0+10], im_row[iw0+15]};
                                vst1q_f32(col_out + ow, v);
                            }
                            for (; ow < oW; ++ow) {
                                col_out[ow] = im_row[ow * stride + w_off];
                            }
                        } else if (stride == 3) {
                            // Stride-3: second Atari conv layer
                            int ow = 0;
                            for (; ow + 4 <= oW; ow += 4) {
                                int iw0 = ow * 3 + w_off;
                                float32x4_t v = {im_row[iw0], im_row[iw0+3], im_row[iw0+6], im_row[iw0+9]};
                                vst1q_f32(col_out + ow, v);
                            }
                            for (; ow < oW; ++ow) {
                                col_out[ow] = im_row[ow * stride + w_off];
                            }
                        } else {
                            // General stride
                            for (int ow = 0; ow < oW; ++ow) {
                                col_out[ow] = im_row[ow * stride + w_off];
                            }
                        }
                    }
                }
            }
        }
    } else {
        // General case with padding - use scalar fallback
        for (int c = 0; c < C * kH * kW; ++c) {
            int w_off = c % kW, h_off = (c / kW) % kH, c_im = c / (kH * kW);
            const float* im_c = im + c_im * H * W;
            float* col_r = col + c * out_spatial;
            for (int oh = 0; oh < oH; ++oh) {
                int ih = oh * stride - pad + h_off;
                float* col_out = col_r + oh * oW;
                if (ih < 0 || ih >= H) {
                    std::memset(col_out, 0, oW * sizeof(float));
                } else {
                    const float* im_row = im_c + ih * W;
                    for (int ow = 0; ow < oW; ++ow) {
                        int iw = ow * stride - pad + w_off;
                        col_out[ow] = (iw >= 0 && iw < W) ? im_row[iw] : 0;
                    }
                }
            }
        }
    }
}

/// NEON-optimized col2im
AG_INLINE void col2im_neon(const float* col, int C, int H, int W, int kH, int kW,
                            int stride, int pad, int oH, int oW, float* im) {
    std::memset(im, 0, C * H * W * sizeof(float));
    const int out_spatial = oH * oW;
    
    if (pad == 0) {
        for (int c_im = 0; c_im < C; ++c_im) {
            float* im_c = im + c_im * H * W;
            for (int h_off = 0; h_off < kH; ++h_off) {
                for (int w_off = 0; w_off < kW; ++w_off) {
                    const float* col_r = col + (c_im * kH * kW + h_off * kW + w_off) * out_spatial;
                    for (int oh = 0; oh < oH; ++oh) {
                        int ih = oh * stride + h_off;
                        float* im_row = im_c + ih * W;
                        const float* col_in = col_r + oh * oW;
                        
                        if (stride == 1) {
                            // Stride-1: use NEON accumulation
                            float* dst = im_row + w_off;
                            int ow = 0;
                            for (; ow + 16 <= oW; ow += 16) {
                                vst1q_f32(dst + ow,      vaddq_f32(vld1q_f32(dst + ow),      vld1q_f32(col_in + ow)));
                                vst1q_f32(dst + ow + 4,  vaddq_f32(vld1q_f32(dst + ow + 4),  vld1q_f32(col_in + ow + 4)));
                                vst1q_f32(dst + ow + 8,  vaddq_f32(vld1q_f32(dst + ow + 8),  vld1q_f32(col_in + ow + 8)));
                                vst1q_f32(dst + ow + 12, vaddq_f32(vld1q_f32(dst + ow + 12), vld1q_f32(col_in + ow + 12)));
                            }
                            for (; ow + 4 <= oW; ow += 4) {
                                vst1q_f32(dst + ow, vaddq_f32(vld1q_f32(dst + ow), vld1q_f32(col_in + ow)));
                            }
                            for (; ow < oW; ++ow) {
                                dst[ow] += col_in[ow];
                            }
                        } else {
                            // Strided scatter - must be scalar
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
            float* im_c = im + c_im * H * W;
            const float* col_r = col + c * out_spatial;
            for (int oh = 0; oh < oH; ++oh) {
                int ih = oh * stride - pad + h_off;
                if (ih < 0 || ih >= H) continue;
                float* im_row = im_c + ih * W;
                const float* col_in = col_r + oh * oW;
                for (int ow = 0; ow < oW; ++ow) {
                    int iw = ow * stride - pad + w_off;
                    if (iw >= 0 && iw < W) im_row[iw] += col_in[ow];
                }
            }
        }
    }
}

/// NEON-optimized convolution forward
/// Uses im2col + optimized GEMM
AG_INLINE void conv2d_forward_neon(const float* input, const float* kernel, float* output, float* col,
                                    int C, int H, int W, int OC, int kH, int kW,
                                    int stride, int pad, int oH, int oW) {
    int col_size = C * kH * kW;
    int out_spatial = oH * oW;
    
    // Transform input to column matrix
    im2col_neon(input, C, H, W, kH, kW, stride, pad, oH, oW, col);
    
    // GEMM: output = kernel @ col  -> (OC, col_size) @ (col_size, out_spatial) = (OC, out_spatial)
    // Use cache-blocked NEON matmul
    matmul_neon(kernel, col, output, OC, col_size, out_spatial);
}

/// NEON-optimized convolution backward
AG_INLINE void conv2d_backward_neon(const float* input, const float* kernel, const float* grad_out,
                                     float* grad_input, float* grad_kernel, float* col,
                                     int C, int H, int W, int OC, int kH, int kW,
                                     int stride, int pad, int oH, int oW) {
    int col_size = C * kH * kW;
    int out_spatial = oH * oW;
    
    // Recompute col from input (needed for weight gradient)
    im2col_neon(input, C, H, W, kH, kW, stride, pad, oH, oW, col);
    
    // grad_kernel += grad_out @ col^T
    // (OC, out_spatial) @ (out_spatial, col_size) = (OC, col_size)
    // Optimized: compute as dot products with NEON
    for (int oc = 0; oc < OC; ++oc) {
        const float* go = grad_out + oc * out_spatial;
        float* gk = grad_kernel + oc * col_size;
        
        // Process 4 kernel elements at a time when possible
        int k = 0;
        for (; k + 4 <= col_size; k += 4) {
            // Four dot products in parallel
            float32x4_t sum0 = vdupq_n_f32(0);
            float32x4_t sum1 = vdupq_n_f32(0);
            float32x4_t sum2 = vdupq_n_f32(0);
            float32x4_t sum3 = vdupq_n_f32(0);
            
            const float* col0 = col + (k + 0) * out_spatial;
            const float* col1 = col + (k + 1) * out_spatial;
            const float* col2 = col + (k + 2) * out_spatial;
            const float* col3 = col + (k + 3) * out_spatial;
            
            int j = 0;
            for (; j + 4 <= out_spatial; j += 4) {
                float32x4_t vg = vld1q_f32(go + j);
                sum0 = vfmaq_f32(sum0, vg, vld1q_f32(col0 + j));
                sum1 = vfmaq_f32(sum1, vg, vld1q_f32(col1 + j));
                sum2 = vfmaq_f32(sum2, vg, vld1q_f32(col2 + j));
                sum3 = vfmaq_f32(sum3, vg, vld1q_f32(col3 + j));
            }
            
            float s0 = vaddvq_f32(sum0);
            float s1 = vaddvq_f32(sum1);
            float s2 = vaddvq_f32(sum2);
            float s3 = vaddvq_f32(sum3);
            
            // Handle remainder
            for (; j < out_spatial; ++j) {
                float g = go[j];
                s0 += g * col0[j];
                s1 += g * col1[j];
                s2 += g * col2[j];
                s3 += g * col3[j];
            }
            
            gk[k + 0] += s0;
            gk[k + 1] += s1;
            gk[k + 2] += s2;
            gk[k + 3] += s3;
        }
        
        // Handle remaining kernel elements
        for (; k < col_size; ++k) {
            gk[k] += dot<float>(go, col + k * out_spatial, out_spatial);
        }
    }
    
    // grad_col = kernel^T @ grad_out
    // (col_size, OC) @ (OC, out_spatial) = (col_size, out_spatial)
    std::memset(col, 0, col_size * out_spatial * sizeof(float));
    
    for (int k = 0; k < col_size; ++k) {
        float* col_row = col + k * out_spatial;
        for (int oc = 0; oc < OC; ++oc) {
            float w = kernel[oc * col_size + k];
            float32x4_t vw = vdupq_n_f32(w);
            const float* go = grad_out + oc * out_spatial;
            
            int j = 0;
            for (; j + 16 <= out_spatial; j += 16) {
                vst1q_f32(col_row + j,      vfmaq_f32(vld1q_f32(col_row + j),      vld1q_f32(go + j),      vw));
                vst1q_f32(col_row + j + 4,  vfmaq_f32(vld1q_f32(col_row + j + 4),  vld1q_f32(go + j + 4),  vw));
                vst1q_f32(col_row + j + 8,  vfmaq_f32(vld1q_f32(col_row + j + 8),  vld1q_f32(go + j + 8),  vw));
                vst1q_f32(col_row + j + 12, vfmaq_f32(vld1q_f32(col_row + j + 12), vld1q_f32(go + j + 12), vw));
            }
            for (; j + 4 <= out_spatial; j += 4) {
                vst1q_f32(col_row + j, vfmaq_f32(vld1q_f32(col_row + j), vld1q_f32(go + j), vw));
            }
            for (; j < out_spatial; ++j) {
                col_row[j] += w * go[j];
            }
        }
    }
    
    // grad_input = col2im(grad_col)
    col2im_neon(col, C, H, W, kH, kW, stride, pad, oH, oW, grad_input);
}

// =============================================================================
// LAYERNORM - NEON optimized (16-way vectorized)
// =============================================================================

template<> AG_INLINE void layernorm_forward<float>(const float* x, float* out, size_t n, float eps) {
    if (AG_UNLIKELY(n == 0)) return;
    
    // Pass 1: compute mean using NEON sum
    float mean = sum<float>(x, n) / n;
    float32x4_t vmean = vdupq_n_f32(mean);
    
    // Pass 2: compute variance with NEON
    float32x4_t vvar = vdupq_n_f32(0);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(x+i),    vmean);
        float32x4_t d1 = vsubq_f32(vld1q_f32(x+i+4),  vmean);
        float32x4_t d2 = vsubq_f32(vld1q_f32(x+i+8),  vmean);
        float32x4_t d3 = vsubq_f32(vld1q_f32(x+i+12), vmean);
        vvar = vfmaq_f32(vvar, d0, d0);
        vvar = vfmaq_f32(vvar, d1, d1);
        vvar = vfmaq_f32(vvar, d2, d2);
        vvar = vfmaq_f32(vvar, d3, d3);
    }
    for (; i + 4 <= n; i += 4) {
        float32x4_t d = vsubq_f32(vld1q_f32(x+i), vmean);
        vvar = vfmaq_f32(vvar, d, d);
    }
    float var = vaddvq_f32(vvar);
    for (; i < n; ++i) { float d = x[i] - mean; var += d * d; }
    
    float inv_std = 1.0f / std::sqrt(var / n + eps);
    float32x4_t vinv_std = vdupq_n_f32(inv_std);
    
    // Pass 3: normalize with NEON
    i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(out+i,    vmulq_f32(vsubq_f32(vld1q_f32(x+i),    vmean), vinv_std));
        vst1q_f32(out+i+4,  vmulq_f32(vsubq_f32(vld1q_f32(x+i+4),  vmean), vinv_std));
        vst1q_f32(out+i+8,  vmulq_f32(vsubq_f32(vld1q_f32(x+i+8),  vmean), vinv_std));
        vst1q_f32(out+i+12, vmulq_f32(vsubq_f32(vld1q_f32(x+i+12), vmean), vinv_std));
    }
    for (; i + 4 <= n; i += 4)
        vst1q_f32(out+i, vmulq_f32(vsubq_f32(vld1q_f32(x+i), vmean), vinv_std));
    for (; i < n; ++i) 
        out[i] = (x[i] - mean) * inv_std;
}

template<> AG_INLINE void layernorm_backward<float>(const float* x, const float* grad_y, 
                                                     float* grad_x, size_t n, float eps) {
    if (AG_UNLIKELY(n == 0)) return;
    
    // Compute mean
    float mean = sum<float>(x, n) / n;
    float32x4_t vmean = vdupq_n_f32(mean);
    
    // Compute variance
    float32x4_t vvar = vdupq_n_f32(0);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(x+i),    vmean);
        float32x4_t d1 = vsubq_f32(vld1q_f32(x+i+4),  vmean);
        float32x4_t d2 = vsubq_f32(vld1q_f32(x+i+8),  vmean);
        float32x4_t d3 = vsubq_f32(vld1q_f32(x+i+12), vmean);
        vvar = vfmaq_f32(vvar, d0, d0);
        vvar = vfmaq_f32(vvar, d1, d1);
        vvar = vfmaq_f32(vvar, d2, d2);
        vvar = vfmaq_f32(vvar, d3, d3);
    }
    for (; i + 4 <= n; i += 4) {
        float32x4_t d = vsubq_f32(vld1q_f32(x+i), vmean);
        vvar = vfmaq_f32(vvar, d, d);
    }
    float var = vaddvq_f32(vvar);
    for (; i < n; ++i) { float d = x[i] - mean; var += d * d; }
    
    float inv_std = 1.0f / std::sqrt(var / n + eps);
    float32x4_t vinv_std = vdupq_n_f32(inv_std);
    
    // Compute sum_dy and sum_dy_xh with NEON
    float32x4_t vsum_dy = vdupq_n_f32(0);
    float32x4_t vsum_dy_xh = vdupq_n_f32(0);
    i = 0;
    for (; i + 16 <= n; i += 16) {
        float32x4_t dy0 = vld1q_f32(grad_y+i),    dy1 = vld1q_f32(grad_y+i+4);
        float32x4_t dy2 = vld1q_f32(grad_y+i+8),  dy3 = vld1q_f32(grad_y+i+12);
        float32x4_t xh0 = vmulq_f32(vsubq_f32(vld1q_f32(x+i),    vmean), vinv_std);
        float32x4_t xh1 = vmulq_f32(vsubq_f32(vld1q_f32(x+i+4),  vmean), vinv_std);
        float32x4_t xh2 = vmulq_f32(vsubq_f32(vld1q_f32(x+i+8),  vmean), vinv_std);
        float32x4_t xh3 = vmulq_f32(vsubq_f32(vld1q_f32(x+i+12), vmean), vinv_std);
        vsum_dy = vaddq_f32(vsum_dy, vaddq_f32(vaddq_f32(dy0, dy1), vaddq_f32(dy2, dy3)));
        vsum_dy_xh = vfmaq_f32(vsum_dy_xh, dy0, xh0);
        vsum_dy_xh = vfmaq_f32(vsum_dy_xh, dy1, xh1);
        vsum_dy_xh = vfmaq_f32(vsum_dy_xh, dy2, xh2);
        vsum_dy_xh = vfmaq_f32(vsum_dy_xh, dy3, xh3);
    }
    for (; i + 4 <= n; i += 4) {
        float32x4_t dy = vld1q_f32(grad_y+i);
        float32x4_t xh = vmulq_f32(vsubq_f32(vld1q_f32(x+i), vmean), vinv_std);
        vsum_dy = vaddq_f32(vsum_dy, dy);
        vsum_dy_xh = vfmaq_f32(vsum_dy_xh, dy, xh);
    }
    float sum_dy = vaddvq_f32(vsum_dy);
    float sum_dy_xh = vaddvq_f32(vsum_dy_xh);
    for (; i < n; ++i) {
        float x_hat = (x[i] - mean) * inv_std;
        sum_dy += grad_y[i];
        sum_dy_xh += grad_y[i] * x_hat;
    }
    
    // Compute grad_x with NEON
    float inv_n = 1.0f / n;
    float32x4_t vsum_dy_invn = vdupq_n_f32(sum_dy * inv_n);
    float32x4_t vsum_dy_xh_invn = vdupq_n_f32(sum_dy_xh * inv_n);
    i = 0;
    for (; i + 16 <= n; i += 16) {
        float32x4_t dy0 = vld1q_f32(grad_y+i),    dy1 = vld1q_f32(grad_y+i+4);
        float32x4_t dy2 = vld1q_f32(grad_y+i+8),  dy3 = vld1q_f32(grad_y+i+12);
        float32x4_t xh0 = vmulq_f32(vsubq_f32(vld1q_f32(x+i),    vmean), vinv_std);
        float32x4_t xh1 = vmulq_f32(vsubq_f32(vld1q_f32(x+i+4),  vmean), vinv_std);
        float32x4_t xh2 = vmulq_f32(vsubq_f32(vld1q_f32(x+i+8),  vmean), vinv_std);
        float32x4_t xh3 = vmulq_f32(vsubq_f32(vld1q_f32(x+i+12), vmean), vinv_std);
        float32x4_t dx0 = vmulq_f32(vinv_std, vsubq_f32(vsubq_f32(dy0, vsum_dy_invn), vmulq_f32(xh0, vsum_dy_xh_invn)));
        float32x4_t dx1 = vmulq_f32(vinv_std, vsubq_f32(vsubq_f32(dy1, vsum_dy_invn), vmulq_f32(xh1, vsum_dy_xh_invn)));
        float32x4_t dx2 = vmulq_f32(vinv_std, vsubq_f32(vsubq_f32(dy2, vsum_dy_invn), vmulq_f32(xh2, vsum_dy_xh_invn)));
        float32x4_t dx3 = vmulq_f32(vinv_std, vsubq_f32(vsubq_f32(dy3, vsum_dy_invn), vmulq_f32(xh3, vsum_dy_xh_invn)));
        vst1q_f32(grad_x+i,    vaddq_f32(vld1q_f32(grad_x+i),    dx0));
        vst1q_f32(grad_x+i+4,  vaddq_f32(vld1q_f32(grad_x+i+4),  dx1));
        vst1q_f32(grad_x+i+8,  vaddq_f32(vld1q_f32(grad_x+i+8),  dx2));
        vst1q_f32(grad_x+i+12, vaddq_f32(vld1q_f32(grad_x+i+12), dx3));
    }
    for (; i + 4 <= n; i += 4) {
        float32x4_t dy = vld1q_f32(grad_y+i);
        float32x4_t xh = vmulq_f32(vsubq_f32(vld1q_f32(x+i), vmean), vinv_std);
        float32x4_t dx = vmulq_f32(vinv_std, vsubq_f32(vsubq_f32(dy, vsum_dy_invn), vmulq_f32(xh, vsum_dy_xh_invn)));
        vst1q_f32(grad_x+i, vaddq_f32(vld1q_f32(grad_x+i), dx));
    }
    for (; i < n; ++i) {
        float x_hat = (x[i] - mean) * inv_std;
        grad_x[i] += inv_std * (grad_y[i] - sum_dy * inv_n - x_hat * sum_dy_xh * inv_n);
    }
}

}} // namespace ag::simd
