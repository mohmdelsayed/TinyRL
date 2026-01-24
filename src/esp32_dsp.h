#pragma once
/**
 * @file esp32_dsp.h
 * @brief ESP32-S3 optimized kernel implementations.
 *
 * This file provides hand-tuned implementations for ESP32-S3's dual-core
 * Xtensa LX7 with FPU. Optimizations:
 * - 4-way loop unrolling matching L1 cache line size (32KB)
 * - Minimal register spills, cache-friendly access patterns
 * - Same API as simd.h (drop-in via template specialization)
 * 
 * DESIGN:
 * - Template specializations override generic simd:: functions
 * - 4-way unrolling optimal for ESP32's cache architecture
 * - No NEON intrinsics - pure scalar with ILP
 * 
 * INCLUDED BY: simd.h (when AG_PLATFORM_ESP32 is defined)
 */

#if !defined(AG_PLATFORM_ESP32)
#error "esp32_dsp.h should only be included when AG_PLATFORM_ESP32 is defined"
#endif

#include <cstddef>
#include <cmath>
#include <algorithm>
#include <cstring>
#include "dtype.h"
#include "kernel_ops.h"

// ESP32-specific attributes
#define AG_ESP32_INLINE __attribute__((always_inline)) inline

namespace ag { namespace simd {

// =============================================================================
// BINARY OPERATIONS - 4-way unrolled for ESP32 cache
// =============================================================================

template<> AG_ESP32_INLINE void add<Float>(const Float* a, const Float* b, Float* out, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        out[i]   = a[i]   + b[i];
        out[i+1] = a[i+1] + b[i+1];
        out[i+2] = a[i+2] + b[i+2];
        out[i+3] = a[i+3] + b[i+3];
    }
    for (; i < n; ++i) out[i] = a[i] + b[i];
}

template<> AG_ESP32_INLINE void sub<Float>(const Float* a, const Float* b, Float* out, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        out[i]   = a[i]   - b[i];
        out[i+1] = a[i+1] - b[i+1];
        out[i+2] = a[i+2] - b[i+2];
        out[i+3] = a[i+3] - b[i+3];
    }
    for (; i < n; ++i) out[i] = a[i] - b[i];
}

template<> AG_ESP32_INLINE void mul<Float>(const Float* a, const Float* b, Float* out, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        out[i]   = a[i]   * b[i];
        out[i+1] = a[i+1] * b[i+1];
        out[i+2] = a[i+2] * b[i+2];
        out[i+3] = a[i+3] * b[i+3];
    }
    for (; i < n; ++i) out[i] = a[i] * b[i];
}

template<> AG_ESP32_INLINE void div<Float>(const Float* a, const Float* b, Float* out, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        out[i]   = a[i]   / b[i];
        out[i+1] = a[i+1] / b[i+1];
        out[i+2] = a[i+2] / b[i+2];
        out[i+3] = a[i+3] / b[i+3];
    }
    for (; i < n; ++i) out[i] = a[i] / b[i];
}

template<> AG_ESP32_INLINE void mul_scalar<Float>(const Float* a, Float s, Float* out, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        out[i]   = a[i]   * s;
        out[i+1] = a[i+1] * s;
        out[i+2] = a[i+2] * s;
        out[i+3] = a[i+3] * s;
    }
    for (; i < n; ++i) out[i] = a[i] * s;
}

// =============================================================================
// ACCUMULATION OPERATIONS - Critical for gradients
// =============================================================================

template<> AG_ESP32_INLINE void acc_add<Float>(const Float* src, Float* dst, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        dst[i]   += src[i];
        dst[i+1] += src[i+1];
        dst[i+2] += src[i+2];
        dst[i+3] += src[i+3];
    }
    for (; i < n; ++i) dst[i] += src[i];
}

template<> AG_ESP32_INLINE void acc_sub<Float>(const Float* src, Float* dst, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        dst[i]   -= src[i];
        dst[i+1] -= src[i+1];
        dst[i+2] -= src[i+2];
        dst[i+3] -= src[i+3];
    }
    for (; i < n; ++i) dst[i] -= src[i];
}

template<> AG_ESP32_INLINE void acc_mul<Float>(const Float* a, const Float* b, Float* dst, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        dst[i]   += a[i]   * b[i];
        dst[i+1] += a[i+1] * b[i+1];
        dst[i+2] += a[i+2] * b[i+2];
        dst[i+3] += a[i+3] * b[i+3];
    }
    for (; i < n; ++i) dst[i] += a[i] * b[i];
}

template<> AG_ESP32_INLINE void fma_scalar<Float>(const Float* a, Float s, Float* out, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        out[i]   += a[i]   * s;
        out[i+1] += a[i+1] * s;
        out[i+2] += a[i+2] * s;
        out[i+3] += a[i+3] * s;
    }
    for (; i < n; ++i) out[i] += a[i] * s;
}

// =============================================================================
// REDUCTIONS - 4-way parallel accumulation
// =============================================================================

template<> AG_ESP32_INLINE Float sum<Float>(const Float* a, size_t n) {
    Float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i]; s1 += a[i+1]; s2 += a[i+2]; s3 += a[i+3];
    }
    Float s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) s += a[i];
    return s;
}

template<> AG_ESP32_INLINE Float dot<Float>(const Float* a, const Float* b, size_t n) {
    Float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i]*b[i]; s1 += a[i+1]*b[i+1]; 
        s2 += a[i+2]*b[i+2]; s3 += a[i+3]*b[i+3];
    }
    Float s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

// =============================================================================
// ACTIVATIONS
// =============================================================================

template<> AG_ESP32_INLINE void relu<Float>(const Float* a, Float* out, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        out[i]   = a[i]   > 0 ? a[i]   : 0;
        out[i+1] = a[i+1] > 0 ? a[i+1] : 0;
        out[i+2] = a[i+2] > 0 ? a[i+2] : 0;
        out[i+3] = a[i+3] > 0 ? a[i+3] : 0;
    }
    for (; i < n; ++i) out[i] = a[i] > 0 ? a[i] : 0;
}

template<> AG_ESP32_INLINE void relu_backward_acc<Float>(const Float* x, const Float* grad, Float* out, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        out[i]   += x[i]   > 0 ? grad[i]   : 0;
        out[i+1] += x[i+1] > 0 ? grad[i+1] : 0;
        out[i+2] += x[i+2] > 0 ? grad[i+2] : 0;
        out[i+3] += x[i+3] > 0 ? grad[i+3] : 0;
    }
    for (; i < n; ++i) out[i] += x[i] > 0 ? grad[i] : 0;
}

template<> AG_ESP32_INLINE void leaky_relu<Float>(const Float* a, Float slope, Float* out, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        out[i]   = a[i]   > 0 ? a[i]   : slope * a[i];
        out[i+1] = a[i+1] > 0 ? a[i+1] : slope * a[i+1];
        out[i+2] = a[i+2] > 0 ? a[i+2] : slope * a[i+2];
        out[i+3] = a[i+3] > 0 ? a[i+3] : slope * a[i+3];
    }
    for (; i < n; ++i) out[i] = a[i] > 0 ? a[i] : slope * a[i];
}

template<> AG_ESP32_INLINE void leaky_relu_backward_acc<Float>(const Float* x, const Float* grad, Float slope, Float* out, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        out[i]   += x[i]   > 0 ? grad[i]   : slope * grad[i];
        out[i+1] += x[i+1] > 0 ? grad[i+1] : slope * grad[i+1];
        out[i+2] += x[i+2] > 0 ? grad[i+2] : slope * grad[i+2];
        out[i+3] += x[i+3] > 0 ? grad[i+3] : slope * grad[i+3];
    }
    for (; i < n; ++i) out[i] += x[i] > 0 ? grad[i] : slope * grad[i];
}

template<> AG_ESP32_INLINE void tanh<Float>(const Float* a, Float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) out[i] = std::tanh(a[i]);
}

template<> AG_ESP32_INLINE void tanh_backward_acc<Float>(const Float* y, const Float* grad, Float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) out[i] += kops::Tanh::backward(Float(0), y[i]) * grad[i];
}

template<> AG_ESP32_INLINE void sigmoid<Float>(const Float* a, Float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        Float x = a[i];
        out[i] = x >= 0 ? 1 / (1 + std::exp(-x)) : std::exp(x) / (1 + std::exp(x));
    }
}

template<> AG_ESP32_INLINE void sigmoid_backward_acc<Float>(const Float* y, const Float* grad, Float* out, size_t n) {
    for (size_t i = 0; i < n; ++i) out[i] += kops::Sigmoid::backward(Float(0), y[i]) * grad[i];
}

template<> AG_ESP32_INLINE void square<Float>(const Float* a, Float* out, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        out[i]   = a[i]   * a[i];
        out[i+1] = a[i+1] * a[i+1];
        out[i+2] = a[i+2] * a[i+2];
        out[i+3] = a[i+3] * a[i+3];
    }
    for (; i < n; ++i) out[i] = a[i] * a[i];
}

template<> AG_ESP32_INLINE void abs<Float>(const Float* a, Float* out, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        out[i]   = a[i]   < 0 ? -a[i]   : a[i];
        out[i+1] = a[i+1] < 0 ? -a[i+1] : a[i+1];
        out[i+2] = a[i+2] < 0 ? -a[i+2] : a[i+2];
        out[i+3] = a[i+3] < 0 ? -a[i+3] : a[i+3];
    }
    for (; i < n; ++i) out[i] = a[i] < 0 ? -a[i] : a[i];
}

template<> AG_ESP32_INLINE void softmax<Float>(const Float* a, Float* out, size_t n) {
    if (n == 0) return;
    Float max_val = a[0];
    for (size_t i = 1; i < n; ++i) if (a[i] > max_val) max_val = a[i];
    Float sum_exp = 0;
    for (size_t i = 0; i < n; ++i) {
        out[i] = std::exp(a[i] - max_val);
        sum_exp += out[i];
    }
    Float inv = 1 / sum_exp;
    mul_scalar(out, inv, out, n);
}

// =============================================================================
// MATRIX MULTIPLICATION - Cache-blocked for ESP32's 32KB L1
// =============================================================================

AG_ESP32_INLINE void matmul_esp32(const Float* A, const Float* B, Float* C, int M, int K, int N) {
    std::memset(C, 0, M * N * sizeof(Float));
    constexpr int BLOCK = 32;  // Optimized for ESP32 cache
    
    for (int i = 0; i < M; i += BLOCK) {
        for (int k = 0; k < K; k += BLOCK) {
            for (int j = 0; j < N; j += BLOCK) {
                int imax = std::min(i + BLOCK, M);
                int kmax = std::min(k + BLOCK, K);
                int jmax = std::min(j + BLOCK, N);
                
                for (int ii = i; ii < imax; ++ii) {
                    for (int kk = k; kk < kmax; ++kk) {
                        Float aik = A[ii * K + kk];
                        fma_scalar(B + kk * N + j, aik, C + ii * N + j, jmax - j);
                    }
                }
            }
        }
    }
}

// =============================================================================
// IM2COL / COL2IM - Convolution helpers (optimized for ESP32 cache)
// =============================================================================

AG_ESP32_INLINE void im2col_esp32(const Float* im, int C, int H, int W, int kH, int kW,
                                   int stride, int pad, int oH, int oW, Float* col) {
    const int out_spatial = oH * oW;
    
    // Fast path: no padding (common in Atari CNNs)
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
                        
                        // Stride-1: use memcpy for contiguous data
                        if (stride == 1) {
                            std::memcpy(col_out, im_row + w_off, oW * sizeof(Float));
                        }
                        // Stride-2: 2-way unroll for common pooling stride
                        else if (stride == 2) {
                            int ow = 0;
                            for (; ow + 2 <= oW; ow += 2) {
                                col_out[ow]   = im_row[ow * 2 + w_off];
                                col_out[ow+1] = im_row[(ow+1) * 2 + w_off];
                            }
                            for (; ow < oW; ++ow) col_out[ow] = im_row[ow * 2 + w_off];
                        }
                        // Stride-4: common DQN stride
                        else if (stride == 4) {
                            int ow = 0;
                            for (; ow + 4 <= oW; ow += 4) {
                                col_out[ow]   = im_row[ow * 4 + w_off];
                                col_out[ow+1] = im_row[(ow+1) * 4 + w_off];
                                col_out[ow+2] = im_row[(ow+2) * 4 + w_off];
                                col_out[ow+3] = im_row[(ow+3) * 4 + w_off];
                            }
                            for (; ow < oW; ++ow) col_out[ow] = im_row[ow * 4 + w_off];
                        }
                        // General stride
                        else {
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

AG_ESP32_INLINE void col2im_esp32(const Float* col, int C, int H, int W, int kH, int kW,
                                   int stride, int pad, int oH, int oW, Float* im) {
    std::memset(im, 0, C * H * W * sizeof(Float));
    for (int c = 0; c < C * kH * kW; ++c) {
        int w_off = c % kW, h_off = (c / kW) % kH, c_im = c / (kH * kW);
        Float* im_c = im + c_im * H * W;
        const Float* col_r = col + c * oH * oW;
        for (int oh = 0; oh < oH; ++oh) {
            int ih = oh * stride - pad + h_off;
            if (ih < 0 || ih >= H) continue;
            for (int ow = 0; ow < oW; ++ow) {
                int iw = ow * stride - pad + w_off;
                if (iw >= 0 && iw < W) im_c[ih * W + iw] += col_r[oh * oW + ow];
            }
        }
    }
}

// =============================================================================
// CONVOLUTION FORWARD & BACKWARD
// =============================================================================

AG_ESP32_INLINE void conv2d_forward_esp32(const Float* input, const Float* kernel, 
                                           Float* output, Float* col,
                                           int C, int H, int W, int OC, int kH, int kW,
                                           int stride, int pad, int oH, int oW) {
    int col_size = C * kH * kW;
    int out_spatial = oH * oW;
    im2col_esp32(input, C, H, W, kH, kW, stride, pad, oH, oW, col);
    // output = kernel @ col  (OC x col_size) @ (col_size x out_spatial)
    matmul_esp32(kernel, col, output, OC, col_size, out_spatial);
}

AG_ESP32_INLINE void conv2d_backward_esp32(const Float* input, const Float* kernel, 
                                            const Float* grad_out,
                                            Float* grad_input, Float* grad_kernel, Float* col,
                                            int C, int H, int W, int OC, int kH, int kW,
                                            int stride, int pad, int oH, int oW) {
    int col_size = C * kH * kW;
    int out_spatial = oH * oW;
    
    // Recompute col from input
    im2col_esp32(input, C, H, W, kH, kW, stride, pad, oH, oW, col);
    
    // grad_kernel += grad_out @ col^T
    for (int oc = 0; oc < OC; ++oc) {
        for (int k = 0; k < col_size; ++k) {
            Float sum = 0;
            const Float* go = grad_out + oc * out_spatial;
            const Float* c = col + k * out_spatial;
            // 4-way unroll for dot product
            size_t i = 0;
            Float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (; i + 4 <= (size_t)out_spatial; i += 4) {
                s0 += go[i] * c[i]; s1 += go[i+1] * c[i+1];
                s2 += go[i+2] * c[i+2]; s3 += go[i+3] * c[i+3];
            }
            sum = (s0 + s1) + (s2 + s3);
            for (; i < (size_t)out_spatial; ++i) sum += go[i] * c[i];
            grad_kernel[oc * col_size + k] += sum;
        }
    }
    
    // grad_col = kernel^T @ grad_out
    std::memset(col, 0, col_size * out_spatial * sizeof(Float));
    for (int k = 0; k < col_size; ++k) {
        for (int oc = 0; oc < OC; ++oc) {
            fma_scalar(grad_out + oc * out_spatial, kernel[oc * col_size + k],
                       col + k * out_spatial, out_spatial);
        }
    }
    
    // grad_input = col2im(grad_col)
    col2im_esp32(col, C, H, W, kH, kW, stride, pad, oH, oW, grad_input);
}

// =============================================================================
// POOLING OPERATIONS
// =============================================================================

AG_ESP32_INLINE void maxpool2d_channel_esp32(const Float* in, Float* out, 
                                              int H, int W, int pH, int pW,
                                              int sH, int sW, int oH, int oW) {
    for (int oh = 0; oh < oH; ++oh) {
        for (int ow = 0; ow < oW; ++ow) {
            Float m = -1e38f;  // Use small value for ESP32 (no numeric_limits)
            for (int ph = 0; ph < pH; ++ph) {
                for (int pw = 0; pw < pW; ++pw) {
                    int ih = oh * sH + ph, iw = ow * sW + pw;
                    if (ih < H && iw < W) m = std::max(m, in[ih * W + iw]);
                }
            }
            out[oh * oW + ow] = m;
        }
    }
}

AG_ESP32_INLINE void maxpool2d_backward_channel_esp32(const Float* in, const Float* out,
                                                       const Float* grad_out, Float* grad_in,
                                                       int H, int W, int pH, int pW,
                                                       int sH, int sW, int oH, int oW) {
    // grad_in should be zeroed before calling
    for (int oh = 0; oh < oH; ++oh) {
        for (int ow = 0; ow < oW; ++ow) {
            Float max_val = out[oh * oW + ow];
            Float g = grad_out[oh * oW + ow];
            for (int ph = 0; ph < pH; ++ph) {
                for (int pw = 0; pw < pW; ++pw) {
                    int ih = oh * sH + ph, iw = ow * sW + pw;
                    if (ih < H && iw < W && in[ih * W + iw] == max_val) {
                        grad_in[ih * W + iw] += g;
                    }
                }
            }
        }
    }
}

AG_ESP32_INLINE void avgpool2d_channel_esp32(const Float* in, Float* out,
                                              int H, int W, int pH, int pW,
                                              int sH, int sW, int oH, int oW) {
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
}

AG_ESP32_INLINE void avgpool2d_backward_channel_esp32(Float* grad_in, const Float* grad_out,
                                                       int H, int W, int pH, int pW,
                                                       int sH, int sW, int oH, int oW) {
    // grad_in should be zeroed before calling
    Float inv = Float(1) / (pH * pW);
    for (int oh = 0; oh < oH; ++oh) {
        for (int ow = 0; ow < oW; ++ow) {
            Float g = grad_out[oh * oW + ow] * inv;
            for (int ph = 0; ph < pH; ++ph) {
                for (int pw = 0; pw < pW; ++pw) {
                    int ih = oh * sH + ph, iw = ow * sW + pw;
                    if (ih < H && iw < W) grad_in[ih * W + iw] += g;
                }
            }
        }
    }
}

// =============================================================================
// LAYERNORM - ESP32 optimized (4-way unrolled for cache efficiency)
// =============================================================================

template<> AG_ESP32_INLINE void layernorm_forward<Float>(const Float* x, Float* out, size_t n, Float eps) {
    if (n == 0) return;
    
    // Pass 1: compute mean with 4-way accumulation
    Float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += x[i]; s1 += x[i+1]; s2 += x[i+2]; s3 += x[i+3];
    }
    Float mean = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) mean += x[i];
    mean /= n;
    
    // Pass 2: compute variance with 4-way accumulation
    s0 = s1 = s2 = s3 = 0;
    i = 0;
    for (; i + 4 <= n; i += 4) {
        Float d0 = x[i] - mean,   d1 = x[i+1] - mean;
        Float d2 = x[i+2] - mean, d3 = x[i+3] - mean;
        s0 += d0 * d0; s1 += d1 * d1; s2 += d2 * d2; s3 += d3 * d3;
    }
    Float var = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) { Float d = x[i] - mean; var += d * d; }
    
    Float inv_std = 1 / std::sqrt(var / n + eps);
    
    // Pass 3: normalize with 4-way unroll
    i = 0;
    for (; i + 4 <= n; i += 4) {
        out[i]   = (x[i]   - mean) * inv_std;
        out[i+1] = (x[i+1] - mean) * inv_std;
        out[i+2] = (x[i+2] - mean) * inv_std;
        out[i+3] = (x[i+3] - mean) * inv_std;
    }
    for (; i < n; ++i) 
        out[i] = (x[i] - mean) * inv_std;
}

template<> AG_ESP32_INLINE void layernorm_backward<Float>(const Float* x, const Float* grad_y,
                                                           Float* grad_x, size_t n, Float eps) {
    if (n == 0) return;
    
    // Compute mean
    Float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += x[i]; s1 += x[i+1]; s2 += x[i+2]; s3 += x[i+3];
    }
    Float mean = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) mean += x[i];
    mean /= n;
    
    // Compute variance
    s0 = s1 = s2 = s3 = 0;
    i = 0;
    for (; i + 4 <= n; i += 4) {
        Float d0 = x[i] - mean,   d1 = x[i+1] - mean;
        Float d2 = x[i+2] - mean, d3 = x[i+3] - mean;
        s0 += d0 * d0; s1 += d1 * d1; s2 += d2 * d2; s3 += d3 * d3;
    }
    Float var = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) { Float d = x[i] - mean; var += d * d; }
    
    Float inv_std = 1 / std::sqrt(var / n + eps);
    
    // Compute sum_dy and sum_dy_xh
    Float sum_dy = 0, sum_dy_xh = 0;
    Float sd0 = 0, sd1 = 0, sdx0 = 0, sdx1 = 0;
    i = 0;
    for (; i + 4 <= n; i += 4) {
        Float xh0 = (x[i]   - mean) * inv_std;
        Float xh1 = (x[i+1] - mean) * inv_std;
        Float xh2 = (x[i+2] - mean) * inv_std;
        Float xh3 = (x[i+3] - mean) * inv_std;
        sd0 += grad_y[i] + grad_y[i+1];
        sd1 += grad_y[i+2] + grad_y[i+3];
        sdx0 += grad_y[i] * xh0 + grad_y[i+1] * xh1;
        sdx1 += grad_y[i+2] * xh2 + grad_y[i+3] * xh3;
    }
    sum_dy = sd0 + sd1;
    sum_dy_xh = sdx0 + sdx1;
    for (; i < n; ++i) {
        Float x_hat = (x[i] - mean) * inv_std;
        sum_dy += grad_y[i];
        sum_dy_xh += grad_y[i] * x_hat;
    }
    
    // Compute grad_x
    Float inv_n = Float(1) / n;
    Float sum_dy_invn = sum_dy * inv_n;
    Float sum_dy_xh_invn = sum_dy_xh * inv_n;
    i = 0;
    for (; i + 4 <= n; i += 4) {
        Float xh0 = (x[i]   - mean) * inv_std;
        Float xh1 = (x[i+1] - mean) * inv_std;
        Float xh2 = (x[i+2] - mean) * inv_std;
        Float xh3 = (x[i+3] - mean) * inv_std;
        grad_x[i]   += inv_std * (grad_y[i]   - sum_dy_invn - xh0 * sum_dy_xh_invn);
        grad_x[i+1] += inv_std * (grad_y[i+1] - sum_dy_invn - xh1 * sum_dy_xh_invn);
        grad_x[i+2] += inv_std * (grad_y[i+2] - sum_dy_invn - xh2 * sum_dy_xh_invn);
        grad_x[i+3] += inv_std * (grad_y[i+3] - sum_dy_invn - xh3 * sum_dy_xh_invn);
    }
    for (; i < n; ++i) {
        Float x_hat = (x[i] - mean) * inv_std;
        grad_x[i] += inv_std * (grad_y[i] - sum_dy_invn - x_hat * sum_dy_xh_invn);
    }
}

}} // namespace ag::simd
