/**
 * @file initialize.h
 * @brief Weight initialization for neural networks.
 * 
 * Provides initialization methods for streaming deep RL:
 * - LeCun: scale = sqrt(1 / fan_in), standard for self-normalizing networks
 * - Sparse: LeCun with random sparsity, used for streaming deep RL
 * 
 * @example
 *   auto w = ag::lecun_init(784, 128);              // Dense layer
 *   auto w_sparse = ag::sparse_init(784, 128, 0.9); // 90% zeros
 */

#pragma once
#include "matrix.h"
#include <random>
#include <algorithm>

namespace ag {

/// LeCun initialization: scale = sqrt(1 / fan_in)
inline Matrix lecun_init(int fan_in, int fan_out) {
    if (fan_in <= 0 || fan_out <= 0) {
        throw std::invalid_argument("Fan dimensions must be positive");
    }
    Float scale = std::sqrt(Float(1) / Float(fan_in));
    return Matrix::Random(fan_in, fan_out) * scale;
}

/// Sparse initialization: LeCun with (sparsity * fan_in) weights zeroed per column
inline Matrix sparse_init(int fan_in, int fan_out, Float sparsity) {
    if (fan_in <= 0 || fan_out <= 0) {
        throw std::invalid_argument("Fan dimensions must be positive");
    }
    if (sparsity < 0.0 || sparsity > 1.0) {
        throw std::invalid_argument("Sparsity must be in [0, 1]");
    }

    ag::Float inv_fan_in = ag::Float(1) / ag::Float(fan_in);
    ag::Float scale = std::sqrt(inv_fan_in);
    ag::Matrix tensor = ag::Matrix::Random(fan_in, fan_out) * scale;
    int num_zeros = static_cast<int>(std::ceil(sparsity * fan_in));
    auto& gen = ag::get_default_generator();
    for (int col_idx = 0; col_idx < fan_out; ++col_idx) {
        std::vector<int> row_indices(fan_in);
        for (int i = 0; i < fan_in; ++i) {
            row_indices[i] = i;
        }
        std::shuffle(row_indices.begin(), row_indices.end(), gen);
        for (int i = 0; i < num_zeros; ++i) {
            tensor(row_indices[i], col_idx) = 0;
        }
    }
    return tensor;
}

/// Sparse initialization for Conv2D (4D tensors: out_ch, in_ch, kH, kW)
inline Matrix sparse_init_conv2d(int out_channels, int in_channels, int kernel_h, int kernel_w, Float sparsity) {
    if (out_channels <= 0 || in_channels <= 0 || kernel_h <= 0 || kernel_w <= 0) {
        throw std::invalid_argument("Conv2D dimensions must be positive");
    }
    if (sparsity < 0.0 || sparsity > 1.0) {
        throw std::invalid_argument("Sparsity must be in [0, 1]");
    }

    int fan_in = in_channels * kernel_h * kernel_w;
    ag::Float inv_fan_in = ag::Float(1) / ag::Float(fan_in);
    ag::Float scale = std::sqrt(inv_fan_in);
    
    ag::Matrix tensor = ag::Matrix::Random(ag::Matrix::Shape{out_channels, in_channels, kernel_h, kernel_w}) * scale;
    int num_zeros = static_cast<int>(std::ceil(sparsity * fan_in));
    auto& gen = ag::get_default_generator();
    
    // Apply sparsity per output channel
    for (int out_ch = 0; out_ch < out_channels; ++out_ch) {
        // Create shuffled indices for this output channel
        std::vector<int> indices(fan_in);
        for (int i = 0; i < fan_in; ++i) {
            indices[i] = i;
        }
        std::shuffle(indices.begin(), indices.end(), gen);
        
        // Zero out the first num_zeros elements
        for (int i = 0; i < num_zeros; ++i) {
            int idx = indices[i];
            int in_ch = idx / (kernel_h * kernel_w);
            int spatial_idx = idx % (kernel_h * kernel_w);
            int h = spatial_idx / kernel_w;
            int w = spatial_idx % kernel_w;
            tensor(out_ch, in_ch, h, w) = 0;
        }
    }
    
    return tensor;
}

} // namespace ag