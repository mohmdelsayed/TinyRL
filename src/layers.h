/**
 * @file layers.h
 * @brief Neural network layers for TinyRL.
 * 
 * Provides PyTorch-style layers with automatic differentiation:
 * - Linear: Fully-connected / dense layer
 * - Conv2D: 2D convolution for image processing
 * - Activations: ReLU, LeakyReLU, Tanh, Sigmoid, Softmax, Softplus
 * - LayerNorm: Layer normalization
 * - Flatten: Reshape for CNN-to-MLP transition
 * 
 * @example
 *   nn::Linear fc(64, 32);       // 64 inputs, 32 outputs
 *   nn::Conv2D conv(3, 16, 3);   // 3 in channels, 16 out, 3x3 kernel
 *   auto y = fc.forward(x);
 */

#pragma once

#include "autograd.h"
#include "initialize.h"
#include "matrix.h"

namespace nn {

// =============================================================================
// Base Layer Interface
// =============================================================================

/// Abstract base class for all layers
class Layer {
public:
    virtual ~Layer() = default;
    
    /// Forward pass - must be implemented by subclasses
    virtual ag::Tensor forward(const ag::Tensor& input) = 0;
    
    /// Zero all parameter gradients
    virtual void zero_grad() {
        for (auto* param : get_parameters()) {
            if (param) param->zero_grad();
        }
    }
    
    /// Returns true if layer has trainable parameters
    virtual bool has_parameters() const { return false; }
    
    /// Get pointers to all trainable parameters
    virtual std::vector<ag::Tensor*> get_parameters() { return {}; }
};

// =============================================================================
// Linear (Fully Connected) Layer
// =============================================================================

/// Fully connected layer: y = x @ W + b
class Linear : public Layer {
public:
    /// LeCun-initialized linear layer
    Linear(int input_dim, int output_dim, bool requires_grad = true)
                : weights(ag::lecun_init(input_dim, output_dim), requires_grad, "W"),
                    bias(ag::Matrix::Zeros(1, output_dim), requires_grad, "b") {
        if (input_dim <= 0 || output_dim <= 0)
            throw std::invalid_argument("Linear dimensions must be positive");
    }
    
    /// Sparse-initialized linear layer (for large networks)
    Linear(int input_dim, int output_dim, ag::Float sparsity, bool requires_grad = true)
                : weights(ag::sparse_init(input_dim, output_dim, sparsity), requires_grad, "W"),
                    bias(ag::Matrix::Zeros(1, output_dim), requires_grad, "b") {
        if (input_dim <= 0 || output_dim <= 0)
            throw std::invalid_argument("Linear dimensions must be positive");
        if (sparsity < 0 || sparsity > 1)
            throw std::invalid_argument("Sparsity must be in [0, 1]");
    }

    ag::Tensor forward(const ag::Tensor& input) override {
        return input.matmul(weights) + bias;
    }

    bool has_parameters() const override { return true; }
    std::vector<ag::Tensor*> get_parameters() override { return {&weights, &bias}; }

    ag::Tensor weights, bias;
};

// =============================================================================
// Conv2D Layer
// =============================================================================

/// 2D Convolution: out = conv(input, weights) + bias
/// Input shape: (N, C_in, H, W), Output: (N, C_out, H', W')
class Conv2D : public Layer {
public:
    /// He-initialized Conv2D
    Conv2D(int in_ch, int out_ch, int kernel_size, int stride = 1, int pad = 0, 
           bool /*use_bias*/ = true, bool requires_grad = true)
                : weights(ag::Matrix::Random(ag::Matrix::Shape{out_ch, in_ch, kernel_size, kernel_size}) * 
                  std::sqrt(2.0f / (in_ch * kernel_size * kernel_size)), requires_grad, "W"),
                    bias(ag::Matrix::Zeros(1, out_ch), requires_grad, "b"),
          stride_(stride), pad_(pad), out_ch_(out_ch) {
        if (in_ch <= 0 || out_ch <= 0 || kernel_size <= 0)
            throw std::invalid_argument("Conv2D dimensions must be positive");
        if (stride <= 0)
            throw std::invalid_argument("Stride must be positive");
        if (pad < 0)
            throw std::invalid_argument("Padding must be non-negative");
    }

    /// Sparse-initialized Conv2D
    Conv2D(int in_ch, int out_ch, int kernel_size, int stride, int pad, ag::Float sparsity,
           bool /*use_bias*/ = true, bool requires_grad = true)
                : weights(ag::sparse_init_conv2d(out_ch, in_ch, kernel_size, kernel_size, sparsity), requires_grad, "W"),
                    bias(ag::Matrix::Zeros(1, out_ch), requires_grad, "b"),
          stride_(stride), pad_(pad), out_ch_(out_ch) {
        if (in_ch <= 0 || out_ch <= 0 || kernel_size <= 0)
            throw std::invalid_argument("Conv2D dimensions must be positive");
        if (sparsity < 0 || sparsity > 1)
            throw std::invalid_argument("Sparsity must be in [0, 1]");
    }

    ag::Tensor forward(const ag::Tensor& input) override {
        // im2col + GEMM convolution with autograd
        auto out = input.conv2d(weights, stride_, pad_);
        
        // Add bias using broadcast addition - now optimized for (N,C,H,W) + (1,C,1,1)
        return out + bias;
    }

    bool has_parameters() const override { return true; }
    std::vector<ag::Tensor*> get_parameters() override { return {&weights, &bias}; }

    ag::Tensor weights, bias;

private:
    int stride_, pad_, out_ch_;
};

// =============================================================================
// Activation Layers (Stateless)
// =============================================================================
class ReLU : public Layer {
public:
    ag::Tensor forward(const ag::Tensor& input) override { return ag::relu(input); }
};

class LeakyReLU : public Layer {
public:
    explicit LeakyReLU(ag::Float slope = 0.01f) : slope_(slope) {}
    ag::Tensor forward(const ag::Tensor& input) override { return ag::leaky_relu(input, slope_); }
private:
    ag::Float slope_;
};

class Tanh : public Layer {
public:
    ag::Tensor forward(const ag::Tensor& input) override { return ag::tanh(input); }
};

class Sigmoid : public Layer {
public:
    ag::Tensor forward(const ag::Tensor& input) override { return ag::sigmoid(input); }
};

class Softmax : public Layer {
public:
    explicit Softmax(int /*axis*/ = -1) {}
    ag::Tensor forward(const ag::Tensor& input) override { return ag::softmax(input); }
};

class Softplus : public Layer {
public:
    ag::Tensor forward(const ag::Tensor& input) override { return ag::softplus(input); }
};

// =============================================================================
// Shape Layers
// =============================================================================

/// Flatten tensor dimensions (keep batch, flatten rest)
class Flatten : public Layer {
public:
    explicit Flatten(int /*start*/ = 1, int /*end*/ = -1) {}
    ag::Tensor forward(const ag::Tensor& input) override { 
        // Flatten all dims except batch
        int batch = input.shape()[0];
        int rest = input.shape()[1] * input.shape()[2] * input.shape()[3];
        return input.reshape({batch, rest, 1, 1});
    }
};

// =============================================================================
// Normalization Layers
// =============================================================================

/// Layer Normalization: normalizes across entire input (no learnable parameters)
/// Matches PyTorch's F.layer_norm(input, input.size()) / nn.LayerNorm with affine=False
class LayerNorm : public Layer {
public:
    explicit LayerNorm(ag::Float eps = 1e-5f) : eps_(eps) {}

    ag::Tensor forward(const ag::Tensor& input) override {
        // Normalize over entire input, no gamma/beta
        return ag::layernorm(input, eps_);
    }

    bool has_parameters() const override { return false; }
    std::vector<ag::Tensor*> get_parameters() override { return {}; }

private:
    ag::Float eps_;
};

} // namespace nn