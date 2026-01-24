/**
 * @file optimizer.h
 * @brief Gradient descent optimizers for training.
 * 
 * Provides SGD and RMSProp optimizers with PyTorch-compatible API.
 * On ESP32-S3, uses optimized update kernels for 1.5-2x faster training.
 * 
 * @example
 *   ag::SGD opt(0.01);  // learning rate = 0.01
 *   opt.add_parameters(model.layers());
 *   // Training loop:
 *   opt.zero_grad();
 *   loss.backward();
 *   opt.step();
 */

#pragma once

#include "layers.h"
#include "simd.h"
#include <vector>
#include <cmath>

namespace ag {

/// Abstract optimizer base class
class Optimizer {
public:
    virtual ~Optimizer() = default;
    virtual void add_parameters(const std::vector<std::shared_ptr<nn::Layer>>& layers) = 0;
    virtual void step() = 0;
    virtual void zero_grad() = 0;
};

/// Stochastic Gradient Descent
/// On ESP32-S3, uses optimized SIMD update kernel
class SGD : public Optimizer {
public:
    explicit SGD(Float lr) : lr_(lr) {
        if (lr <= 0) throw std::invalid_argument("Learning rate must be positive");
    }

    void add_parameters(const std::vector<std::shared_ptr<nn::Layer>>& layers) override {
        for (const auto& layer : layers) {
            if (layer && layer->has_parameters()) {
                for (auto* p : layer->get_parameters()) {
                    if (p) params_.push_back(p);
                }
            }
        }
    }

    void step() override {
        for (auto* p : params_) {
            if (p && p->requires_grad()) {
#if defined(AG_ESP32_DSP)
                // Use ESP32-S3 optimized SGD update
                simd::sgd_update(p->value().data(),
                                p->grad().data(),
                                lr_,
                                p->value().size());
#else
                p->set_value(p->value() - p->grad() * lr_);
#endif
            }
        }
    }

    void zero_grad() override {
        for (auto* p : params_) if (p) p->zero_grad();
    }

private:
    Float lr_;
    std::vector<Tensor*> params_;
};

/// RMSProp optimizer
/// Maintains moving average of squared gradients to adapt learning rate per-parameter.
/// On ESP32-S3, uses optimized update kernels for faster training.
class RMSProp : public Optimizer {
public:
    explicit RMSProp(Float lr = 0.01f, Float alpha = 0.99f, Float eps = 1e-8f)
        : lr_(lr), alpha_(alpha), eps_(eps) {
        if (lr <= 0) throw std::invalid_argument("Learning rate must be positive");
        if (alpha <= 0 || alpha >= 1) throw std::invalid_argument("Alpha must be in (0, 1)");
    }

    void add_parameters(const std::vector<std::shared_ptr<nn::Layer>>& layers) override {
        for (const auto& layer : layers) {
            if (layer && layer->has_parameters()) {
                for (auto* p : layer->get_parameters()) {
                    if (p) {
                        params_.push_back(p);
                        v_.push_back(Matrix::Zeros(p->value().shape()));
                    }
                }
            }
        }
    }

    void step() override {
        for (size_t i = 0; i < params_.size(); ++i) {
            auto* p = params_[i];
            if (!p || !p->requires_grad()) continue;
            
            const size_t n = p->value().size();
            const Float* g = p->grad().data();
            Float* v = v_[i].data();
            
#if defined(AG_ESP32_DSP)
            // Use ESP32-S3 optimized RMSProp operations
            simd::rmsprop_update(v, g, alpha_, 1 - alpha_, n);
            simd::rmsprop_param_update(p->value().data(), g, v,
                                       lr_, eps_, n);
#else
            // Standard RMSProp implementation
            const Matrix& grad = p->grad();
            // v = alpha * v + (1 - alpha) * g^2
            v_[i] = v_[i] * alpha_ + grad.square() * (1 - alpha_);
            
            // Update: p = p - lr * g / (sqrt(v) + eps)
            p->set_value(p->value() - (grad / (v_[i].sqrt() + eps_)) * lr_);
#endif
        }
    }

    void zero_grad() override {
        for (auto* p : params_) if (p) p->zero_grad();
    }

private:
    Float lr_, alpha_, eps_;
    std::vector<Tensor*> params_;
    std::vector<Matrix> v_;  // Moving average of squared gradients
};

} // namespace ag