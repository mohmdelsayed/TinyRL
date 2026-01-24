/**
 * @file obgd.h
 * @brief Overshooting-bounded Gradient Descent optimizer for streaming RL.
 * 
 * ObGD is designed for online/streaming learning with eligibility traces.
 * Optimized for real-time performance on embedded systems.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <matrix.h>
#include <module.h>
#include <simd.h>
#include <vector>

class ObGD {
public:
    ObGD(ag::Float learning_rate = 0.1, ag::Float gamma = 0.99, ag::Float lambda = 0.8, ag::Float kappa = 2.0)
        : lr_(learning_rate), gamma_(gamma), lambda_(lambda), kappa_(kappa),
          gamma_lambda_(gamma * lambda), lr_kappa_(learning_rate * kappa) {}

    void add_parameters(const std::vector<std::shared_ptr<nn::Layer>>& layers) {
        size_t total_params = 0;
        for (const auto& layer : layers) {
            if (layer->has_parameters()) {
                total_params += layer->get_parameters().size();
            }
        }
        parameters_.reserve(parameters_.size() + total_params);
        etraces_.reserve(etraces_.size() + total_params);
        
        for (const auto& layer : layers) {
            if (layer->has_parameters()) {
                for (auto* param : layer->get_parameters()) {
                    if (param && param->requires_grad()) {
                        parameters_.push_back(param);
                        etraces_.push_back(ag::Matrix::Zeros(param->shape()));
                    }
                }
            }
        }
    }

    void zero_grad() {
        for (auto* param : parameters_) {
            param->zero_grad();
        }
    }

    void step(ag::Float delta, const bool reset) {
        const size_t n_params = parameters_.size();
        if (n_params == 0) return;
        
        // 1. Update traces & compute L1 norm using SIMD kernel
        ag::Float z_sum = 0;
        for (size_t i = 0; i < n_params; ++i) {
            ag::Float* trace_data = etraces_[i].data();
            const ag::Float* grad_data = parameters_[i]->grad().data();
            const size_t size = etraces_[i].size();
            
            z_sum += ag::simd::trace_update_l1(trace_data, grad_data, gamma_lambda_, size);
        }

        // 2. Compute adaptive step size with overshooting bound
        const ag::Float abs_delta = (delta < 0 ? -delta : delta);
        const ag::Float delta_bar = (abs_delta > ag::Float(1)) ? abs_delta : ag::Float(1);
        const ag::Float bound = delta_bar * z_sum * lr_kappa_;
        const ag::Float step_size = (bound > ag::Float(1)) ? lr_ / bound : lr_;
        const ag::Float neg_update_scale = -step_size * delta;

        // 3. Parameter update using SIMD fma_scalar: p += scale * trace
        for (size_t i = 0; i < n_params; ++i) {
            ag::Matrix& param_val = const_cast<ag::Matrix&>(parameters_[i]->value());
            ag::Float* param_data = param_val.data();
            const ag::Float* trace_data = etraces_[i].data();
            const size_t size = etraces_[i].size();
            
            ag::simd::fma_scalar(trace_data, neg_update_scale, param_data, size);
        }

        // 4. Reset traces on episode end
        if (reset) {
            for (auto& etrace : etraces_) {
                etrace.zero();
            }
        }
    }

private:
    ag::Float lr_, gamma_, lambda_, kappa_;
    ag::Float gamma_lambda_;
    ag::Float lr_kappa_;
    std::vector<ag::Tensor*> parameters_;
    std::vector<ag::Matrix> etraces_;
};