/**
 * @file module.h
 * @brief Sequential container for neural network layers.
 * 
 * Provides a PyTorch-style Sequential module that chains layers.
 * 
 * @example
 *   nn::Sequential model;
 *   model.add(nn::Linear(784, 128));
 *   model.add(nn::ReLU());
 *   model.add(nn::Linear(128, 10));
 *   auto y = model.forward(x);
 */

#pragma once

#include "layers.h"
#include <memory>
#include <vector>

namespace nn {

/// Sequential container: chains layers in order
class Sequential {
public:
    /// Add a shared_ptr layer
    void add(std::shared_ptr<Layer> layer) {
        if (!layer) throw std::invalid_argument("Cannot add null layer");
        layers_.push_back(std::move(layer));
    }

    /// Add layer by value (auto-wrapped in shared_ptr)
    template <typename L, typename = std::enable_if_t<std::is_base_of_v<Layer, std::decay_t<L>>>>
    void add(L&& layer) {
        layers_.push_back(std::make_shared<std::decay_t<L>>(std::forward<L>(layer)));
    }

    /// Forward pass through all layers
    ag::Tensor forward(const ag::Tensor& input) {
        if (layers_.empty()) throw std::runtime_error("Sequential has no layers");
        ag::Tensor x = input;
        for (auto& layer : layers_) x = layer->forward(x);
        return x;
    }

    /// Zero gradients for all layers
    void zero_grad() {
        for (auto& layer : layers_) layer->zero_grad();
    }

    // Accessors
    const std::vector<std::shared_ptr<Layer>>& layers() const { return layers_; }
    size_t size() const { return layers_.size(); }
    bool empty() const { return layers_.empty(); }
    void clear() { layers_.clear(); }

private:
    std::vector<std::shared_ptr<Layer>> layers_;
};

} // namespace nn