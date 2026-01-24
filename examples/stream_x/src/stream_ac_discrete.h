#pragma once

// AutoGrad dependencies - using installed headers
#include <module.h>
#include <layers.h>
#include <matrix.h>
#include <rng.h>

// Local stream_x headers
#include "obgd.h"
#include "data_normalizer.h"
#include <random>
#include <optional>

// Discrete-action variant of StreamAC using a softmax policy and categorical sampling
class DiscreteStreamAC {
public:
    DiscreteStreamAC(int n_obs = 11, int n_actions = 3,
                     ag::Float lr = 1.0, ag::Float gamma = 0.99, ag::Float lambda = 0.8,
                     ag::Float kappa_policy = 3.0, ag::Float kappa_value = 2.0,
                     bool overshooting_info = false)
                : n_actions_(n_actions), gamma_(gamma), overshooting_info_(overshooting_info),
                    obs_normalizer(1, n_obs), reward_scaler(),
                    one_hot_buffer_(ag::Matrix::Zeros(1, n_actions)),
                    eps_scalar_(ag::Matrix::Constant(1, 1, ag::Float(1e-8)), false),
                    eps_vector_(ag::Matrix::Constant(1, n_actions, ag::Float(1e-8)), false),
                    actor_optimizer(lr, gamma, lambda, kappa_policy),
                    critic_optimizer(lr, gamma, lambda, kappa_value) {}

    // Set the full model: actor network (with softmax) and critic network
    void set_model(const nn::Sequential& actor_net, const nn::Sequential& critic_net) {
        actor = actor_net;
        critic = critic_net;
        actor_optimizer.add_parameters(actor.layers());
        critic_optimizer.add_parameters(critic.layers());
    }

    // Returns a scalar tensor (1x1) whose value is the sampled action index in [0, n_actions)
    ag::Tensor sample_action(const ag::Tensor& state) {
        ag::Tensor probs = get_policy(state);
        // Cache policy outputs for reuse in update()
        cached_probs_ = probs;
        return sample_categorical(probs);
    }

    void update(const ag::Tensor& state, const ag::Tensor& action,
                const ag::Tensor& reward, const ag::Tensor& next_state,
                bool done, ag::Float entropy_coeff = 0.01) {
        ag::Float done_mask = done ? 0.0 : 1.0;

        // Get values and compute TD error
        ag::Tensor value = critic.forward(state);
        ag::Tensor next_value = critic.forward(next_state).detach();
        ag::Tensor td_target = reward + gamma_ * next_value * done_mask;
        ag::Tensor delta = td_target - value;

        // Get policy distribution (reuse cached if available from sample_action)
        ag::Tensor probs = cached_probs_.has_value() ? std::move(*cached_probs_) : get_policy(state);
        cached_probs_.reset();  // Invalidate cache after use
        ag::Tensor log_prob = compute_log_prob(probs, action);
        ag::Tensor entropy = compute_entropy(probs);

        // Update critic
        ag::Tensor value_output = -value; // maximize value => minimize -value
        critic_optimizer.zero_grad();
        value_output.backward();
        ag::Float delta_val = delta.item();  // Cache to avoid repeated .item() calls
        critic_optimizer.step(delta_val, done);
        value_output.clear_graph();

        // Update actor
        ag::Float delta_sign = delta_val > 0 ? 1.0 : (delta_val < 0 ? -1.0 : 0.0);
        ag::Tensor regularized_grad = -log_prob - entropy * entropy_coeff * delta_sign;

        actor_optimizer.zero_grad();
        regularized_grad.backward();
        actor_optimizer.step(delta_val, done);
        regularized_grad.clear_graph();

        // Optional overshooting info
        if (overshooting_info_) {
            ag::Tensor value_plus = critic.forward(state);
            ag::Tensor next_value_plus = critic.forward(next_state);
            ag::Tensor td_target_plus = reward + gamma_ * next_value_plus * done_mask;
            ag::Tensor delta_bar = td_target_plus - value_plus;
            auto overshooting = delta_bar.item() * delta_val;
            ag::Float overshooting_sign = overshooting > 0 ? 1.0 : (overshooting < 0 ? -1.0 : 0.0);
            if (overshooting_sign == -1) {
                std::cout << "Overshooting Detected!" << std::endl;
            }
        }
    }

    ag::Float scale_reward(ag::Float reward, bool done) {
        return reward_scaler.scale(reward, done);
    }

    ag::Matrix normalize_observation(const ag::Matrix& obs) {
        return obs_normalizer.normalize(obs);
    }

private:
    ag::Tensor get_policy(const ag::Tensor& state) {
        return actor.forward(state); // returns probabilities (softmaxed)
    }

    ag::Tensor sample_categorical(const ag::Tensor& probs) {
        // Convert to CPU matrix and sample from categorical
        ag::Matrix p = probs.value();
        // Expect shape 1 x n_actions_
        ag::Float u;
        {
            auto& gen = ag::get_default_generator();
            std::uniform_real_distribution<ag::Float> dist(0.0, 1.0);
            u = dist(gen);
        }
        ag::Float cum = 0.0;
        int idx = 0;
        for (int j = 0; j < n_actions_; ++j) {
            cum += p(0, j);
            if (u <= cum) { idx = j; break; }
        }
        // Return as scalar tensor (1x1)
        return ag::Tensor(ag::Matrix::Constant(1, 1, static_cast<ag::Float>(idx)), false);
    }

    ag::Tensor compute_log_prob(const ag::Tensor& probs, const ag::Tensor& action_idx_tensor) {
        int action_idx = static_cast<int>(action_idx_tensor.item());
        // Reuse one_hot_buffer_ to avoid allocation
        one_hot_buffer_.zero();
        if (action_idx < 0) action_idx = 0;
        if (action_idx >= n_actions_) action_idx = n_actions_ - 1;
        one_hot_buffer_(0, action_idx) = 1.0;
        ag::Tensor masked = probs * ag::Tensor(one_hot_buffer_, false);
        ag::Tensor prob_a = ag::sum(masked);
        return ag::log(prob_a + eps_scalar_);
    }

    ag::Tensor compute_entropy(const ag::Tensor& probs) {
        // entropy = - sum p * log(p + eps)
        ag::Tensor log_p = ag::log(probs + eps_vector_);
        return -ag::sum(probs * log_p);
    }

    nn::Sequential actor;
    nn::Sequential critic;
    ObGD actor_optimizer;
    ObGD critic_optimizer;
    int n_actions_;
    ag::Float gamma_;
    NormalizeObservation obs_normalizer;
    ScaleReward reward_scaler;
    bool overshooting_info_ = false;
    
    // Cached buffers to avoid repeated allocations
    mutable ag::Matrix one_hot_buffer_;
    ag::Tensor eps_scalar_;
    ag::Tensor eps_vector_;
    
    // Cached policy outputs to avoid redundant forward passes
    mutable std::optional<ag::Tensor> cached_probs_;
};
