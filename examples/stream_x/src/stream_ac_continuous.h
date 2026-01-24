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

// Continuous-action variant of StreamAC (Gaussian policy)
class ContinuousStreamAC {
public:
        ContinuousStreamAC(int n_obs = 11,
                                             ag::Float lr = 1.0, ag::Float gamma = 0.99, ag::Float lambda = 0.8,
                                             ag::Float kappa_policy = 3.0, ag::Float kappa_value = 2.0,
                                             bool overshooting_info = false) 
                : gamma_(gamma), overshooting_info_(overshooting_info), obs_normalizer(1, n_obs), reward_scaler(),
                    actor_optimizer(lr, gamma, lambda, kappa_policy),
                    critic_optimizer(lr, gamma, lambda, kappa_value) {}

    // Set the full model: actor backbone, mu head, std head, and critic
    void set_model(const nn::Sequential& actor_backbone,
                   const nn::Sequential& mu_head,
                   const nn::Sequential& std_head,
                   const nn::Sequential& critic_net) {
        actor = actor_backbone;
        actor_mu = mu_head;
        actor_std = std_head;
        critic = critic_net;
        
        actor_optimizer.add_parameters(actor.layers());
        actor_optimizer.add_parameters(actor_mu.layers());
        actor_optimizer.add_parameters(actor_std.layers());
        critic_optimizer.add_parameters(critic.layers());
    }

    ag::Tensor sample_action(const ag::Tensor& state) {
        auto [mu, std] = get_policy(state);
        // Cache policy outputs for reuse in update()
        cached_mu_ = mu;
        cached_std_ = std;
        return sample_normal(mu, std);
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
        ag::Tensor mu = cached_mu_.has_value() ? std::move(*cached_mu_) : ag::Tensor(ag::Matrix(), false);
        ag::Tensor std = cached_std_.has_value() ? std::move(*cached_std_) : ag::Tensor(ag::Matrix(), false);
        if (!cached_mu_.has_value()) {
            std::tie(mu, std) = get_policy(state);
        }
        cached_mu_.reset();
        cached_std_.reset();
        
        ag::Tensor log_prob = compute_log_prob(mu, std, action);
        
        // Reuse log_std from log_prob computation for entropy
        ag::Tensor entropy = compute_entropy_from_log_std(cached_log_std_);

        // Update critic
        ag::Tensor value_output = -value;
        critic_optimizer.zero_grad();
        value_output.backward();
        ag::Float delta_val = delta.item();  // Cache to avoid repeated .item() calls
        critic_optimizer.step(delta_val, done);
        value_output.clear_graph();

        // Update actor
        ag::Float delta_sign = delta_val > 0 ? 1.0 : (delta_val < 0 ? -1.0 : 0.0);

        // Compute actor loss components separately and clear graphs
        ag::Tensor regularized_grad = -log_prob - entropy * entropy_coeff * delta_sign;
    
        actor_optimizer.zero_grad();
        regularized_grad.backward();
        actor_optimizer.step(delta_val, done);
        regularized_grad.clear_graph();        

        // Check for overshooting only if enabled
        if (overshooting_info_) {
            ag::Tensor value_plus = critic.forward(state);
            ag::Tensor next_value_plus = critic.forward(next_state);
            ag::Tensor td_target_plus = reward + gamma_ * next_value_plus * done_mask;
            ag::Tensor delta_bar = td_target_plus - value_plus;
            auto overshooting = delta_bar.item() * delta_val;
            ag::Float overshooting_sign = overshooting > 0 ? 1.0 : (overshooting < 0 ? -1.0 : 0.0);
            if (overshooting_sign == -1)
                std::cout << "Overshooting Detected!" << std::endl;
        }
    }

    ag::Float scale_reward(ag::Float reward, bool done) {
        return reward_scaler.scale(reward, done);
    }

    ag::Matrix normalize_observation(const ag::Matrix& obs) {
        return obs_normalizer.normalize(obs);
    }

private:
    std::pair<ag::Tensor, ag::Tensor> get_policy(const ag::Tensor& state) {
        ag::Tensor features = actor.forward(state);
        ag::Tensor mu = actor_mu.forward(features);
        ag::Tensor std = actor_std.forward(features);
        return {mu, std};
    }

    ag::Tensor sample_normal(const ag::Tensor& mu, const ag::Tensor& std) {
        std::normal_distribution<ag::Float> dist(0, 1);
        auto& gen = ag::get_default_generator();
        
        ag::Matrix epsilon = mu.value();
        for(int i = 0; i < epsilon.dim(0); ++i) {
            for(int j = 0; j < epsilon.dim(1); ++j) {
                epsilon(i,j) = dist(gen);
            }
        }
        ag::Tensor action = mu + std * ag::Tensor(epsilon);
        return action.detach();
    }

    ag::Tensor compute_log_prob(const ag::Tensor& mu, const ag::Tensor& std, const ag::Tensor& action) {
        ag::Tensor diff = action - mu;
        cached_log_std_ = ag::log(std);  // Cache for entropy computation
        // Compute (diff^2) / (2 * std^2) + log_std + 0.5*log(2*pi) in one expression
        ag::Tensor log_prob = (diff * diff) * ag::Float(-0.5) / (std * std) - cached_log_std_ - ag::Float(0.5 * LOG_2PI_);
        return ag::sum(log_prob);
    }

    ag::Tensor compute_entropy_from_log_std(const ag::Tensor& log_std) {
        // Reuse log_std computed in log_prob
        ag::Tensor entropy = ag::Float(0.5) + ag::Float(0.5 * LOG_2PI_) + log_std;
        return ag::sum(entropy);
    }

    nn::Sequential actor;
    nn::Sequential actor_mu;
    nn::Sequential actor_std;
    nn::Sequential critic;
    ObGD actor_optimizer;
    ObGD critic_optimizer;
    ag::Float gamma_;
    NormalizeObservation obs_normalizer;
    ScaleReward reward_scaler;
    bool overshooting_info_ = false;
    
    // Cached constant to avoid recomputation
    static constexpr ag::Float LOG_2PI_ = 1.8378770664093453;  // std::log(2.0 * M_PI)
    
    // Cached policy outputs to avoid redundant forward passes
    mutable std::optional<ag::Tensor> cached_mu_;
    mutable std::optional<ag::Tensor> cached_std_;
    mutable ag::Tensor cached_log_std_{ag::Matrix::Zeros(1, 1), false};  // Cached between log_prob and entropy
};
