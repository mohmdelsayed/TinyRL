#pragma once

#include <module.h>
#include <layers.h>
#include "obgd.h"
#include <rng.h>
#include "data_normalizer.h"
#include <algorithm>
#include <utility>

// Linear schedule for epsilon (matching original Python implementation)
#ifndef LINEAR_SCHEDULE_DEFINED
#define LINEAR_SCHEDULE_DEFINED
inline float linear_schedule(float start_e, float end_e, int duration, int t) {
    float slope = (end_e - start_e) / static_cast<float>(duration);
    return std::max(slope * static_cast<float>(t) + start_e, end_e);
}
#endif

class StreamQ {
public:
  StreamQ(int n_obs, int n_actions, float lr = 1.0f, float gamma = 0.99f, 
                  float lambda = 0.8f, float kappa = 2.0f,
                  float epsilon_start = 1.0f, float epsilon_target = 0.01f,
                  float exploration_fraction = 0.1f, int total_steps = 1000000,
                  bool overshooting_info = false)
    : n_actions_(n_actions), gamma_(gamma), q_optimizer(lr, gamma, lambda, kappa),
      obs_normalizer(1, n_obs), reward_scaler(), overshooting_info_(overshooting_info),
      epsilon_start_(epsilon_start), epsilon_target_(epsilon_target), epsilon_(epsilon_start),
      exploration_fraction_(exploration_fraction), total_steps_(total_steps), time_step_(0),
      one_hot_buffer_(ag::Matrix::Zeros(1, n_actions)) {}

  // Attach the feature extractor + Q head layers
  void set_model(const nn::Sequential& model) {
    qnet = model; // copy structure
    q_optimizer.add_parameters(qnet.layers());
  }

  // Forward to get Q-values (1 x n_actions)
  ag::Tensor q_values(const ag::Tensor& state) { return qnet.forward(state); }

  // Epsilon-greedy selection with linear schedule (matches original Python)
  // Returns: (action, is_nongreedy) - is_nongreedy is true if action differs from greedy
  std::pair<int, bool> sample_action(const ag::Tensor& state) {
    time_step_++;
    epsilon_ = linear_schedule(epsilon_start_, epsilon_target_, 
                               static_cast<int>(exploration_fraction_ * total_steps_), 
                               time_step_);
    
    auto& gen = ag::get_default_generator();
    std::uniform_real_distribution<float> dist01(0.0f, 1.0f);
    float rand_val = dist01(gen);
    
    // Compute Q-values to find greedy action (needed for is_nongreedy check)
    ag::Tensor q = q_values(state);
    ag::Matrix qm = q.value();
    int greedy_action = 0;
    float bestv = qm(0, 0);
    for (int j = 1; j < n_actions_; ++j) {
      if (qm(0, j) > bestv) { bestv = qm(0, j); greedy_action = j; }
    }
    
    // Epsilon-greedy: with probability epsilon, take random action
    if (rand_val < epsilon_) {
      std::uniform_int_distribution<int> distA(0, n_actions_ - 1);
      int random_action = distA(gen);
      // is_nongreedy is true only if random action differs from greedy
      return {random_action, random_action != greedy_action};
    }
    
    // With probability (1-epsilon), take greedy action
    return {greedy_action, false};
  }

  // Online update matching original Python: reset traces on done OR is_nongreedy
  // This is crucial for Q(λ) - traces should reset on exploratory actions
  void update(const ag::Tensor& s, int act, float reward, const ag::Tensor& sn, 
              bool done, bool is_nongreedy = false) {
    float done_mask = done ? 0.0f : 1.0f;
    ag::Tensor q_s = q_values(s);           // (1, A)
    ag::Tensor q_sn = q_values(sn).detach(); // (1, A) - detach since only used for target
    ag::Matrix qsn = q_sn.value();
    float max_next = qsn(0,0);
    for (int j = 1; j < n_actions_; ++j) if (qsn(0,j) > max_next) max_next = qsn(0,j);
    float target = reward + gamma_ * max_next * done_mask;

    // Pick Q(s,a) - reuse cached one_hot buffer
    one_hot_buffer_.zero();
    if (act < 0) act = 0; if (act >= n_actions_) act = n_actions_ - 1;
    one_hot_buffer_(0, act) = 1.0f;
    ag::Tensor q_sa = ag::sum(q_s * ag::Tensor(one_hot_buffer_, false)); // scalar

    q_optimizer.zero_grad();
    ag::Tensor value_output = -q_sa;
    value_output.backward();
    float delta = target - q_sa.item();
    
    // Key fix: reset traces on done OR is_nongreedy (matches original Python)
    q_optimizer.step(delta, done || is_nongreedy);
    value_output.clear_graph();
    
    // Optional overshooting detection
    if (overshooting_info_) {
      ag::Tensor q_s_new = q_values(s);
      ag::Tensor q_sn_new = q_values(sn);
      ag::Matrix qsn_new = q_sn_new.value();
      float max_next_new = qsn_new(0,0);
      for (int j = 1; j < n_actions_; ++j) 
        if (qsn_new(0,j) > max_next_new) max_next_new = qsn_new(0,j);
      float td_target_new = reward + gamma_ * max_next_new * done_mask;
      ag::Matrix qs_new = q_s_new.value();
      float delta_bar = td_target_new - qs_new(0, act);
      if ((delta_bar * delta) < 0) {
        std::cout << "Overshooting Detected!" << std::endl;
      }
    }
  }

  // Reward scaling similar to StreamAC's ScaleReward
  ag::Float scale_reward(ag::Float reward, bool done) { return reward_scaler.scale(reward, done); }

  // Observation normalization similar to StreamAC's NormalizeObservation
  ag::Matrix normalize_observation(const ag::Matrix& obs) { return obs_normalizer.normalize(obs); }

  // Get current epsilon value
  float get_epsilon() const { return epsilon_; }

private:
  nn::Sequential qnet;  // outputs 1xA Q-values
  ObGD q_optimizer;
  int n_actions_;
  float gamma_;
  NormalizeObservation obs_normalizer;
  ScaleReward reward_scaler;
  bool overshooting_info_ = false;
  
  // Epsilon schedule parameters (matching original Python)
  float epsilon_start_;
  float epsilon_target_;
  float epsilon_;
  float exploration_fraction_;
  int total_steps_;
  int time_step_;
  
  // Cached buffer to avoid repeated allocations
  mutable ag::Matrix one_hot_buffer_;
};
