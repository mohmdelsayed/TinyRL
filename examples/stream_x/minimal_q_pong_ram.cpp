#include "src/pong.h"
#include "src/stream_q.h"
#include <module.h>
#include <layers.h>
#include <matrix.h>
#include <iostream>
#include <iomanip>
#include <deque>

/**
 * Minimal RAM-based Pong using StreamQ agent
 * 
 * Uses PongRAM which provides an 8-dimensional state vector
 * instead of pixel observations. Good for debugging learning algorithms.
 */

int main() {
    std::cout << "=== Minimal RAM Pong Test ===\n" << std::endl;
    
    // Training parameters
    constexpr int total_steps = 1000000;
    constexpr int state_dim = PongRAM::STATE_DIM;
    constexpr int n_actions = PongRAM::num_actions();
    constexpr int hidden_size = 32;
    
    // Environment (frame_skip handled internally by PongRAM)
    PongRAM env(/*max_score=*/21, /*frame_skip=*/4, /*difficulty=*/Difficulty::Easy);
    
    // StreamQ agent with Q(λ) learning
    StreamQ agent(state_dim, n_actions,
                  /*lr=*/1.0f, /*gamma=*/0.99f,
                  /*lambda=*/0.8f, /*kappa=*/2.0f,
                  /*eps_start=*/1.0f, /*eps_target=*/0.01f,
                  /*exploration_fraction=*/0.2f, total_steps);
    
    // Network: state_dim -> hidden -> hidden -> n_actions
    nn::Sequential model;
    model.add(nn::Linear(state_dim, hidden_size, 0.9f));
    model.add(nn::LayerNorm());
    model.add(nn::LeakyReLU());
    model.add(nn::Linear(hidden_size, hidden_size, 0.9f));
    model.add(nn::LayerNorm());
    model.add(nn::LeakyReLU());
    model.add(nn::Linear(hidden_size, n_actions, 0.9f));
    agent.set_model(model);
    
    // Training state
    std::deque<float> returns;
    float ep_ret = 0, best_avg = -21.0f, best_return = -21.0f;
    int ep = 0, win_count = 0;
    
    // Initialize
    ag::Matrix state = env.reset();
    
    std::cout << "Training until maximum score (+21)..." << std::endl;
    std::cout << "Target: Win a game 21-0 (return = +21)" << std::endl;
    std::cout << std::string(60, '-') << std::endl;
    
    for (int step = 0; step < total_steps; ++step) {
        ag::Matrix norm_state = agent.normalize_observation(state);
        ag::Tensor state_t(norm_state, false);
        auto [action, is_nongreedy] = agent.sample_action(state_t);
        
        auto [next_state, reward, done, truncated] = env.step(action);
        ag::Matrix norm_next = agent.normalize_observation(next_state);
        ag::Tensor next_state_t(norm_next, false);
        
        float scaled_r = agent.scale_reward(reward, done);
        agent.update(state_t, action, scaled_r, next_state_t, done, is_nongreedy);
        
        state = next_state;
        ep_ret += reward;
        
        if (done) {
            ep++;
            returns.push_back(ep_ret);
            if (returns.size() > 100) returns.pop_front();
            
            float avg = 0;
            for (float r : returns) avg += r;
            avg /= returns.size();
            
            if (ep_ret > best_return) best_return = ep_ret;
            if (avg > best_avg) best_avg = avg;
            if (ep_ret > 0) win_count++;
            
            // Log milestones
            bool milestone = (ep % 5 == 0);
            if (milestone) {
                std::cout << "Ep " << std::setw(5) << ep 
                          << " | step=" << std::setw(7) << step
                          << " | ret=" << std::setw(3) << (int)ep_ret 
                          << " | avg100=" << std::fixed << std::setprecision(1) << std::setw(6) << avg
                          << " | best=" << (int)best_return
                          << " | wins=" << win_count
                          << " | eps=" << std::setprecision(3) << agent.get_epsilon();
                if (ep_ret >= 15) std::cout << " 🔥";
                if (ep_ret == 21) std::cout << " 🏆 PERFECT GAME!";
                std::cout << std::endl;
            }
            
            // Reset for next episode
            state = env.reset();
            ep_ret = 0;
        }
    }
    
    std::cout << "\n=== Final Stats ===" << std::endl;
    std::cout << "Episodes: " << ep << std::endl;
    std::cout << "Best Return: " << (int)best_return << std::endl;
    std::cout << "Best Avg(100): " << best_avg << std::endl;
    std::cout << "Total Wins: " << win_count << std::endl;
    return 0;
}
